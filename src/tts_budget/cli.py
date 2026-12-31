"""Command line entry points for local and Huanxin benchmark workflows."""
from __future__ import annotations
import argparse,json,os,sys,time,gc
from pathlib import Path
from .datasets import load_dataset,assert_zero_overlap
from .engine import InferenceEngine
from .methods import METHODS,run_method
from .parsing import answers_equivalent,extract_answer,extract_explicit_answer,classify_error
from .calibration import fit_calibration
from .telemetry import TelemetryWriter,check_gate,mcnemar_p,paired_bootstrap_ci,reset_peak_hbm,peak_hbm_gb

def _json(path):return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
def _engine(args):return InferenceEngine(args.model,device=getattr(args,"device","auto"),dtype=getattr(args,"dtype","bfloat16"))
def _add_model(p):
    p.add_argument("--model",default="/root/work/models/Qwen2.5-7B-Instruct");p.add_argument("--dtype",default="bfloat16",choices=["float16","bfloat16","float32"]);p.add_argument("--device",default="auto")
def build_parser():
    p=argparse.ArgumentParser(prog="tts-budget");sub=p.add_subparsers(dest="command",required=True)
    h=sub.add_parser("health-check");_add_model(h);h.add_argument("--gsm8k-dir");h.add_argument("--data-dir");h.add_argument("--output","--output-dir",dest="output",default="outputs/health_check");h.add_argument("--limit",type=int,default=50);h.add_argument("--dtypes",default="float16,bfloat16,float32")
    c=sub.add_parser("calibrate");_add_model(c);c.add_argument("--dataset",default="math500",choices=["gsm8k","math500","arc_c"]);c.add_argument("--data-dir");c.add_argument("--gsm8k-dir");c.add_argument("--n-cal",type=int,default=250);c.add_argument("--seed",type=int,default=0);c.add_argument("--output",default="outputs/calibration.json")
    e=sub.add_parser("eval");_add_model(e);e.add_argument("--dataset",required=True,choices=["gsm8k","math500","arc_c"]);e.add_argument("--split",default="test");e.add_argument("--data-dir");e.add_argument("--gsm8k-dir");e.add_argument("--method",default="greedy",choices=sorted(METHODS));e.add_argument("--output",default="outputs/run");e.add_argument("--calibration");e.add_argument("--limit",type=int);e.add_argument("--seed",type=int,default=0);e.add_argument("--max-tokens",type=int,default=1024);e.add_argument("--resume",action="store_true");e.add_argument("--batch-size",type=int,default=1);e.add_argument("--ablate-no-depth-stop",action="store_true");e.add_argument("--ablate-no-width-realloc",action="store_true");e.add_argument("--ablate-no-contrastive-verify",action="store_true");e.add_argument("--ablate-no-slot-compaction",action="store_true")
    g=sub.add_parser("gate-check");g.add_argument("--run-dir",required=True);g.add_argument("--n-min",type=int,default=200)
    q=sub.add_parser("compare");q.add_argument("--run-dir",required=True);q.add_argument("--baseline-dir",required=True);q.add_argument("--output")
    return p

def _load_metrics(path):
    f=Path(path)/"metrics.jsonl";return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []

def main(argv=None):
    args=build_parser().parse_args(argv)
    if args.command=="gate-check":
        d=_json(Path(args.run_dir)/"layer_diagnostics.json");m=_load_metrics(args.run_dir);res=check_gate(d,m,args.n_min);print(json.dumps(res,indent=2));return 0 if res["passed"] else 2
    if args.command=="compare":
        a=_load_metrics(args.run_dir);b=_load_metrics(args.baseline_dir)
        def index(rows):
            d={}
            for row in rows:
                pid=row.get("problem_id")
                if not pid or pid in d:raise ValueError("compare requires unique non-empty problem_id values")
                d[pid]=row
            return d
        ia=index(a);ib=index(b)
        if set(ia)!=set(ib):raise ValueError("paired runs must contain identical problem_id cohorts")
        ids=sorted(ia);correct=[bool(ia[i].get("correct")) for i in ids];base=[bool(ib[i].get("correct")) for i in ids];lo,hi=paired_bootstrap_ci(correct,base,n_resamples=10000)
        ta=sum(int(ia[i].get("total_generated_tokens",0)) for i in ids);tb=sum(int(ib[i].get("total_generated_tokens",0)) for i in ids)
        accdiff=100*(sum(correct)/len(ids)-sum(base)/len(ids)) if ids else 0.;reduction=100*(tb-ta)/tb if tb else 0.
        unpaired_pe=sum((bool(ia[i].get("depth_stopped")) or bool(ia[i].get("width_early_exited"))) and not bool(ia[i].get("correct")) for i in ids)/len(ids) if ids else 0.
        paired_pe=sum((bool(ia[i].get("depth_stopped")) or bool(ia[i].get("width_early_exited"))) and not bool(ia[i].get("correct")) and bool(ib[i].get("correct")) for i in ids)/len(ids) if ids else 0.
        pe_rate=max(unpaired_pe,paired_pe)
        res={"n":len(ids),"mcnemar_p":mcnemar_p(correct,base),"bootstrap_ci95":[100*lo,100*hi],"acc_diff_pp":accdiff,"tok_reduction_pct":reduction,"premature_exit_error_rate":pe_rate}
        targets=[Path(args.run_dir)]
        if args.output and Path(args.output).resolve()!=Path(args.run_dir).resolve():
            targets.append(Path(args.output))
        for out in targets:
            out.mkdir(parents=True,exist_ok=True)
            summary=_json(out/"summary.json");summary["paired_stats_vs_baselines"]={**summary.get("paired_stats_vs_baselines",{}),Path(args.baseline_dir).name:res}
            (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
            dp=out/"layer_diagnostics.json";diag=_json(dp);diag["delta_vs_baseline"]={"acc_delta_pp":accdiff,"tok_reduction_pct":reduction}
            od=dict(diag.get("overthinking_dynamics") or {});od["premature_exit_error_rate"]=pe_rate;diag["overthinking_dynamics"]=od
            dp.write_text(json.dumps(diag,indent=2)+"\n")
        print(json.dumps(res,indent=2));return 0
    if args.command=="calibrate":
        items=load_dataset(args.dataset,"cal",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,n_cal=args.n_cal,seed=args.seed)
        test=load_dataset(args.dataset,"test",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir)
        assert_zero_overlap(items,test)
        engine=_engine(args); top1_probs=[]; lgcs=[]; margins=[]; correct=[]
        kind="arc_c" if args.dataset=="arc_c" else "math"
        for item in items:
            if hasattr(engine,"generate_records"):
                rec=engine.generate_records(item["problem"],max_new_tokens=512,temperature=0.0,num_return_sequences=1)[0]
                generated=rec.text
                p1=sum(rec.per_token_top1_prob)/max(1,len(rec.per_token_top1_prob)) if rec.per_token_top1_prob else 0.0
                confs=rec.per_token_conf
                if confs:
                    w=min(64,len(confs))
                    lgc=min(sum(confs[i:i+w])/w for i in range(max(1,len(confs)-w+1)))
                else:
                    lgc=0.0
                mg=sum(rec.per_token_margin)/max(1,len(rec.per_token_margin)) if rec.per_token_margin else 0.0
            else:
                measured=engine.score_prompt(item["problem"])
                p1=float(measured.get("top1_prob",0.0))
                lgc=float(measured.get("confidence",0.0))
                mg=float(measured.get("margin",0.0))
                generated=engine.generate(item["problem"],max_new_tokens=512,temperature=0.0)[0]
            top1_probs.append(float(p1)); lgcs.append(float(lgc)); margins.append(float(mg))
            correct.append(answers_equivalent(generated,str(item.get("gold_answer",item.get("answer",""))),kind))
        scores={"confidence":top1_probs,"depth_confidence":top1_probs,"deer":top1_probs,"width_confidence":lgcs,"deepconf":lgcs,"margin":margins,"correct":correct}
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);res=fit_calibration(items,test,scores=scores,out_path=out,model=args.model,dataset=args.dataset);print(json.dumps(res,indent=2));return 0
    if args.command=="health-check":
        rows=load_dataset("gsm8k","test",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,limit=args.limit); report={}
        predictions={}; tested_dtypes=[]
        for dtype in args.dtypes.split(","):
            dtype=dtype.strip()
            if not dtype:continue
            tested_dtypes.append(dtype)
            engine=None
            try:
                args.dtype=dtype; engine=_engine(args); correct=0; preds=[]
                for x in rows:
                    result=run_method(x,engine,"greedy",dataset="gsm8k",max_tokens=512);correct+=result.correct;preds.append(result.pred_answer)
                predictions[dtype]=preds
                acc=correct/len(rows) if rows else 0.0
                report[dtype]={"n":len(rows),"accuracy":acc,"accuracy_ok":(not rows) or (acc>=0.50)}
                # Exercise real left-padded B=1/B=4 generation and slot compaction on this device.
                try:
                    sample=rows[:4]; single_recs=[engine.generate_records(x["problem"],max_new_tokens=16,temperature=0.,num_return_sequences=1)[0] for x in sample]
                    single_ids=[r.token_ids for r in single_recs]
                    import torch
                    from .engine import batched_decode_with_compaction
                    encoded=[engine.encode(x["problem"])[0] for x in sample]; width=max(x.numel() for x in encoded);ids=torch.full((len(encoded),width),engine.tokenizer.pad_token_id,dtype=torch.long,device=engine.device);mask=torch.zeros_like(ids)
                    for i,t in enumerate(encoded):ids[i,-t.numel():]=t;mask[i,-t.numel():]=1
                    batched=batched_decode_with_compaction(engine.model,ids,mask,max_new_tokens=16,enable_slot_compaction=True,tokenizer=engine.tokenizer)
                    report[dtype]["padding_compaction_equivalent"]=bool(batched["token_ids"]==single_ids)
                    report[dtype]["slot_compaction_events"]=int(batched["slot_compaction_events"])
                    if report[dtype]["slot_compaction_events"]<=0:
                        # Force an early stop boundary so slot compaction is verified even if EOS didn't fire in 16 tokens.
                        eos_probe=batched_decode_with_compaction(engine.model,ids,mask,max_new_tokens=4,enable_slot_compaction=True,chunk_size=2,tokenizer=engine.tokenizer,online_stop_fn=lambda step,active,*_:([active[0]] if step==2 and active else [],0))
                        report[dtype]["slot_compaction_events"]=int(eos_probe["slot_compaction_events"])
                    report[dtype]["padding_ok"]=bool(report[dtype]["padding_compaction_equivalent"] and report[dtype]["slot_compaction_events"]>0)
                except Exception as exc:
                    report[dtype]["padding_compaction_equivalent"]=False
                    report[dtype].setdefault("slot_compaction_events",0)
                    report[dtype]["padding_ok"]=False
                    report[dtype]["padding_error"]=str(exc)
            except Exception as exc:
                predictions.pop(dtype,None)
                report[dtype]={"n":len(rows),"accuracy":0.0,"accuracy_ok":False,"padding_compaction_equivalent":False,"slot_compaction_events":0,"padding_ok":False,"error":str(exc)}
            finally:
                if engine is not None:del engine
                gc.collect()
                try:
                    import torch
                    if hasattr(torch,"npu") and torch.npu.is_available():torch.npu.empty_cache()
                    elif torch.cuda.is_available():torch.cuda.empty_cache()
                except Exception:pass
        ref=predictions.get("float32",[]); verdict={d:sum(a==b for a,b in zip(v,ref))/max(1,len(ref)) for d,v in predictions.items() if ref}
        max_drift=max((1.0-x for x in verdict.values()),default=0.0)
        tol=0.02+1e-9
        def _dtype_ok(d):
            if d not in report:return False
            info=report[d]
            acc_ok=(not rows) or (info.get("accuracy",0.0)>=0.50)
            pad_ok=bool(info.get("padding_ok",False))
            drift_ok=(not ref) or (d in verdict and (1.0-verdict[d])<=tol)
            return acc_ok and pad_ok and drift_ok
        recommended=next((d for d in ("bfloat16","float16","float32") if _dtype_ok(d)),None)
        if recommended is None:
            recommended=next((d for d in tested_dtypes if _dtype_ok(d)),None)
        safest_zero_drift_dtype="float32" if _dtype_ok("float32") else next((d for d in tested_dtypes if _dtype_ok(d) and d in verdict and verdict[d]==1.0),None)
        report["drift_vs_float32"]=verdict;report["max_drift_vs_float32"]=max_drift;report["drift_exceeded"]=max_drift>tol;report["safest_zero_drift_dtype"]=safest_zero_drift_dtype;report["recommended_dtype"]=recommended
        out_path=Path(args.output)
        report_file=out_path if out_path.suffix==".json" else out_path/"health_report.json"
        report_file.parent.mkdir(parents=True,exist_ok=True)
        report_file.write_text(json.dumps(report,indent=2)+"\n")
        if recommended is None:
            raise RuntimeError(f"health-check failed for all tested dtypes: {tested_dtypes}")
        print(json.dumps(report,indent=2));return 0
    rows=load_dataset(args.dataset,args.split,data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,limit=args.limit)
    calibrated={"veri_stop","deer","deepconf","spec_compress"}
    cal=_json(args.calibration)
    if args.method in calibrated:
        if not args.calibration or not cal:raise ValueError(f"{args.method} requires --calibration")
        if cal.get("model")!=args.model or cal.get("dataset")!=args.dataset:raise ValueError("calibration model/dataset mismatch")
    out=Path(args.output);writer=TelemetryWriter(out,meta={"method":args.method,"model":args.model,"dtype":args.dtype,"dataset":args.dataset,"split":args.split,"seed":args.seed,"batch_size":args.batch_size,"n_total":len(rows),"calibration_path":str(args.calibration or ""),"ablations":{"depth":args.ablate_no_depth_stop,"width":args.ablate_no_width_realloc,"contrastive":args.ablate_no_contrastive_verify,"slot_compaction":args.ablate_no_slot_compaction},"git_commit":os.popen("git rev-parse HEAD 2>/dev/null").read().strip(),"hyperparams":{"max_tokens":args.max_tokens}},diagnostics={"calibration":cal},resume=args.resume)
    done={x.get("problem_id") for x in writer.rows};engine=_engine(args)
    writer.meta["n_params"]=sum(p.numel() for p in engine.model.parameters())
    for item in rows:
        if item["problem_id"] in done:continue
        reset_peak_hbm();start=time.perf_counter()
        result=run_method(item,engine,args.method,dataset=args.dataset,seed=args.seed,calibration=cal,max_tokens=args.max_tokens,ablate_no_depth_stop=args.ablate_no_depth_stop,ablate_no_width_realloc=args.ablate_no_width_realloc,ablate_no_contrastive_verify=args.ablate_no_contrastive_verify,ablate_no_slot_compaction=args.ablate_no_slot_compaction)
        elapsed=time.perf_counter()-start
        kind="arc_c" if args.dataset=="arc_c" else "math";gold=str(item.get("gold_answer",item.get("answer","")));converge=None
        if result.traces and hasattr(engine,"tokenizer"):
            upto=min((len(t.token_ids) for t in result.traces),default=0)
            for step in range(upto):
                partial=[extract_explicit_answer(engine.tokenizer.decode(t.token_ids[:step+1],skip_special_tokens=True),kind) for t in result.traces]
                if partial and partial[0] and all(a==partial[0] for a in partial):converge=step+1;break
        extra_tokens=sum(max(0,t.num_generated_tokens-converge) for t in result.traces) if converge else 0
        row={"problem_id":result.problem_id,"dataset":args.dataset,"difficulty_level":f"L{item['difficulty_level']}" if isinstance(item.get("difficulty_level"),int) else item.get("difficulty_level"),"gold_answer":gold,"pred_answer":result.pred_answer,"correct":result.correct,"oracle_best_of_n":any(answers_equivalent(t.text,gold,kind) for t in result.traces),"total_generated_tokens":result.total_generated_tokens,"first_converge_token":converge,"overthinking_tokens":extra_tokens,"fdiv_step":result.metrics.get("fdiv_step"),"width_used":result.width_used,"depth_stopped":result.depth_stopped,"width_early_exited":result.width_early_exited,"verification_triggered":result.verification_triggered,"verification_flipped_to_correct":result.verification_flipped_to_correct,"mean_entropy":result.metrics.get("mean_entropy",0),"min_group_conf":result.metrics.get("min_group_conf",0),"mean_margin":result.metrics.get("mean_margin",0),"error_type":classify_error(result.pred_answer,gold,dataset=kind,truncated=bool(result.traces and result.traces[0].num_generated_tokens>=args.max_tokens),reasoning="\n".join(t.text for t in result.traces)),"latency_sec":elapsed,"peak_hbm_gb":peak_hbm_gb(),"prefill_tokens":result.prefill_tokens,"shared_prefix_kv_hit_rate":result.metrics.get("shared_prefix_kv_hit_rate",0)}
        writer.write_problem(row)
    writer.finalize();return 0

if __name__=="__main__":raise SystemExit(main())
