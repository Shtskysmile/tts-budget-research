"""Command line entry points for local and Huanxin benchmark workflows."""
from __future__ import annotations
import argparse,glob,hashlib,json,math,os,sys,time,gc
from pathlib import Path
from .datasets import load_dataset,assert_zero_overlap
from .engine import InferenceEngine,MATH_SYSTEM_PROMPT,prefill_prefix_tokens,prefill_shared_prefix,run_kv_shared_probe
from .methods import DEER_SUFFIX,METHODS,VERI_SUFFIX,_decode_text,_mean_max_prob,_weighted_mean,run_method,_can_online,_encode,_prompt_ids,_shared_decode
from .parsing import answers_equivalent,extract_answer,extract_boxed_continuation,extract_explicit_answer,classify_error
from .calibration import fit_calibration,merge_calibration_shards
from .telemetry import TelemetryWriter,check_gate,mcnemar_p,paired_bootstrap_ci,reset_peak_hbm,peak_hbm_gb

def _json(path):return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
def _engine(args):return InferenceEngine(args.model,device=getattr(args,"device","auto"),dtype=getattr(args,"dtype","bfloat16"))
def _add_model(p):
    p.add_argument("--model",default="/root/work/models/Qwen2.5-7B-Instruct");p.add_argument("--dtype",default="bfloat16",choices=["float16","bfloat16","float32"]);p.add_argument("--device",default="auto")
def build_parser():
    p=argparse.ArgumentParser(prog="tts-budget");sub=p.add_subparsers(dest="command",required=True)
    h=sub.add_parser("health-check");_add_model(h);h.add_argument("--gsm8k-dir");h.add_argument("--data-dir");h.add_argument("--output","--output-dir",dest="output",default="outputs/health_check");h.add_argument("--limit",type=int,default=50);h.add_argument("--dtypes",default="float16,bfloat16,float32")
    c=sub.add_parser("calibrate");_add_model(c);c.add_argument("--dataset",default="math500",choices=["gsm8k","math500","arc_c"]);c.add_argument("--data-dir");c.add_argument("--gsm8k-dir");c.add_argument("--n-cal",type=int,default=250);c.add_argument("--seed",type=int,default=0);c.add_argument("--max-tokens",type=int,default=384);c.add_argument("--shard-idx",type=int,default=0);c.add_argument("--num-shards",type=int,default=1);c.add_argument("--output",default="outputs/calibration.json")
    mc=sub.add_parser("merge-calibration");mc.add_argument("--shards",required=True);mc.add_argument("--dataset",required=True,choices=["gsm8k","math500","arc_c"]);mc.add_argument("--model",required=True);mc.add_argument("--delta",type=float,default=0.04);mc.add_argument("--seed",type=int,default=0);mc.add_argument("--data-dir");mc.add_argument("--gsm8k-dir");mc.add_argument("--output",required=True)
    e=sub.add_parser("eval");_add_model(e);e.add_argument("--dataset",required=True,choices=["gsm8k","math500","arc_c"]);e.add_argument("--split",default="test");e.add_argument("--data-dir");e.add_argument("--gsm8k-dir");e.add_argument("--method",default="greedy",choices=sorted(METHODS));e.add_argument("--output",default="outputs/run");e.add_argument("--calibration");e.add_argument("--limit",type=int);e.add_argument("--seed",type=int,default=0);e.add_argument("--max-tokens",type=int,default=1024);e.add_argument("--resume",action="store_true");e.add_argument("--batch-size",type=int,default=1);e.add_argument("--num-shards",type=int,default=1);e.add_argument("--shard-idx",type=int,default=0);e.add_argument("--ablate-no-depth-stop",action="store_true");e.add_argument("--ablate-no-width-realloc",action="store_true");e.add_argument("--ablate-no-contrastive-verify",action="store_true");e.add_argument("--ablate-no-slot-compaction",action="store_true");e.add_argument("--ablate-no-truncation-rescue",action="store_true");e.add_argument("--enable-truncation-rescue",action="store_true")
    me=sub.add_parser("merge-eval");me.add_argument("--shards",required=True);me.add_argument("--dataset",required=True,choices=["gsm8k","math500","arc_c"]);me.add_argument("--split",default="test");me.add_argument("--output",required=True);me.add_argument("--data-dir");me.add_argument("--gsm8k-dir")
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
        res={"n":len(ids),"mcnemar_p":mcnemar_p(correct,base),"bootstrap_ci95":[100*lo,100*hi],"acc_diff_pp":accdiff,"tok_reduction_pct":reduction,"premature_exit_error_rate":paired_pe,"paired_premature_exit_error_rate":paired_pe,"unpaired_premature_exit_error_rate":unpaired_pe}
        targets=[Path(args.run_dir)]
        if args.output and Path(args.output).resolve()!=Path(args.run_dir).resolve():
            targets.append(Path(args.output))
        for out in targets:
            out.mkdir(parents=True,exist_ok=True)
            summary=_json(out/"summary.json");summary["paired_stats_vs_baselines"]={**summary.get("paired_stats_vs_baselines",{}),Path(args.baseline_dir).name:res}
            (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
            dp=out/"layer_diagnostics.json";diag=_json(dp);diag["delta_vs_baseline"]={"acc_delta_pp":accdiff,"tok_reduction_pct":reduction}
            od=dict(diag.get("overthinking_dynamics") or {});od["premature_exit_error_rate"]=paired_pe;diag["overthinking_dynamics"]=od
            dp.write_text(json.dumps(diag,indent=2)+"\n")
        print(json.dumps(res,indent=2));return 0
    if args.command=="merge-eval":
        shard_dirs=[]
        for part in str(args.shards).split(","):
            spec=part.strip()
            if not spec:continue
            matches=sorted(glob.glob(spec)) if any(ch in spec for ch in "*?[") else [spec]
            for m in matches:
                mp=Path(m)
                shard_dirs.append(mp.parent if mp.name=="metrics.jsonl" else mp)
        if not shard_dirs:raise ValueError(f"no eval shard directories matched: {args.shards}")
        calibrated_methods={"veri_stop","deer","deepconf","spec_compress"}
        req_prov_keys=("method","model","dtype","dataset","split","seed","max_tokens","prompt_sha256","ablations","calibration_sha256","num_shards","shard_idx")
        non_null_keys=("method","model","dtype","dataset","split","prompt_sha256","num_shards","shard_idx")
        prov_keys=("method","model","dtype","dataset","split","seed","max_tokens","prompt_sha256","ablations","calibration_sha256")
        ref_meta=None;expected_num_shards=None;seen_shards=set();by_pid={};shard0_diag={};shard0_summary={};expected_n_params=None
        for sdir in shard_dirs:
            mp=sdir/"run_meta.json";fp=sdir/"metrics.jsonl";sp=sdir/"summary.json"
            if not mp.exists():raise FileNotFoundError(f"missing shard run_meta.json: {mp}")
            if not fp.exists():raise FileNotFoundError(f"missing shard metrics.jsonl: {fp}")
            if not sp.exists():raise ValueError(f"missing shard summary.json: {sp}")
            meta=json.loads(mp.read_text())
            missing_keys=[k for k in req_prov_keys if k not in meta]
            if missing_keys:
                raise ValueError(f"missing required provenance keys in {mp}: {missing_keys}")
            for k in non_null_keys:
                v=meta.get(k)
                if v is None or (isinstance(v,str) and not v.strip()):
                    raise ValueError(f"non-nullable provenance key '{k}' is empty or None in {mp}")
            seed_v=meta.get("seed")
            if not (isinstance(seed_v,int) and not isinstance(seed_v,bool)):
                raise ValueError(f"invalid provenance 'seed' in {mp}: {seed_v!r}")
            max_tok_v=meta.get("max_tokens")
            if not (isinstance(max_tok_v,int) and not isinstance(max_tok_v,bool) and max_tok_v>0):
                raise ValueError(f"invalid provenance 'max_tokens' in {mp}: {max_tok_v!r}")
            abl_keys={"depth","width","contrastive","truncation_rescue","slot_compaction"}
            abl_keys_with_rescue=abl_keys|{"baseline_rescue"}
            is_sha256=lambda s:isinstance(s,str) and len(s)==64 and all(ch in "0123456789abcdef" for ch in s.lower())
            psha_v=meta.get("prompt_sha256")
            if not is_sha256(psha_v):
                raise ValueError(f"invalid provenance 'prompt_sha256' in {mp}: {psha_v!r}")
            abl_v=meta.get("ablations")
            if not isinstance(abl_v,dict) or set(abl_v) not in (abl_keys,abl_keys_with_rescue) or not all(isinstance(v,bool) for v in abl_v.values()):
                raise ValueError(f"invalid provenance 'ablations' in {mp}: {abl_v!r}")
            cal_sha_v=meta.get("calibration_sha256")
            if (meta.get("method") in calibrated_methods or cal_sha_v is not None) and not is_sha256(cal_sha_v):
                raise ValueError(f"invalid provenance 'calibration_sha256' in {mp} for method {meta.get('method')!r}: {cal_sha_v!r}")
            ns=int(meta["num_shards"]);si=int(meta["shard_idx"])
            if ns<1 or not (0<=si<ns):raise ValueError(f"invalid shard topology in {mp}: shard_idx={si}, num_shards={ns}")
            if meta.get("dataset")!=args.dataset or meta.get("split")!=args.split:
                raise ValueError(f"shard dataset/split mismatch in {mp}: expected {args.dataset}/{args.split}, got {meta.get('dataset')}/{meta.get('split')}")
            if expected_num_shards is None:expected_num_shards=ns
            elif ns!=expected_num_shards:raise ValueError(f"inconsistent num_shards in {mp}: expected {expected_num_shards}, got {ns}")
            if si in seen_shards:raise ValueError(f"duplicate shard_idx {si} in {mp}")
            seen_shards.add(si)
            if ref_meta is None:ref_meta=meta
            else:
                for k in prov_keys:
                    if meta.get(k)!=ref_meta.get(k):
                        raise ValueError(f"provenance mismatch in {mp} for '{k}': expected {ref_meta.get(k)!r}, got {meta.get(k)!r}")
            s_data=json.loads(sp.read_text())
            s_meta=s_data.get("meta") if isinstance(s_data,dict) else None
            if not isinstance(s_meta,dict) or "n_params" not in s_meta:
                raise ValueError(f"missing meta.n_params in {sp}")
            np_val=s_meta.get("n_params")
            if isinstance(np_val,bool) or not isinstance(np_val,int) or np_val<=0:
                raise ValueError(f"invalid meta.n_params in {sp}: {np_val!r}")
            if expected_n_params is None:expected_n_params=np_val
            elif np_val!=expected_n_params:
                raise ValueError(f"inconsistent meta.n_params in {sp}: expected {expected_n_params}, got {np_val}")
            if si==0:
                dp=sdir/"layer_diagnostics.json"
                if not dp.exists():raise ValueError(f"missing shard-0 layer_diagnostics.json: {dp}")
                shard0_diag=json.loads(dp.read_text())
                shard0_summary=s_data
            for line in fp.read_text().splitlines():
                if not line.strip():continue
                row=json.loads(line)
                pid=row.get("problem_id")
                if not pid:raise ValueError(f"empty problem_id in {fp}")
                if pid in by_pid:raise ValueError(f"duplicate problem_id across shards: {pid}")
                by_pid[pid]=row
        if expected_num_shards is None or seen_shards!=set(range(expected_num_shards)):
            raise ValueError(f"incomplete shard set: expected 0..{(expected_num_shards or 0)-1}, got {sorted(seen_shards)}")
        official=load_dataset(args.dataset,args.split,data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir)
        expected_pids=[str(item["problem_id"]) for item in official]
        if len(expected_pids)!=len(set(expected_pids)):
            raise ValueError("official dataset contains duplicate problem_id values")
        if set(by_pid)!=set(expected_pids):
            missing=sorted(set(expected_pids)-set(by_pid));extra=sorted(set(by_pid)-set(expected_pids))
            raise ValueError(f"merged shard problem_ids do not match {args.dataset}/{args.split} (missing={len(missing)}, extra={len(extra)})")
        cal_diag=dict(shard0_diag.get("calibration") or {})
        if ref_meta.get("method") in calibrated_methods and not cal_diag:
            raise ValueError(f"missing or empty calibration diagnostics in shard-0 layer_diagnostics.json for method {ref_meta.get('method')!r}")
        if not cal_diag and ref_meta.get("calibration_path"):
            cal_diag=_json(ref_meta.get("calibration_path"))
        s0_meta=dict(shard0_summary.get("meta") or {})
        merged_meta={k:ref_meta.get(k) for k in ("method","model","dtype","dataset","split","seed","batch_size","max_tokens","prompt_sha256","ablations","calibration_path","calibration_sha256")}
        merged_meta["n_total"]=len(expected_pids)
        merged_meta["git_commit"]=s0_meta.get("git_commit",os.popen("git rev-parse HEAD 2>/dev/null").read().strip())
        merged_meta["hyperparams"]=s0_meta.get("hyperparams",{"max_tokens":ref_meta.get("max_tokens")})
        merged_meta["n_params"]=expected_n_params
        writer=TelemetryWriter(Path(args.output),meta=merged_meta,diagnostics={"calibration":cal_diag},resume=False)
        for pid in expected_pids:
            writer.write_problem(by_pid[pid])
        summary=writer.finalize();print(json.dumps(summary["overall"],indent=2));return 0
    if args.command=="merge-calibration":
        shard_paths=[]
        for part in str(args.shards).split(","):
            spec=part.strip()
            if not spec:continue
            matches=sorted(glob.glob(spec)) if any(ch in spec for ch in "*?[") else [spec]
            shard_paths.extend(matches)
        if not shard_paths:raise ValueError(f"no calibration shard files matched: {args.shards}")
        cal_items=load_dataset(args.dataset,"cal",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,n_cal=250,seed=args.seed)
        test_items=load_dataset(args.dataset,"test",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir)
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
        res=merge_calibration_shards(shard_paths,cal_items,test_items,model=args.model,dataset=args.dataset,delta=args.delta,seed=args.seed,out_path=out,expected_n_cal=250)
        print(json.dumps(res,indent=2));return 0
    if args.command=="calibrate":
        if args.num_shards<1:raise ValueError("--num-shards must be >= 1")
        if not (0<=args.shard_idx<args.num_shards):raise ValueError("--shard-idx must satisfy 0 <= shard_idx < num_shards")
        items=load_dataset(args.dataset,"cal",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,n_cal=args.n_cal,seed=args.seed)
        test=load_dataset(args.dataset,"test",data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir)
        overlap=assert_zero_overlap(items,test)
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
        sharded=args.num_shards>1
        prompt_sha256=hashlib.sha256(f"{args.dataset}\n{MATH_SYSTEM_PROMPT}".encode("utf-8")).hexdigest()
        provenance={"schema_version":3,"model":args.model,"dtype":args.dtype,"dataset":args.dataset,"max_tokens":int(args.max_tokens),"seed":int(args.seed),"num_shards":int(args.num_shards),"shard_idx":int(args.shard_idx),"prompt_sha256":prompt_sha256}
        target_items=[item for idx,item in enumerate(items) if idx%args.num_shards==args.shard_idx] if sharded else list(items)
        progress_path=Path(f"{out}.shard{args.shard_idx}.jsonl") if sharded else None
        cached_rows={}
        if progress_path is not None and progress_path.exists():
            for line_no,line in enumerate(progress_path.read_text().splitlines(),1):
                if not line.strip():continue
                try:
                    row=json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k,expected in provenance.items():
                    if k not in row or row[k]!=expected:
                        raise ValueError(f"calibration shard resume provenance mismatch in {progress_path} line {line_no} for '{k}': expected {expected!r}, got {row.get(k)!r}")
                pid=str(row.get("problem_id") or "").strip()
                if pid:cached_rows[pid]=row
        engine=None
        if any(str(it.get("problem_id") or f"cal_{i}") not in cached_rows for i,it in enumerate(target_items)):
            engine=_engine(args)
        def _lgc(rec):
            confs=rec.per_token_conf
            if not confs:return 0.0
            w=min(64,len(confs))
            return min(sum(confs[j:j+w])/w for j in range(max(1,len(confs)-w+1)))
        top1_probs=[]; geom_probs=[]; depth_errors=[]; deer_scores=[]; deer_errors=[]; lgcs=[]; width_lgcs=[]; width_errors=[]; margins=[]; correct=[]; problem_ids=[]
        kind="arc_c" if args.dataset=="arc_c" else "math"
        progress_fh=progress_path.open("a") if progress_path is not None else None
        try:
            for i,item in enumerate(target_items):
                pid=str(item.get("problem_id") or f"cal_{i}")
                if pid in cached_rows:
                    row=cached_rows[pid]
                    p1=float(row["confidence"]);gp1=float(row["depth_confidence"]);derr=bool(row["depth_errors"]);ds=float(row["deer"]);deerr=bool(row["deer_errors"]);lgc=float(row["deepconf"]);wlgc=float(row["width_confidence"]);werr=bool(row["width_errors"]);mg=float(row["margin"]);ok=bool(row["correct"])
                else:
                    gold=str(item.get("gold_answer",item.get("answer","")))
                    cal_sid=int(hashlib.sha256(f"{args.seed}:{pid}".encode()).hexdigest()[:8],16)
                    rec=None
                    probe_traces=[]
                    if hasattr(engine,"generate_records"):
                        try:
                            rec=engine.generate_records(item["problem"],max_new_tokens=args.max_tokens,temperature=0.0,num_return_sequences=1,dataset=args.dataset)[0]
                        except TypeError:
                            rec=engine.generate_records(item["problem"],max_new_tokens=args.max_tokens,temperature=0.0,num_return_sequences=1)[0]
                        generated=rec.text
                        probs=rec.per_token_top1_prob
                        p1=sum(probs)/max(1,len(probs)) if probs else 0.0
                        gp1=math.exp(sum(math.log(max(1e-12,p)) for p in probs)/len(probs)) if probs else 0.0
                        lgc=_lgc(rec)
                        mg=sum(rec.per_token_margin)/max(1,len(rec.per_token_margin)) if rec.per_token_margin else 0.0
                        # Real 2-probe agreement decision (k0=2 shared-KV probes at T=0.7) for tau_width calibration.
                        if _can_online(engine):
                            probe_res=_shared_decode(engine,_prompt_ids(engine,item["problem"],dataset=args.dataset),2,args.max_tokens,0.7,cal_sid,True)
                            probe_traces=list(probe_res["traces"])
                        else:
                            try:
                                probe_traces=list(engine.generate_records(item["problem"],max_new_tokens=args.max_tokens,temperature=0.7,num_return_sequences=2,seed=cal_sid,dataset=args.dataset))
                            except TypeError:
                                try:
                                    probe_traces=list(engine.generate_records(item["problem"],max_new_tokens=args.max_tokens,temperature=0.7,num_return_sequences=2,seed=cal_sid))
                                except TypeError:
                                    probe_traces=list(engine.generate_records(item["problem"],max_new_tokens=args.max_tokens,temperature=0.7,num_return_sequences=2))
                        probe_answers=[extract_answer(t.text,kind) for t in probe_traces]
                        agreed=bool(len(probe_answers)==2 and probe_answers[0] and probe_answers[0]==probe_answers[1])
                        probe_correct=agreed and bool(answers_equivalent(probe_answers[0],gold,kind))
                        werr=bool(agreed and not probe_correct)
                        wlgc=min((_lgc(t) for t in probe_traces),default=0.0)
                    else:
                        try:
                            measured=engine.score_prompt(item["problem"],dataset=args.dataset)
                        except TypeError:
                            measured=engine.score_prompt(item["problem"])
                        p1=float(measured.get("top1_prob",0.0))
                        gp1=p1
                        lgc=float(measured.get("confidence",0.0))
                        mg=float(measured.get("margin",0.0))
                        try:
                            generated=engine.generate(item["problem"],max_new_tokens=args.max_tokens,temperature=0.0,dataset=args.dataset)[0]
                        except TypeError:
                            generated=engine.generate(item["problem"],max_new_tokens=args.max_tokens,temperature=0.0)[0]
                        wlgc=lgc;werr=not bool(answers_equivalent(generated,gold,kind))
                    ok=bool(answers_equivalent(generated,gold,kind))
                    derr=not ok
                    ds=p1
                    deerr=not ok
                    # Exact 16-token VERI_SUFFIX and DEER_SUFFIX probes at runtime-matched trigger steps.
                    if _can_online(engine):
                        import torch
                        prompt_ids=_prompt_ids(engine,item["problem"],dataset=args.dataset)
                        prompt_ids=prompt_ids if prompt_ids.ndim==2 else prompt_ids.unsqueeze(0)
                        gp1=0.0;derr=False
                        if probe_traces and probe_traces[0].token_ids:
                            tr0=probe_traces[0]
                            shared_p=prefill_shared_prefix(engine.model,prompt_ids,1)
                            logits0=shared_p["logits"][0].float();probs0=logits0.softmax(-1)
                            prefix_h=float((-(probs0*probs0.clamp_min(1e-12).log()).sum()).detach().cpu())
                            hist=list(tr0.per_token_entropy or [])
                            t_trig=None
                            for step in range(64,len(tr0.token_ids),64):
                                text_s=_decode_text(engine,tr0.token_ids[:step])
                                has_explicit=bool(extract_explicit_answer(text_s,kind))
                                if not (has_explicit or (step>=192 and "\n\n" in text_s)):
                                    continue
                                h_s=hist[:step]
                                if not h_s:
                                    continue
                                recent_h=_weighted_mean(h_s[-16:])
                                if recent_h<prefix_h:
                                    t_trig=step
                                    break
                            if t_trig is not None:
                                trig_ids=torch.tensor(tr0.token_ids[:t_trig],device=prompt_ids.device,dtype=prompt_ids.dtype).reshape(1,-1)
                                prefix_ids=torch.cat((prompt_ids,trig_ids),dim=1)
                                dp=prefill_prefix_tokens(engine.model,prefix_ids,1)
                                probe_ids=_encode(engine,VERI_SUFFIX)
                                if probe_ids is not None:
                                    dprobe=run_kv_shared_probe(engine.model,dp["past_key_values"],dp["attention_mask"],dp["position_ids"],probe_ids,16,tokenizer=engine.tokenizer)
                                    gp1=float(dprobe.geom_prob)
                                    probe_ans=extract_boxed_continuation(dprobe.text,kind)
                                    derr=bool(probe_ans) and not bool(answers_equivalent(probe_ans,gold,kind))
                        ds=0.0;deerr=False
                        if rec is not None and rec.token_ids:
                            t_deer=None
                            for step in range(16,len(rec.token_ids)+1,16):
                                text_d=_decode_text(engine,rec.token_ids[:step])
                                if any(c in text_d for c in ("Wait", "Alternatively", "**Final Answer**")) or (step >= 96 and "\n\n" in text_d):
                                    t_deer=step
                                    break
                            if t_deer is not None:
                                deer_trig_ids=torch.tensor(rec.token_ids[:t_deer],device=prompt_ids.device,dtype=prompt_ids.dtype).reshape(1,-1)
                                deer_prefix_ids=torch.cat((prompt_ids,deer_trig_ids),dim=1)
                                deer_dp=prefill_prefix_tokens(engine.model,deer_prefix_ids,1)
                                deer_ids=_encode(engine,DEER_SUFFIX)
                                if deer_ids is not None:
                                    deer_probe=run_kv_shared_probe(engine.model,deer_dp["past_key_values"],deer_dp["attention_mask"],deer_dp["position_ids"],deer_ids,16,tokenizer=engine.tokenizer)
                                    ds=float(_mean_max_prob(deer_probe))
                                    deer_ans=extract_boxed_continuation(deer_probe.text,kind)
                                    deerr=bool(deer_ans) and not bool(answers_equivalent(deer_ans,gold,kind))
                    if progress_fh is not None:
                        rec_out={**provenance,"problem_id":pid,"confidence":float(p1),"depth_confidence":float(gp1),"depth_errors":derr,"width_confidence":float(wlgc),"deepconf":float(lgc),"deer":float(ds),"deer_errors":deerr,"margin":float(mg),"correct":ok,"width_errors":werr}
                        progress_fh.write(json.dumps(rec_out)+"\n");progress_fh.flush()
                problem_ids.append(pid);top1_probs.append(float(p1)); geom_probs.append(float(gp1)); depth_errors.append(bool(derr)); deer_scores.append(float(ds)); deer_errors.append(bool(deerr)); lgcs.append(float(lgc)); width_lgcs.append(float(wlgc)); width_errors.append(bool(werr)); margins.append(float(mg)); correct.append(bool(ok))
        finally:
            if progress_fh is not None:progress_fh.close()
        scores={"confidence":top1_probs,"depth_confidence":geom_probs,"depth_errors":depth_errors,"deer":deer_scores,"deer_errors":deer_errors,"width_confidence":width_lgcs,"deepconf":lgcs,"margin":margins,"correct":correct,"width_errors":width_errors}
        if sharded:
            shard_payload={**scores,"problem_ids":problem_ids,**provenance,"n_cal":len(items),"sha256_overlap_count":overlap}
            out.write_text(json.dumps(shard_payload,indent=2)+"\n");print(json.dumps({"shard_idx":args.shard_idx,"num_shards":args.num_shards,"n_items":len(problem_ids),"n_cal":len(items),"sha256_overlap_count":overlap,"output":str(out)},indent=2));return 0
        res=fit_calibration(items,test,scores=scores,out_path=out,model=args.model,dataset=args.dataset,dtype=args.dtype,max_tokens=int(args.max_tokens),seed=int(args.seed),prompt_sha256=prompt_sha256);print(json.dumps(res,indent=2));return 0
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
    if args.num_shards<1:raise ValueError("--num-shards must be >= 1")
    if not (0<=args.shard_idx<args.num_shards):raise ValueError("--shard-idx must satisfy 0 <= shard_idx < num_shards")
    rows=load_dataset(args.dataset,args.split,data_dir=args.data_dir,gsm8k_dir=args.gsm8k_dir,limit=args.limit)
    if args.num_shards>1:
        rows=[item for idx,item in enumerate(rows) if idx%args.num_shards==args.shard_idx]
    calibrated={"veri_stop","deer","deepconf","spec_compress"}
    cal=_json(args.calibration)
    prompt_sha256=hashlib.sha256(f"{args.dataset}\n{MATH_SYSTEM_PROMPT}".encode("utf-8")).hexdigest()
    if args.method in calibrated:
        if not args.calibration or not cal:raise ValueError(f"{args.method} requires --calibration")
        if cal.get("model")!=args.model or cal.get("dataset")!=args.dataset:raise ValueError("calibration model/dataset mismatch")
        if cal.get("dtype") is not None and cal.get("dtype")!=args.dtype:
            raise ValueError(f"calibration dtype mismatch: expected {args.dtype!r}, got {cal.get('dtype')!r}")
        if cal.get("max_tokens") is not None and int(cal.get("max_tokens"))!=int(args.max_tokens):
            raise ValueError(f"calibration max_tokens mismatch: expected {int(args.max_tokens)}, got {cal.get('max_tokens')!r}")
        if cal.get("prompt_sha256") is not None and str(cal.get("prompt_sha256"))!=prompt_sha256:
            raise ValueError(f"calibration prompt_sha256 mismatch: expected {prompt_sha256!r}, got {cal.get('prompt_sha256')!r}")
    cal_sha256=hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest() if args.calibration and Path(args.calibration).exists() else None
    ablations={"depth":args.ablate_no_depth_stop,"width":args.ablate_no_width_realloc,"contrastive":args.ablate_no_contrastive_verify,"slot_compaction":args.ablate_no_slot_compaction,"truncation_rescue":args.ablate_no_truncation_rescue}
    if args.enable_truncation_rescue:
        ablations["baseline_rescue"]=True
    eval_meta={"method":args.method,"model":args.model,"dtype":args.dtype,"dataset":args.dataset,"split":args.split,"seed":args.seed,"batch_size":args.batch_size,"max_tokens":int(args.max_tokens),"prompt_sha256":prompt_sha256,"n_total":len(rows),"calibration_path":str(args.calibration or ""),"calibration_sha256":cal_sha256,"ablations":ablations,"git_commit":os.popen("git rev-parse HEAD 2>/dev/null").read().strip(),"hyperparams":{"max_tokens":args.max_tokens}}
    if args.num_shards>1:
        eval_meta["num_shards"]=int(args.num_shards)
        eval_meta["shard_idx"]=int(args.shard_idx)
    out=Path(args.output);writer=TelemetryWriter(out,meta=eval_meta,diagnostics={"calibration":cal},resume=args.resume)
    done={x.get("problem_id") for x in writer.rows};engine=_engine(args)
    writer.meta["n_params"]=sum(p.numel() for p in engine.model.parameters())
    for item in rows:
        if item["problem_id"] in done:continue
        reset_peak_hbm();start=time.perf_counter()
        result=run_method(item,engine,args.method,dataset=args.dataset,seed=args.seed,calibration=cal,max_tokens=args.max_tokens,ablate_no_depth_stop=args.ablate_no_depth_stop,ablate_no_width_realloc=args.ablate_no_width_realloc,ablate_no_contrastive_verify=args.ablate_no_contrastive_verify,ablate_no_slot_compaction=args.ablate_no_slot_compaction,ablate_no_truncation_rescue=args.ablate_no_truncation_rescue,enable_truncation_rescue=args.enable_truncation_rescue)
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
