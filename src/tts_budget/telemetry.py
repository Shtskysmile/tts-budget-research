"""Incremental run telemetry, paired statistics, and fail-closed gate."""
from __future__ import annotations
import json,math,random,statistics,time
from pathlib import Path
from collections import Counter,defaultdict
DIAGNOSTIC_DEFAULT={"calibration":{"ece":0.,"auroc_conf_vs_correct":.5,"auroc_margin_vs_correct":.5,"brier_score":0.,"n_cal":0,"tau_depth":0.,"tau_width":0.,"sha256_overlap_count":0},"entropy_by_stage":{},"trigger_rates":{},"overthinking_dynamics":{"premature_exit_error_rate":None},"delta_vs_baseline":{},"red_flags":[]}
def mcnemar_p(a,b):
    if len(a)!=len(b):raise ValueError("paired arrays must have same length")
    x=sum(bool(i) and not bool(j) for i,j in zip(a,b));y=sum(not bool(i) and bool(j) for i,j in zip(a,b));n=x+y
    return min(1.,2*sum(math.comb(n,i) for i in range(min(x,y)+1))/(2**n)) if n else 1.
def paired_bootstrap_ci(a,b,n_resamples=10000,seed=0,confidence=.95):
    if len(a)!=len(b) or not a:raise ValueError("paired nonempty arrays required")
    d=[float(x)-float(y) for x,y in zip(a,b)];r=random.Random(seed);n=len(d);v=sorted(sum(d[r.randrange(n)] for _ in range(n))/n for _ in range(n_resamples));q=(1-confidence)/2
    return v[int(q*(n_resamples-1))],v[int((1-q)*(n_resamples-1))]
def estimate_flops(n_params,tokens,attention_flops=0):return 2*int(n_params)*int(tokens)+int(attention_flops)
def peak_hbm_gb():
    try:
        import torch
        if hasattr(torch,"npu") and torch.npu.is_available():return torch.npu.max_memory_allocated()/1024**3
        if torch.cuda.is_available():return torch.cuda.max_memory_allocated()/1024**3
    except Exception:pass
    return 0.
def reset_peak_hbm():
    try:
        import torch
        if hasattr(torch,"npu") and torch.npu.is_available():torch.npu.reset_peak_memory_stats()
        elif torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    except Exception:pass
def check_gate(diagnostics,metrics,n_min=200):
    c=diagnostics.get("calibration",{});o=diagnostics.get("overthinking_dynamics",{});d=diagnostics.get("delta_vs_baseline",{});flags=[]
    pids=[r.get("problem_id") for r in metrics if isinstance(r,dict) and r.get("problem_id")]
    unique_ids=set(pids)
    if len(metrics)<n_min or len(unique_ids)<n_min:flags.append("N_BELOW_200")
    if len(unique_ids)!=len(metrics):flags.append("DUPLICATE_PROBLEM_IDS")
    overlap=c.get("sha256_overlap_count")
    if overlap is None or overlap!=0:flags.append("OVERLAP_OR_MISSING_AUDIT")
    auroc=c.get("auroc_conf_vs_correct")
    if auroc is None or not math.isfinite(float(auroc)) or float(auroc)<.60:flags.append("LOW_AUROC")
    pe=o.get("premature_exit_error_rate")
    if pe is None or not math.isfinite(float(pe)):flags.append("MISSING_PREMATURE_EXIT")
    elif float(pe)>.04:flags.append("HIGH_PREMATURE_EXIT")
    acc_raw=d.get("acc_delta_pp");tok_raw=d.get("tok_reduction_pct")
    if acc_raw is None or tok_raw is None or not math.isfinite(float(acc_raw)) or not math.isfinite(float(tok_raw)):
        flags.append("NON_FINITE_DELTA");flags.append("PARETO_CRITERION_NOT_MET")
    else:
        acc=float(acc_raw);tok=float(tok_raw)
        if acc< -1.5:flags.append("ACCURACY_COLLAPSE")
        if not ((tok>=15 and acc>=-1.) or (acc>=2 and tok>=0)):flags.append("PARETO_CRITERION_NOT_MET")
    return {"passed":not flags,"n":len(metrics),"unique_n":len(set(pids)),"flags":flags}
class TelemetryWriter:
    def __init__(self,out_dir,meta=None,diagnostics=None,resume=False):
        self.out=Path(out_dir);self.out.mkdir(parents=True,exist_ok=True);self.meta=dict(meta or {});self.diagnostics=diagnostics or {};self.rows=[];self.log_lines=[];self.path=self.out/"metrics.jsonl"
        self.identity={k:self.meta.get(k) for k in ("method","model","dataset","split","seed","dtype","batch_size","max_tokens","prompt_sha256","ablations","calibration_path","calibration_sha256")}
        if self.meta.get("num_shards") is not None and int(self.meta.get("num_shards"))>1:
            self.identity["num_shards"]=int(self.meta["num_shards"])
            self.identity["shard_idx"]=int(self.meta["shard_idx"])
        if resume and self.path.exists():
            hp=self.out/"run_meta.json"
            if not hp.exists():raise ValueError("resume refused: missing run identity metadata")
            old=json.loads(hp.read_text())
            if old!=self.identity:raise ValueError("resume refused: run identity mismatch")
            raw=self.path.read_text(encoding="utf-8")
            needs_newline=bool(raw) and not raw.endswith("\n")
            lines=[line for line in raw.splitlines() if line.strip()]
            valid=[];seen_pids=set();dropped=False
            for idx,line in enumerate(lines):
                try:row=json.loads(line)
                except json.JSONDecodeError as exc:
                    if idx==len(lines)-1:
                        dropped=True
                        break
                    raise ValueError(f"resume refused: malformed interior JSON line {idx+1} in {self.path}") from exc
                if not isinstance(row,dict):
                    raise ValueError(f"resume refused: non-object JSON line {idx+1} in {self.path}")
                pid=row.get("problem_id")
                if pid in seen_pids:
                    raise ValueError(f"resume refused: duplicate problem_id {pid!r} in {self.path}")
                seen_pids.add(pid)
                valid.append(row)
            self.rows=valid
            # Drop a malformed/incomplete final line or normalize a missing trailing newline before future appends.
            if dropped or needs_newline:
                with self.path.open("w",encoding="utf-8") as f:
                    for row in valid:f.write(json.dumps(row,ensure_ascii=False)+"\n")
                    f.flush()
        else:
            self.path.write_text("");(self.out/"run_meta.json").write_text(json.dumps(self.identity,sort_keys=True,indent=2)+"\n")
        self.log("[START] run initialized")
    def log(self,line):self.log_lines.append(str(line))
    def write_problem(self,row):
        pid=row.get("problem_id")
        if any(x.get("problem_id")==pid for x in self.rows):raise ValueError(f"duplicate problem_id {pid}")
        self.rows.append(dict(row))
        with self.path.open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
    def finalize(self,paired=None):
        d=json.loads(json.dumps(DIAGNOSTIC_DEFAULT));d.update(self.diagnostics)
        od=dict(d.get("overthinking_dynamics") or {})
        if self.rows:
            pe_count=sum((bool(r.get("depth_stopped")) or bool(r.get("width_early_exited"))) and not bool(r.get("correct")) for r in self.rows)
            od["premature_exit_error_rate"]=pe_count/len(self.rows)
        elif od.get("premature_exit_error_rate") is None:
            od["premature_exit_error_rate"]=None
        d["overthinking_dynamics"]=od
        (self.out/"layer_diagnostics.json").write_text(json.dumps(d,indent=2)+"\n")
        toks=[r.get("total_generated_tokens",0) for r in self.rows];lat=[r.get("latency_sec",0) for r in self.rows];correct=[bool(r.get("correct")) for r in self.rows];params=int(self.meta.get("n_params",0))
        overall={"accuracy":sum(correct)/len(correct) if correct else 0,"total_tokens_mean":statistics.mean(toks) if toks else 0,"total_tokens_median":statistics.median(toks) if toks else 0,"mean_tflops":(statistics.mean([estimate_flops(params,int(r.get("prefill_tokens",0))+int(r.get("total_generated_tokens",0)),2*max(1,int(r.get("total_generated_tokens",0)))**2)/float(r.get("latency_sec",1)) / 1e12 for r in self.rows if float(r.get("latency_sec",0))>0]) if any(float(r.get("latency_sec",0))>0 for r in self.rows) else 0.),"sec_per_q":statistics.mean(lat) if lat else 0,"tokens_per_sec":sum(toks)/sum(lat) if sum(lat)>0 else 0,"peak_hbm_gb":max((r.get("peak_hbm_gb",0) for r in self.rows),default=0)}
        summary={"meta":{**self.meta,"n_total":len(self.rows),"timestamp":self.meta.get("timestamp",time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))},"overall":overall,"paired_stats_vs_baselines":paired or {},"stratified":{}}
        (self.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");self.log("[DONE] run complete");(self.out/"run.log").write_text("\n".join(self.log_lines)+"\n");return summary
