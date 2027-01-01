"""Method-specific split-conformal thresholds and calibration diagnostics."""
from __future__ import annotations
import json,math
from pathlib import Path
from .datasets import assert_zero_overlap,normalized_problem_hash

def _quantile(values,q,clip_unit=False):
    if not values:return 0.
    xs=sorted((max(0.,min(1.,float(x))) if clip_unit else float(x)) for x in values);return xs[min(len(xs)-1,max(0,math.ceil(q*len(xs))-1))]
def _auc(scores,correct):
    pos=[float(s) for s,y in zip(scores,correct) if y];neg=[float(s) for s,y in zip(scores,correct) if not y]
    return sum(1 if x>y else .5 if x==y else 0 for x in pos for y in neg)/(len(pos)*len(neg)) if pos and neg else .5
def calibration_metrics(confidence,correct):
    n=min(len(confidence),len(correct));c=[max(0.,min(1.,float(x))) for x in confidence[:n]];y=[bool(x) for x in correct[:n]]
    if not n:return {"ece":0.,"auroc_conf_vs_correct":.5,"brier_score":0.}
    bins=[[] for _ in range(10)]
    for a,b in zip(c,y):bins[min(9,int(a*10))].append((a,b))
    ece=sum(len(z)/n*abs(sum(a for a,_ in z)/len(z)-sum(b for _,b in z)/len(z)) for z in bins if z)
    return {"ece":ece,"auroc_conf_vs_correct":_auc(c,y),"brier_score":sum((a-int(b))**2 for a,b in zip(c,y))/n}
def _risk_threshold(scores,errors,delta,alpha=0.05):
    raw_scores=[float(x) for x in scores]
    for v in raw_scores:
        if not math.isfinite(v):raise ValueError(f"non-finite calibration score: {v}")
    errs=list(map(bool,errors))
    n=min(len(raw_scores),len(errs))
    if n==0:return None
    pairs=sorted(zip(raw_scores[:n],errs[:n]),reverse=True)
    # Conformal Risk Control (Angelopoulos et al., ICLR 2024):
    # L_i(lambda) = I[s_i >= lambda and e_i = 1] in {0, 1}.
    # Require finite-sample risk (bad + 1) / (n + 1) <= delta over ALL n calibration examples.
    # Commit threshold only at the end of each tie group so all tied items are included in bad.
    # Return None (unconditional fail-closed disable sentinel) when no threshold satisfies CRC.
    chosen=None;bad=0;i=0
    while i<n:
        score=pairs[i][0]
        while i<n and pairs[i][0]==score:
            bad+=int(pairs[i][1]);i+=1
        ub=(bad+1)/(n+1)
        if ub<=delta:chosen=score
        else:break
    return chosen

def fit_calibration(cal_items,test_items=None,*,scores=None,delta=.04,n_cal=None,out_path="calibration.json",model="unknown",dataset="unknown",dtype=None,max_tokens=None,seed=None,prompt_sha256=None):
    if len(cal_items)!=250:raise ValueError(f"calibration requires exactly 250 training examples, got {len(cal_items)}")
    if test_items is None:raise ValueError("disjoint test items are required to certify calibration leakage")
    overlap=assert_zero_overlap(cal_items,test_items)
    s=scores or {};confidence=list(s.get("confidence",[]));correct=list(s.get("correct",[]));n=min(len(confidence),len(correct))
    if n<200:raise ValueError("at least 200 measured calibration scores are required")
    confidence=confidence[:n];correct=correct[:n];errors=[not bool(x) for x in correct]
    raw_depth_errors=s.get("depth_errors")
    depth_errors=[bool(x) for x in raw_depth_errors[:n]] if (raw_depth_errors is not None and len(raw_depth_errors)>=n) else errors
    raw_width_errors=s.get("width_errors")
    width_errors=[bool(x) for x in raw_width_errors[:n]] if (raw_width_errors is not None and len(raw_width_errors)>=n) else errors
    raw_deer_errors=s.get("deer_errors")
    deer_errors=[bool(x) for x in raw_deer_errors[:n]] if (raw_deer_errors is not None and len(raw_deer_errors)>=n) else errors
    result={"model":model,"dataset":dataset,"n_cal":len(cal_items) if n_cal is None else int(n_cal),"delta":float(delta),"sha256_overlap_count":overlap,
      "tau_depth":_risk_threshold(s.get("depth_confidence",confidence),depth_errors,delta),"tau_width":_risk_threshold(s.get("width_confidence",confidence),width_errors,delta),"deepconf_s":_quantile(s.get("deepconf",confidence),.25),"deer_lambda":_risk_threshold(s.get("deer",confidence),deer_errors,delta),"margin_tau":_quantile(s.get("margin",[0.]*n),.25),**calibration_metrics(confidence,correct)}
    if dtype is not None:result["dtype"]=dtype
    if max_tokens is not None:result["max_tokens"]=int(max_tokens)
    if seed is not None:result["seed"]=int(seed)
    if prompt_sha256 is not None:result["prompt_sha256"]=str(prompt_sha256)
    margins=s.get("margin",[]);result["auroc_margin_vs_correct"]=_auc(margins,correct) if len(margins)>=n else .5
    result["premature_exit_error_rate"]=sum(errors)/n
    result["depth_premature_exit_error_rate"]=sum(depth_errors)/n
    result["width_premature_exit_error_rate"]=sum(width_errors)/n
    result["deer_premature_exit_error_rate"]=sum(deer_errors)/n
    Path(out_path).parent.mkdir(parents=True,exist_ok=True)
    Path(out_path).write_text(json.dumps(result,indent=2)+"\n");return result

_SCORE_KEYS=("confidence","depth_confidence","width_confidence","deepconf","deer","margin","correct","depth_errors","width_errors","deer_errors")

def merge_calibration_shards(shard_paths,cal_items,test_items,*,model,dataset,delta=.04,dtype=None,max_tokens=None,seed=None,prompt_sha256=None,out_path="calibration.json",expected_n_cal=250):
    if not shard_paths:raise ValueError("at least one calibration shard file is required")
    if len(cal_items)!=expected_n_cal:raise ValueError(f"calibration requires exactly {expected_n_cal} training examples, got {len(cal_items)}")
    by_pid={};expected_num_shards=None;seen_shard_indices=set();expected_dtype=dtype;expected_max_tokens=int(max_tokens) if max_tokens is not None else None;expected_seed=int(seed) if seed is not None else None;expected_prompt_sha256=str(prompt_sha256).strip() if prompt_sha256 is not None else None
    for raw_path in shard_paths:
        p=Path(raw_path)
        if not p.exists():raise FileNotFoundError(f"calibration shard not found: {p}")
        data=json.loads(p.read_text())
        if data.get("model")!=model:raise ValueError(f"shard model mismatch in {p}: expected {model}, got {data.get('model')}")
        if data.get("dataset")!=dataset:raise ValueError(f"shard dataset mismatch in {p}: expected {dataset}, got {data.get('dataset')}")
        sv=data.get("schema_version")
        if type(sv) is not int or sv!=3:raise ValueError(f"shard schema_version mismatch in {p}: expected 3, got {sv!r}")
        if int(data.get("sha256_overlap_count",-1))!=0:raise ValueError(f"shard overlap check failed in {p}: sha256_overlap_count={data.get('sha256_overlap_count')}")
        ns=data.get("num_shards");si=data.get("shard_idx")
        if ns is None or si is None:raise ValueError(f"shard topology missing num_shards/shard_idx in {p}")
        ns=int(ns);si=int(si)
        if ns<1 or not (0<=si<ns):raise ValueError(f"invalid shard topology in {p}: shard_idx={si}, num_shards={ns}")
        if expected_num_shards is None:expected_num_shards=ns
        elif ns!=expected_num_shards:raise ValueError(f"inconsistent num_shards in {p}: expected {expected_num_shards}, got {ns}")
        if si in seen_shard_indices:raise ValueError(f"duplicate shard_idx {si} in {p}")
        seen_shard_indices.add(si)
        dtype_val=data.get("dtype");max_tok_val=data.get("max_tokens");seed_val=data.get("seed");psha_val=data.get("prompt_sha256")
        if dtype_val is None or max_tok_val is None:
            raise ValueError(f"shard provenance missing dtype/max_tokens in {p}")
        if seed_val is None:
            raise ValueError(f"shard provenance missing seed in {p}")
        if psha_val is None or not str(psha_val).strip():
            raise ValueError(f"shard provenance missing prompt_sha256 in {p}")
        max_tok_val=int(max_tok_val);seed_val=int(seed_val);psha_val=str(psha_val).strip()
        if expected_dtype is None:expected_dtype=dtype_val
        elif dtype_val!=expected_dtype:raise ValueError(f"inconsistent dtype across shards in {p}: expected {expected_dtype}, got {dtype_val}")
        if expected_max_tokens is None:expected_max_tokens=max_tok_val
        elif max_tok_val!=expected_max_tokens:raise ValueError(f"inconsistent max_tokens across shards in {p}: expected {expected_max_tokens}, got {max_tok_val}")
        if expected_seed is None:expected_seed=seed_val
        elif seed_val!=expected_seed:raise ValueError(f"inconsistent seed across shards in {p}: expected {expected_seed}, got {seed_val}")
        if expected_prompt_sha256 is None:expected_prompt_sha256=psha_val
        elif psha_val!=expected_prompt_sha256:raise ValueError(f"inconsistent prompt_sha256 across shards in {p}: expected {expected_prompt_sha256}, got {psha_val}")
        pids=list(data.get("problem_ids",[]))
        expected_shard_pids=[str(item.get("problem_id") or "").strip() for idx,item in enumerate(cal_items) if idx%ns==si]
        if [str(pid or "").strip() for pid in pids]!=expected_shard_pids:
            raise ValueError(f"shard {p} problem_ids do not match expected modulo assignment for shard_idx={si}/{ns}")
        for key in _SCORE_KEYS:
            vals=data.get(key)
            if vals is None or len(vals)!=len(pids):
                raise ValueError(f"shard {p} field '{key}' length mismatch vs problem_ids ({len(pids)})")
            if key not in ("correct","depth_errors","width_errors","deer_errors"):
                for idx,v in enumerate(vals):
                    try:fv=float(v)
                    except (TypeError,ValueError):raise ValueError(f"non-numeric score in shard {p} field '{key}' at index {idx}: {v!r}")
                    if not math.isfinite(fv):
                        raise ValueError(f"non-finite score in shard {p} field '{key}' at index {idx}: {v!r}")
        for idx,pid in enumerate(pids):
            pid_s=str(pid or "").strip()
            if not pid_s:raise ValueError(f"empty problem_id in shard {p} at index {idx}")
            if pid_s in by_pid:raise ValueError(f"duplicate problem_id across shards: {pid_s}")
            by_pid[pid_s]={key:data[key][idx] for key in _SCORE_KEYS}
    if expected_num_shards is not None and (len(shard_paths)!=expected_num_shards or seen_shard_indices!=set(range(expected_num_shards))):
        raise ValueError(f"incomplete or invalid shard set: expected {expected_num_shards} shards covering 0..{expected_num_shards-1}, got {len(shard_paths)} files covering {sorted(seen_shard_indices)}")
    if len(by_pid)!=expected_n_cal:
        raise ValueError(f"expected exactly {expected_n_cal} unique problem_ids across shards, got {len(by_pid)}")
    expected_pids=[str(item.get("problem_id") or "").strip() for item in cal_items]
    if all(expected_pids) and set(by_pid)!=set(expected_pids):
        missing=sorted(set(expected_pids)-set(by_pid));extra=sorted(set(by_pid)-set(expected_pids))
        raise ValueError(f"merged shard problem_ids do not match calibration split (missing={len(missing)}, extra={len(extra)})")
    ordered_pids=expected_pids if all(expected_pids) else sorted(by_pid)
    merged_scores={key:[by_pid[pid][key] for pid in ordered_pids] for key in _SCORE_KEYS}
    return fit_calibration(cal_items,test_items,scores=merged_scores,delta=delta,n_cal=expected_n_cal,out_path=out_path,model=model,dataset=dataset,dtype=expected_dtype,max_tokens=expected_max_tokens,seed=expected_seed,prompt_sha256=expected_prompt_sha256)
