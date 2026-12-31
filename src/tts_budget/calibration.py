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
    if not raw_scores:return 1.0
    pairs=sorted(zip(raw_scores,map(bool,errors)),reverse=True)
    # Fail closed: if no threshold satisfies the one-sided Hoeffding risk bound,
    # return a threshold strictly above all observed scores so the guard stays off.
    chosen=max(raw_scores)+1e-6;count=0;bad=0
    for score,error in pairs:
        count+=1;bad+=int(error)
        ub=bad/count+math.sqrt(math.log(2.0/alpha)/(2.0*count))
        if ub<=delta:chosen=score
    return chosen

def fit_calibration(cal_items,test_items=None,*,scores=None,delta=.04,n_cal=None,out_path="calibration.json",model="unknown",dataset="unknown"):
    if len(cal_items)!=250:raise ValueError(f"calibration requires exactly 250 training examples, got {len(cal_items)}")
    if test_items is None:raise ValueError("disjoint test items are required to certify calibration leakage")
    overlap=assert_zero_overlap(cal_items,test_items)
    s=scores or {};confidence=list(s.get("confidence",[]));correct=list(s.get("correct",[]));n=min(len(confidence),len(correct))
    if n<200:raise ValueError("at least 200 measured calibration scores are required")
    confidence=confidence[:n];correct=correct[:n];errors=[not bool(x) for x in correct]
    result={"model":model,"dataset":dataset,"n_cal":len(cal_items) if n_cal is None else int(n_cal),"delta":float(delta),"sha256_overlap_count":overlap,
      "tau_depth":_risk_threshold(s.get("depth_confidence",confidence),errors,delta),"tau_width":_risk_threshold(s.get("width_confidence",confidence),errors,delta),"deepconf_s":_quantile(s.get("deepconf",confidence),.25),"deer_lambda":_risk_threshold(s.get("deer",confidence),errors,delta),"margin_tau":_quantile(s.get("margin",[0.]*n),.25),**calibration_metrics(confidence,correct)}
    margins=s.get("margin",[]);result["auroc_margin_vs_correct"]=_auc(margins,correct) if len(margins)>=n else .5
    result["premature_exit_error_rate"]=sum(errors)/n
    Path(out_path).write_text(json.dumps(result,indent=2)+"\n");return result
