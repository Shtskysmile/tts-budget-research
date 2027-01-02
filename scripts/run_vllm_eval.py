#!/usr/bin/env python3
"""Production vLLM evaluator. vLLM is imported only when a real engine is requested."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from tts_budget.datasets import MATH_COUNTS, _norm_record, assert_zero_overlap, validate_records
from tts_budget.parsing import (answers_equivalent, extract_answer,
                                extract_boxed_continuation, extract_explicit_answer)

DEFAULT_METHODS = "greedy sc8 sc8_rescue esc esc_rescue veri_stop_no_rescue veri_stop"
ARC_TASKS = {"arc_c"}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True)
    p.add_argument("--task", choices=("math500", "gsm8k", "arc_c"), required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--cal_data_path")
    p.add_argument("--calib_json")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS.split())
    p.add_argument("--num_paths", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--chunk_tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=.6)
    p.add_argument("--top_p", type=float, default=.95)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--gpu_mem_util", type=float, default=.88)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delta", type=float, default=.04)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--calibrate_only", action="store_true")
    p.add_argument("--allow_partial_dataset", action="store_true", help="Allow incomplete datasets for tiny tests")
    return p


def load_jsonl(path):
    path = Path(path)
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"expected .jsonl input: {path}")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows


def _load_items(path, task):
    raw = load_jsonl(path)
    items = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row {i + 1} must be an object")
        item = _norm_record(task, row, i)
        # Preserve already-normalized records and choices metadata when present.
        for key in ("problem_id", "problem", "gold_answer", "difficulty_level"):
            if row.get(key) is not None:
                item[key] = row[key]
        items.append(item)
    return validate_records(items)


def prompt_for(item, task, tokenizer):
    if task == "arc_c":
        instruction = "Reason concisely, then put the final option letter (A-E) inside \\boxed{}."
    else:
        instruction = "Reason step by step, then put the final answer inside \\boxed{}."
    content = f"{instruction}\n\n{item['problem']}"
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    return content


def _sampling(params_cls, **kwargs):
    return params_cls(**kwargs) if params_cls else kwargs


def _req_output(req):
    outs = getattr(req, "outputs", None) or []
    if not outs:
        return "", "stop", 0, 0.0
    out = outs[0]
    conf = _confidence(getattr(out, "logprobs", []) or [])
    return str(getattr(out, "text", "") or ""), getattr(out, "finish_reason", "stop") or "stop", len(getattr(out, "token_ids", []) or []), conf


def _generate(llm, prompts, params, params_cls=None):
    requests = llm.generate(prompts, _sampling(params_cls, **params), use_tqdm=False)
    # vLLM stores n samples under one request's outputs; expose a uniform
    # one-sample request shape to the rest of the runner.
    flat = []
    for req in requests:
        outs = getattr(req, "outputs", None) or []
        if len(outs) <= 1:
            flat.append(req)
            continue
        for out in outs:
            flat.append(type("SingleOutputRequest", (), {"outputs": [out]})())
    return flat


def _trace(text, reason, tokens, conf, task, rescued=False, answer=None, depth_eligible=False):
    explicit = extract_explicit_answer(text, task)
    return {"text": text, "finish_reason": reason, "total_tokens": tokens,
            "answer": answer if answer is not None else extract_answer(text, task),
            "explicit_answer": explicit, "conf": conf, "rescued": rescued,
            "depth_eligible": bool(depth_eligible)}


def _rescue(llm, prompts, traces, task, params_cls=None):
    indexes = [i for i, tr in enumerate(traces) if tr["finish_reason"] == "length" or not extract_explicit_answer(tr["text"], task)]
    if not indexes:
        return
    rescue_prompts = []
    for i in indexes:
        text = traces[i]["text"]
        marker = "\n</think>\n" if "<think>" in (prompts[i] + text) and "</think>" not in text else "\n"
        rescue_prompts.append(prompts[i] + text + marker + "Therefore, the final answer is \\boxed{")
    outputs = _generate(llm, rescue_prompts, {"n": 1, "temperature": 0.0, "max_tokens": 32, "stop": ["\n"]}, params_cls)
    for i, req in zip(indexes, outputs):
        text, reason, count, conf = _req_output(req)
        answer = extract_boxed_continuation(text, task)
        traces[i]["total_tokens"] += count
        traces[i]["rescued"] = True
        if answer:
            traces[i]["answer"] = answer
            traces[i]["rescued_answer"] = answer
            traces[i]["rescue_text"] = text
        elif traces[i].get("explicit_answer"):
            traces[i]["rescued_answer"] = traces[i]["explicit_answer"]


def _confidence(logs):
    entropies = []
    for step in logs:
        if isinstance(step, dict):
            lps = [float(getattr(v, "logprob", v.get("logprob", 0) if isinstance(v, dict) else v)) for v in step.values()]
            if lps:
                probs = [math.exp(lp) for lp in lps]
                s = min(1.0, sum(probs))
                p_rem = max(0.0, 1.0 - s)
                h_step = -sum(p * math.log(p) for p in probs if p > 0.0)
                if p_rem > 1e-9:
                    h_step -= p_rem * math.log(max(p_rem / 1000.0, 1e-12))
                entropies.append(h_step)
    if not entropies:
        return 0.0
    mean_h = sum(entropies) / len(entropies)
    return min(1.0, max(0.0, math.exp(-mean_h)))


def _vote(traces, task, weighted=False):
    clusters = []
    for tr in traces:
        ans = _consensus_answer(tr, task)
        if not ans:
            continue
        weight = max(.001, float(tr.get("conf", _confidence(tr.get("logprobs", []))))) if weighted else 1.
        cluster = next((c for c in clusters if answers_equivalent(ans, c["repr"], task)), None)
        if cluster is None:
            cluster = {"repr": ans, "weight": 0.}
            clusters.append(cluster)
        cluster["weight"] += weight
    if not clusters:
        return "", 0.
    ordered = sorted(clusters, key=lambda c: (-c["weight"], c["repr"]))
    total = sum(c["weight"] for c in clusters)
    margin = (ordered[0]["weight"] - (ordered[1]["weight"] if len(ordered) > 1 else 0.)) / max(total, 1e-12)
    return ordered[0]["repr"], margin


def _equiv_nonempty(a, b, task):
    return bool(a and b and answers_equivalent(a, b, task))


def _consensus_answer(trace, task):
    if trace.get("rescued"):
        return trace.get("rescued_answer") or trace.get("explicit_answer", "")
    return trace.get("explicit_answer", "")


def _matched_pool_replay(traces, task):
    sc8_pred, _ = _vote(traces, task)
    deepconf_pred, _ = _vote(traces, task, weighted=True)
    esc_traces = []
    consumed = 0
    rounds = 0
    for start in range(0, len(traces), 2):
        wave = traces[start:start + 2]
        esc_traces.extend(wave)
        consumed += sum(t["total_tokens"] for t in wave)
        rounds += 1
        if len(wave) == 2:
            a, b = (_consensus_answer(t, task) for t in wave)
            if _equiv_nonempty(a, b, task):
                break
    esc_pred, _ = _vote(esc_traces, task)
    return {"sc8": (sc8_pred, sum(t["total_tokens"] for t in traces), 1),
            "deepconf": (deepconf_pred, sum(t["total_tokens"] for t in traces), 1),
            "esc": (esc_pred, consumed, rounds)}


def aggregate_shards(summaries, method):
    rows = [x.get(method, x) for x in summaries if x.get(method, x)]
    n = sum(int(x.get("num_queries", 0)) for x in rows)
    wall = sum(float(x.get("total_wall_sec", 0)) for x in rows)
    raw = {key: sum(int(x.get(key, 0)) for x in rows) for key in ("total_traces", "truncated_traces", "rescued_traces", "correct_count", "total_tokens", "total_rounds", "depth_stopped_count", "width_exited_count")}
    return {"method": method, "num_queries": n,
            "accuracy_pct": sum(float(x.get("accuracy_pct", 0)) * int(x.get("num_queries", 0)) for x in rows) / max(n, 1),
            "avg_tokens": sum(float(x.get("avg_tokens", 0)) * int(x.get("num_queries", 0)) for x in rows) / max(n, 1),
            "avg_rounds": sum(float(x.get("avg_rounds", 0)) * int(x.get("num_queries", 0)) for x in rows) / max(n, 1),
            "max_rounds": max((int(x.get("max_rounds", 0)) for x in rows), default=0),
            **{key: sum(float(x.get(key, 0)) * int(x.get("num_queries", 0)) for x in rows) / max(n, 1)
               for key in ("truncation_rate_pct", "rescue_rate_pct", "depth_stop_rate_pct", "width_exit_rate_pct")},
            "total_wall_sec": wall, "sec_per_query": wall / max(n, 1), "qps": n / wall if wall else 0., **raw,
            "truncation_rate_pct": 100 * raw["truncated_traces"] / max(raw["total_traces"], 1),
            "rescue_rate_pct": 100 * raw["rescued_traces"] / max(raw["total_traces"], 1)}


def _generate_chunked_wave(llm, orig, wave_size, args, task, tokenizer, params_cls, chunked=True, tau_depth=None):
    current = ["" for _ in range(wave_size)]
    totals = [0 for _ in range(wave_size)]
    token_context = None
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            token_context = [list(tokenizer.encode(orig, add_special_tokens=False)) for _ in range(wave_size)]
        except (TypeError, NotImplementedError):
            token_context = None
    confs = [[] for _ in range(wave_size)]
    reasons = ["length" for _ in range(wave_size)]
    first_answer_conf = [None for _ in range(wave_size)]
    first_explicit_answer = ["" for _ in range(wave_size)]
    depth_checked = [False for _ in range(wave_size)]
    depth_eligible = [False for _ in range(wave_size)]
    active = list(range(wave_size))
    depth_stopped = False
    while active:
        prompts = ([{"prompt_token_ids": token_context[i]} for i in active]
                   if token_context is not None else [orig + current[i] for i in active])
        chunk = max(1, min(args.chunk_tokens, min(args.max_new_tokens - totals[i] for i in active))) if chunked else args.max_new_tokens
        reqs = _generate(llm, prompts, {
            "n": 1, "temperature": args.temperature, "top_p": args.top_p,
            "top_k": args.top_k, "max_tokens": chunk,
            "logprobs": 20 if chunked else args.top_k,
        }, params_cls)
        next_active = []
        for idx, req in zip(active, reqs):
            txt, reason, nt, conf = _req_output(req)
            current[idx] += txt
            totals[idx] += nt
            if token_context is not None:
                out0 = (getattr(req, "outputs", None) or [None])[0]
                if out0 is None or not getattr(out0, "token_ids", None):
                    token_context = None
                else:
                    token_context[idx].extend(out0.token_ids)
            reasons[idx] = reason
            confs[idx].append(conf)
            explicit_ans = extract_explicit_answer(current[idx], task)
            confident_answer = False
            if explicit_ans and not depth_checked[idx]:
                depth_checked[idx] = True
                first_answer_conf[idx] = conf
                first_explicit_answer[idx] = explicit_ans
                depth_eligible[idx] = bool(chunked and reason == "length" and totals[idx] < args.max_new_tokens)
                confident_answer = bool(tau_depth is not None and conf >= tau_depth)
            if chunked and reason == "length" and confident_answer and totals[idx] < args.max_new_tokens:
                reason = "depth_stop"
                reasons[idx] = reason
                depth_stopped = True
            if chunked and reason == "length" and not confident_answer and totals[idx] < args.max_new_tokens and nt > 0:
                next_active.append(idx)
        active = next_active
    final_confs = [confs[i][-1] if confs[i] else 0.0 for i in range(wave_size)]
    return current, totals, reasons, final_confs, first_answer_conf, first_explicit_answer, depth_stopped, depth_eligible


def _calibrate(items, test_items, args, llm, tokenizer, params_cls):
    from tts_budget.calibration import _risk_threshold, calibration_metrics
    if args.cal_data_path:
        cal_items = _load_items(args.cal_data_path, args.task)
        if len(cal_items) != 250:
            raise ValueError(f"calibration requires exactly 250 records, got {len(cal_items)}")
        assert_zero_overlap(cal_items, test_items)
        depth_conf, depth_errors = [], []
        width_conf, width_errors = [], []
        width_conf_no_rescue, width_errors_no_rescue = [], []
        prompts = [prompt_for(x, args.task, tokenizer) for x in cal_items]
        rescue = any(m in {"veri_stop", "esc_rescue", "sc8_rescue"} for m in args.methods)
        for item, prompt in zip(cal_items, prompts):
            texts, totals, reasons, final_conf, answer_conf, first_explicit_ans, _, depth_eligible = _generate_chunked_wave(
                llm, prompt, 1, args, args.task, tokenizer, params_cls, chunked=True, tau_depth=None)
            tr0 = _trace(texts[0], reasons[0], totals[0], final_conf[0], args.task, depth_eligible=depth_eligible[0])
            if tr0.get("depth_eligible") and first_explicit_ans[0]:
                d_conf = answer_conf[0]
                d_ans = first_explicit_ans[0]
                d_correct = bool(d_ans and answers_equivalent(d_ans, item["gold_answer"], args.task))
                depth_conf.append(d_conf)
                depth_errors.append(not d_correct)
        min_depth_obs = max(1, min(20, len(cal_items)))
        tau_depth = _risk_threshold(depth_conf, depth_errors, args.delta) if len(depth_conf) >= min_depth_obs else None
        for item, prompt in zip(cal_items, prompts):
            texts, totals, reasons, final_conf, _, _, _, _ = _generate_chunked_wave(
                llm, prompt, 2, args, args.task, tokenizer, params_cls, chunked=True, tau_depth=tau_depth)
            traces = [_trace(texts[i], reasons[i], totals[i], final_conf[i], args.task) for i in range(2)]
            pred_nr, margin_nr = _vote(traces, args.task, weighted=True)
            width_conf_no_rescue.append(margin_nr)
            width_errors_no_rescue.append(not bool(pred_nr and answers_equivalent(pred_nr, item["gold_answer"], args.task)))
            if rescue:
                _rescue(llm, [prompt] * len(traces), traces, args.task, params_cls)
            pred, margin = _vote(traces, args.task, weighted=True)
            width_conf.append(margin)
            width_errors.append(not bool(pred and answers_equivalent(pred, item["gold_answer"], args.task)))
        tau_width = _risk_threshold(width_conf, width_errors, args.delta)
        tau_width_no_rescue = _risk_threshold(width_conf_no_rescue, width_errors_no_rescue, args.delta)
        correct = [not x for x in depth_errors]
        cal_metrics = calibration_metrics(depth_conf, correct)
        calib = {
            "tau_depth": tau_depth, "tau_width": tau_width, "tau_width_no_rescue": tau_width_no_rescue,
            "delta": args.delta, "n_cal": len(cal_items), "sha256_overlap_count": 0,
            "max_new_tokens": args.max_new_tokens, "chunk_tokens": args.chunk_tokens,
            **cal_metrics, "ece": cal_metrics.get("ece"),
            "auroc_conf_vs_correct": cal_metrics.get("auroc_conf_vs_correct"),
        }
        if args.calib_json:
            Path(args.calib_json).parent.mkdir(parents=True, exist_ok=True)
            target=Path(args.calib_json); target.parent.mkdir(parents=True, exist_ok=True)
            fd,tmp=tempfile.mkstemp(prefix=target.name+".",suffix=".tmp",dir=target.parent)
            try:
                with os.fdopen(fd,"w",encoding="utf-8") as f:
                    f.write(json.dumps({**calib,"model_path":args.model_path},indent=2)+"\n")
                os.replace(tmp,target)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        return calib
    if args.calib_json:
        path=Path(args.calib_json)
        if not path.exists(): raise FileNotFoundError(path)
        data=json.loads(path.read_text())
        if data.get("sha256_overlap_count")!=0: raise ValueError("calibration cache has invalid overlap metadata")
        if not args.allow_partial_dataset and int(data.get("n_cal",0))<200: raise ValueError("calibration cache has fewer than 200 records")
        cached=data.get("model_path")
        if not cached or cached not in {args.model_path,Path(args.model_path).name}: raise ValueError("calibration model_path missing or mismatched")
        if data.get("max_new_tokens") is not None and int(data["max_new_tokens"])!=args.max_new_tokens: raise ValueError("calibration max_new_tokens mismatch")
        return data
    return {"tau_depth": .85, "tau_width": .5, "delta": args.delta, "defaulted": True}


def run(args, llm=None, tokenizer=None, params_cls=None):
    args.methods = [part for value in args.methods for part in str(value).replace(",", " ").split()]
    all_items = _load_items(args.data_path, args.task)
    if not args.allow_partial_dataset:
        expected = {"math500": 500, "gsm8k": 1319, "arc_c": 1172}[args.task]
        if len(all_items) != expected:
            raise ValueError(f"{args.task} requires exactly {expected} records, got {len(all_items)}")
    if args.task == "math500" and not args.allow_partial_dataset:
        levels = {level: sum(x.get("difficulty_level") == level for x in all_items) for level in MATH_COUNTS}
        if levels != MATH_COUNTS:
            raise ValueError(f"MATH-500 level counts mismatch: {levels}")
    if args.num_shards < 1 or not 0 <= args.shard_idx < args.num_shards:
        raise ValueError("invalid shard_idx/num_shards")
    items = [x for i, x in enumerate(all_items) if i % args.num_shards == args.shard_idx]
    if llm is None:
        from vllm import LLM, SamplingParams
        params_cls = SamplingParams
        llm = LLM(model=args.model_path, dtype=args.dtype, tensor_parallel_size=args.tp_size,
                  gpu_memory_utilization=args.gpu_mem_util, enable_prefix_caching=True, seed=args.seed)
        tokenizer = llm.get_tokenizer()
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f"_shard{args.shard_idx}of{args.num_shards}"
    calib = None
    if args.cal_data_path or args.calib_json or any(m.startswith("veri_stop") for m in args.methods):
        calib = _calibrate(all_items, all_items, args, llm, tokenizer, params_cls)
    if args.calibrate_only:
        return {"calibrated": True, "calibration": calib}
    results = {}
    for method in args.methods:
        if method not in {"greedy", "sc8", "sc8_rescue", "esc", "esc_rescue", "veri_stop_no_rescue", "veri_stop"}:
            raise ValueError(f"unsupported method: {method}")
        started = time.time(); rows = []
        if method == "sc8":
            # The pool is generated once and replayed verbatim by all pool policies.
            all_traces = []
            prompts = [prompt_for(item, args.task, tokenizer) for item in items]
            trace_path=outdir / f"sc8_traces{suffix}.jsonl"
            with trace_path.open("w",encoding="utf-8") as trace_file:
                for start in range(0,len(items),64):
                    batch_items=items[start:start+64]; batch_prompts=prompts[start:start+64]
                    reqs=_generate(llm,batch_prompts,{"n":args.num_paths,"temperature":args.temperature,"top_p":args.top_p,"top_k":args.top_k,"max_tokens":args.max_new_tokens,"logprobs":20},params_cls)
                    stride=args.num_paths if len(reqs)==len(batch_items)*args.num_paths else max(1,len(reqs)//max(len(batch_items),1))
                    for offset,item in enumerate(batch_items):
                        traces=[]
                        for req in reqs[offset*stride:(offset+1)*stride]:
                            text,reason,nt,conf=_req_output(req); traces.append(_trace(text,reason,nt,conf,args.task))
                        all_traces.append((item,batch_prompts[offset],traces)); rows.append(_metric(item,traces,args.task,1,False,False))
                        trace_file.write(json.dumps({"problem_id":item["problem_id"],"traces":traces},ensure_ascii=False)+"\n")
                    del reqs
            ended = time.time()
            sc8_elapsed = ended - started
            results[method] = _summary(rows, sc8_elapsed, start_ts=started, end_ts=ended)
            replay_rows = {name: [] for name in ("sc8", "esc", "deepconf")}
            for it, _, tr in all_traces:
                replay = _matched_pool_replay(tr, args.task)
                for name, (pred, tokens, rounds) in replay.items():
                    used = tr if name != "esc" else tr[:rounds * 2]
                    replay_rows[name].append(_metric(it, used, args.task, rounds, False, name == "esc" and rounds * 2 < len(tr), pred_override=pred, tokens_override=tokens))
            results["matched_pool_replay"] = {
                "shared_pool_wall_sec": sc8_elapsed,
                **{name: {**_summary(pool_rows, 0.0), "total_wall_sec": None, "sec_per_query": None, "qps": None}
                   for name, pool_rows in replay_rows.items()},
            }
            _save_metrics(outdir, method, suffix, rows); continue
        for item in items:
            orig = prompt_for(item, args.task, tokenizer)
            traces=[]; num_rounds=0; depth_stopped=False; width_exited=False
            if method == "greedy":
                reqs = _generate(llm, [orig], {"n": 1, "temperature": 0., "max_tokens": args.max_new_tokens}, params_cls)
                traces = [_trace(*_req_output(req), args.task) for req in reqs]; num_rounds=1
            elif method in {"sc8_rescue"}:
                reqs = _generate(llm, [orig], {"n": args.num_paths, "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "max_tokens": args.max_new_tokens}, params_cls)
                traces = [_trace(*_req_output(req), args.task) for req in reqs]; num_rounds=1
                _rescue(llm, [orig] * len(traces), traces, args.task, params_cls)
            else:
                wave_width = 2
                tau_depth = (calib or {}).get("tau_depth")
                tau_width = None
                if calib:
                    if method == "veri_stop_no_rescue":
                        tau_width = calib.get("tau_width_no_rescue") if "tau_width_no_rescue" in calib else calib.get("tau_width")
                    else:
                        tau_width = calib.get("tau_width")
                chunked = method.startswith("veri_stop")
                if method.startswith("veri_stop"):
                    wave_sizes = [min(wave_width, args.num_paths)]
                    if args.num_paths > wave_sizes[0]:
                        wave_sizes.append(args.num_paths - wave_sizes[0])
                    for wave_idx, wave_size in enumerate(wave_sizes):
                        current, totals, reasons, final_confs, _, _, wave_depth_stopped, _ = _generate_chunked_wave(
                            llm, orig, wave_size, args, args.task, tokenizer, params_cls, chunked=chunked, tau_depth=tau_depth)
                        if wave_depth_stopped:
                            depth_stopped = True
                        wave = [_trace(current[i], reasons[i], totals[i], final_confs[i], args.task) for i in range(wave_size)]
                        traces.extend(wave); num_rounds += 1
                        if method == "veri_stop":
                            _rescue(llm, [orig]*len(wave), wave, args.task, params_cls)
                        if wave_idx == 0:
                            ans, margin = _vote(traces, args.task, weighted=True)
                            if tau_width is not None and margin >= tau_width and ans and any(_equiv_nonempty(_consensus_answer(t,args.task),ans,args.task) for t in traces):
                                width_exited = bool(len(traces) < args.num_paths); break
                else:
                    for start in range(0, args.num_paths, wave_width):
                        wave_size = min(wave_width, args.num_paths - start)
                        current, totals, reasons, final_confs, _, _, wave_depth_stopped, _ = _generate_chunked_wave(
                            llm, orig, wave_size, args, args.task, tokenizer, params_cls, chunked=False, tau_depth=tau_depth)
                        if wave_depth_stopped:
                            depth_stopped = True
                        wave = [_trace(current[i], reasons[i], totals[i], final_confs[i], args.task) for i in range(wave_size)]
                        traces.extend(wave); num_rounds += 1
                        if method == "esc_rescue":
                            _rescue(llm, [orig]*len(wave), wave, args.task, params_cls)
                        valid_wave = [_consensus_answer(t,args.task) for t in wave]
                        same = len(wave) >= 2 and _equiv_nonempty(valid_wave[0], valid_wave[1], args.task)
                        if same:
                            width_exited = bool(len(traces) < args.num_paths); break
                width_exited = bool(width_exited and len(traces) < args.num_paths)
            if method == "veri_stop" and not traces:
                _rescue(llm,[orig]*len(traces),traces,args.task,params_cls)
            rows.append(_metric(item,traces,args.task,num_rounds,depth_stopped,width_exited,
                                vote_mode="veri_stop" if method.startswith("veri_stop") else None))
        ended=time.time(); elapsed=ended-started
        results[method]=_summary(rows,elapsed,start_ts=started,end_ts=ended); _save_metrics(outdir,method,suffix,rows)
    summary={"task":args.task,"model_path":args.model_path,"max_new_tokens":args.max_new_tokens,"shard_idx":args.shard_idx,"num_shards":args.num_shards,"num_queries":len(items),"calibration":calib,"methods":results}
    (outdir/f"vllm_summary{suffix}.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def _metric(item,traces,task,rounds,depth,width,vote_mode=None,pred_override=None,tokens_override=None):
    pred = pred_override if pred_override is not None else _vote(traces,task,weighted=vote_mode=="deepconf" or vote_mode=="veri_stop")[0]
    correct=bool(pred and answers_equivalent(pred,item["gold_answer"],task))
    return {"problem_id":item["problem_id"],"difficulty_level":item.get("difficulty_level"),"gold_answer":item["gold_answer"],"pred_answer":pred,"correct":correct,"total_tokens":sum(t["total_tokens"] for t in traces) if tokens_override is None else tokens_override,"num_rounds":rounds,"depth_stopped":bool(depth),"width_exited":bool(width),"rescued_count":sum(bool(t.get("rescued")) for t in traces),"truncated_count":sum(t["finish_reason"]=="length" for t in traces),"_trace_count":len(traces)}


def _summary(rows, elapsed, start_ts=None, end_ts=None):
    n=len(rows); tokens=sum(x["total_tokens"] for x in rows); rounds=[x["num_rounds"] for x in rows]
    trunc=sum(x["truncated_count"] for x in rows); rescued=sum(x["rescued_count"] for x in rows); traces=max(1,sum(x.get("_trace_count",1) for x in rows))
    depth=sum(x["depth_stopped"] for x in rows); width=sum(x["width_exited"] for x in rows)
    out={"num_queries":n,"accuracy_pct":100*sum(x["correct"] for x in rows)/max(n,1),"avg_tokens":tokens/max(n,1),"avg_rounds":sum(rounds)/max(n,1),"max_rounds":max(rounds,default=0),"total_wall_sec":elapsed,"sec_per_query":elapsed/max(n,1),"qps":n/elapsed if elapsed else 0.,"truncation_rate_pct":100*trunc/traces,"rescue_rate_pct":100*rescued/traces,"depth_stop_rate_pct":100*depth/max(n,1),"width_exit_rate_pct":100*width/max(n,1),"total_traces":sum(x.get("_trace_count",1) for x in rows),"truncated_traces":trunc,"rescued_traces":rescued,"correct_count":sum(x["correct"] for x in rows),"total_tokens":tokens,"total_rounds":sum(rounds),"depth_stopped_count":depth,"width_exited_count":width}
    if start_ts is not None: out["start_ts"]=start_ts
    if end_ts is not None: out["end_ts"]=end_ts
    return out


def _write_jsonl(path,rows):
    with path.open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")


def _save_metrics(outdir,method,suffix,rows):
    with (outdir/f"metrics_{method}{suffix}.jsonl").open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps({k:v for k,v in row.items() if not k.startswith("_")},ensure_ascii=False)+"\n")


def main(argv=None):
    args=build_parser().parse_args(argv)
    run(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
