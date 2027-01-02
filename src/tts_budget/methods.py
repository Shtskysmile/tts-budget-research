"""Budget allocation policies operating on exact TraceRecord objects."""
from __future__ import annotations
import hashlib
import math
import re

from .engine import (ProblemResult, TraceRecord, batched_decode_with_compaction,
                    kv_select, kv_slice, prefill_prefix_tokens, prefill_shared_prefix,
                    run_kv_shared_probe)
from .parsing import extract_answer, extract_boxed_continuation, extract_explicit_answer, answers_equivalent

METHODS = {"greedy", "sc8", "agree_only", "esc", "cisc", "deepconf", "deer", "dynasor", "tale_ep", "veri_stop", "entropy_fork", "spec_compress"}
DEER_SUFFIX = "\n**Final Answer**\n\nThe final answer is \\boxed{"
DYNASOR_SUFFIX = "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"
VERI_SUFFIX = "\nTherefore, the final answer is \\boxed{"
UNCERTAIN_WORDS = ("wait", "hold", "but", "okay", "no", "hmm")


def _canonical(t, kind):
    return extract_answer(t.text if isinstance(t, TraceRecord) else str(t), kind)


def _vote(answers, weights=None):
    scores = {}
    for i, answer in enumerate(answers):
        if answer:
            scores[answer] = scores.get(answer, 0.0) + (weights[i] if weights else 1.0)
    return max(scores, key=scores.get) if scores else ""


def _trace(engine, prompt, k, budget, temp, seed, compact=True, dataset=None):
    if hasattr(engine, "generate_records"):
        try:
            return engine.generate_records(prompt, max_new_tokens=budget, temperature=temp,
                num_return_sequences=k, seed=seed, enable_slot_compaction=compact, dataset=dataset)
        except TypeError:
            try:
                return engine.generate_records(prompt, max_new_tokens=budget, temperature=temp,
                    num_return_sequences=k, seed=seed, enable_slot_compaction=compact)
            except TypeError:
                return engine.generate_records(prompt, max_new_tokens=budget, temperature=temp, num_return_sequences=k, seed=seed)
    try:
        texts = engine.generate(prompt, max_new_tokens=budget, temperature=temp, num_return_sequences=k, dataset=dataset)
    except TypeError:
        texts = engine.generate(prompt, max_new_tokens=budget, temperature=temp, num_return_sequences=k)
    out = []
    for text in texts:
        ids = engine.tokenizer.encode(text, add_special_tokens=False) if hasattr(engine, "tokenizer") else list(range(len(text.split())))
        out.append(TraceRecord(ids, text, len(ids)))
    return out


def _confidence(trace):
    values = trace.per_token_top1_prob
    return math.exp(sum(math.log(max(1e-12, p)) for p in values) / len(values)) if values else 0.0


def _bottom_window_confidence(trace, window=64):
    values = trace.per_token_conf
    if not values:
        return 0.0
    means = [sum(values[i:i + window]) / len(values[i:i + window]) for i in range(max(1, len(values) - window + 1))]
    means.sort(); count = max(1, int(len(means) * .1))
    return sum(means[:count]) / count


def _lowest_group_confidence(trace, window=64):
    values = trace.per_token_conf
    if not values:return 0.0
    means = [sum(values[i:i + window]) / len(values[i:i + window]) for i in range(max(1, len(values) - window + 1))]
    return min(means)


def _percentile(values, fraction):
    if not values:return 0.0
    ordered = sorted(values); position = min(1.0, max(0.0, fraction)) * (len(ordered) - 1)
    low = int(position); high = min(len(ordered) - 1, low + 1); mix = position - low
    return ordered[low] * (1.0 - mix) + ordered[high] * mix


def _decode_text(engine, token_ids):
    tok = getattr(engine, "tokenizer", None)
    return tok.decode(token_ids, skip_special_tokens=True) if tok and hasattr(tok, "decode") else ""


def _encode(engine, text):
    tok = getattr(engine, "tokenizer", None)
    if tok is None:
        return None
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
    return ids.to(getattr(engine, "device", ids.device))


def _can_online(engine):
    return hasattr(engine, "model") and hasattr(engine, "prefill_shared_prefix") and hasattr(engine, "tokenizer")


def _shared_decode(engine, prompt_ids, n, budget, temp, seed, compact, online_stop_fn=None, chunk_size=16,
                   prefix=None, prefix_indices=None, count_prefill=True, online_stop_reason="online_prune"):
    """Decode from one prefilling pass, sharing the immutable prompt KV prefix."""
    import torch
    prompt_ids = prompt_ids if prompt_ids.ndim == 2 else prompt_ids.unsqueeze(0)
    mask = torch.ones_like(prompt_ids)
    if prefix is None:
        prefix = prefill_shared_prefix(engine.model, prompt_ids, n, mask)
    elif prefix_indices is not None:
        prefix = {**prefix,
            "past_key_values": kv_select(prefix["past_key_values"], prefix_indices),
            "logits": prefix["logits"].index_select(0, torch.tensor(list(prefix_indices),device=prefix["logits"].device)),
            "attention_mask": prefix["attention_mask"].index_select(0, torch.tensor(list(prefix_indices),device=prefix["attention_mask"].device)),
            "position_ids": prefix["position_ids"].index_select(0, torch.tensor(list(prefix_indices),device=prefix["position_ids"].device))}
    ids = prompt_ids.repeat_interleave(n, 0)
    amask = mask.repeat_interleave(n, 0)
    result = batched_decode_with_compaction(engine.model, ids, amask, max_new_tokens=budget,
        enable_slot_compaction=compact, temperature=temp, chunk_size=chunk_size,
        tokenizer=engine.tokenizer, past_key_values=prefix["past_key_values"],
        position_ids=prefix["position_ids"], initial_logits=prefix["logits"], seed=seed,
        online_stop_fn=online_stop_fn, online_stop_reason=online_stop_reason)
    for idx, trace in enumerate(result["traces"]):
        trace.prefill_tokens = int(prefix["prefill_tokens"]) if (count_prefill and idx == 0) else 0
        trace.shared_prefix_kv_hit_rate = prefix["shared_prefix_kv_hit_rate"]
    return result


def _prompt_ids(engine, prompt, dataset=None):
    try:
        return engine.encode(prompt, dataset=dataset)
    except TypeError:
        return engine.encode(prompt)


def _probe(engine, cache, mask, pos, batch_row, suffix, max_tokens):
    ids = _encode(engine, suffix)
    if ids is None or cache is None:
        return TraceRecord(text="", geom_prob=0.0)
    return run_kv_shared_probe(engine.model, kv_slice(cache, batch_row), mask[batch_row:batch_row + 1],
        pos[batch_row:batch_row + 1], ids, max_new_tokens=max_tokens, tokenizer=engine.tokenizer)


def _probe_answer(record, kind):
    return extract_boxed_continuation(record.text if isinstance(record, TraceRecord) else str(record), kind)


def _dynasor_answer(text, kind):
    return extract_boxed_continuation(text, kind)


def _mean_max_prob(record):
    values = record.per_token_top1_prob
    return sum(values) / max(1, len(values))


def _guard_passes(score, conf, key, default, *, calibrated=False):
    if key not in conf:
        return False if calibrated else score >= default
    threshold = conf[key]
    if threshold is None:
        return False
    return score >= threshold


def _weighted_mean(values):
    return sum(values) / len(values) if values else 0.0


def _official_deepconf_vote(traces, kind, window=64, accepted_answers=None):
    aa = accepted_answers or {}
    valid = [(trace, aa.get(i) or _canonical(trace, kind)) for i, trace in enumerate(traces) if trace.stop_reason != "gconf_threshold"]
    valid = [(trace, answer) for trace, answer in valid if answer]
    if not valid:
        return ""
    return _vote([answer for _, answer in valid], [_bottom_window_confidence(trace, window) for trace, _ in valid])


def _apply_truncation_rescue(engine, prompt_ids_shared, traces, accepted_answers, aux_records, kind,
                             rescued_indices=None, indices=None):
    if prompt_ids_shared is None or not _can_online(engine):
        return
    target_idxs = range(len(traces)) if indices is None else indices
    rescue_idxs = [
        i for i in target_idxs
        if ((rescued_indices is None or i not in rescued_indices)
            and traces[i].stop_reason == "max_tokens" and not accepted_answers.get(i)
            and extract_explicit_answer(traces[i].text, kind) == "" and traces[i].token_ids)
    ]
    if not rescue_idxs:
        return
    import torch
    suffix_ids = _encode(engine, VERI_SUFFIX)
    p_ids = prompt_ids_shared if prompt_ids_shared.ndim == 2 else prompt_ids_shared.unsqueeze(0)
    for i in rescue_idxs:
        if rescued_indices is not None:
            rescued_indices.add(i)
        tr = traces[i]
        tr_tensor = torch.tensor(tr.token_ids, device=p_ids.device, dtype=p_ids.dtype).reshape(1, -1)
        exact = torch.cat((p_ids, tr_tensor), dim=1)
        rprefix = prefill_prefix_tokens(engine.model, exact, 1)
        rp = run_kv_shared_probe(engine.model, rprefix["past_key_values"], rprefix["attention_mask"],
                                 rprefix["position_ids"], suffix_ids, 16, tokenizer=engine.tokenizer)
        rp.prefill_tokens = int(rprefix.get("prefill_tokens", 0)) + (int(suffix_ids.shape[1]) if suffix_ids is not None else 0)
        aux_records.append(rp)
        rescued = _probe_answer(rp, kind)
        if rescued:
            rp.answer = rescued
            accepted_answers[i] = rescued


def _run_online(engine, prompt, n, budget, temp, seed, compact, callback, chunk_size=16, online_stop_reason="online_prune", dataset=None):
    if not _can_online(engine):
        return None
    return _shared_decode(engine, _prompt_ids(engine, prompt, dataset=dataset), n, budget, temp, seed, compact, callback, chunk_size, online_stop_reason=online_stop_reason)


def _call_online(engine, prompt, n, budget, temp, seed, compact, callback, chunk_size=16, online_stop_reason="online_prune", dataset=None):
    try:
        return _run_online(engine, prompt, n, budget, temp, seed, compact, callback, chunk_size, online_stop_reason=online_stop_reason, dataset=dataset)
    except TypeError:
        try:
            return _run_online(engine, prompt, n, budget, temp, seed, compact, callback, chunk_size, online_stop_reason=online_stop_reason)
        except TypeError:
            return _run_online(engine, prompt, n, budget, temp, seed, compact, callback, chunk_size)


def run_method(problem, engine, method="greedy", *, dataset="math500", seed=0, calibration=None,
               ablate_no_depth_stop=False, ablate_no_width_realloc=False,
               ablate_no_contrastive_verify=False, ablate_no_slot_compaction=False,
               ablate_no_truncation_rescue=False, enable_truncation_rescue=False,
               max_tokens=1024, **kwargs):
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    sid = int(hashlib.sha256(f"{seed}:{problem.get('problem_id', '')}".encode()).hexdigest()[:8], 16)
    prompt = str(problem.get("problem", "")); kind = "arc_c" if dataset == "arc_c" else "math"
    conf = calibration or {}; calibrated = calibration is not None; traces = []; depth = width = verify = flipped = False
    budget = max_tokens; aux_records = []; accepted_answers = {}; rescued_indices = set(); early_exit_answer = ""
    if method == "tale_ep":
        est_prompt = (
            "Estimate the minimum number of tokens needed to solve this problem accurately. "
            "Output ONLY a single integer.\n\nProblem:\n" + prompt
        )
        est_rec = _trace(engine, est_prompt, 1, min(16, max_tokens), 0.0, sid + 999, not ablate_no_slot_compaction, dataset=dataset)[0]
        aux_records.append(est_rec)
        nums = re.findall(r"\d+", est_rec.text)
        lo_cap = min(128, max_tokens)
        est_budget = int(nums[0]) if nums else (max_tokens // 2)
        budget = max(lo_cap, min(max_tokens, est_budget))
        prompt += f"\nSolve concisely within approximately {budget} tokens."

    def add(k, b=budget, t=.7, p=prompt, offset=0):
        traces.extend(_trace(engine, p, k, b, t, sid + offset, not ablate_no_slot_compaction, dataset=dataset))

    if method in {"greedy", "tale_ep"}:
        add(1, budget, 0.0)
    elif method == "sc8":
        add(8, budget, .7)
    elif method == "agree_only":
        add(2, budget, .7); answers = [_canonical(x, kind) for x in traces]
        if not (answers[0] and answers[0] == answers[1]): add(6, budget, .7, offset=2)
    elif method == "esc":
        esc_prompt_ids = _prompt_ids(engine, prompt, dataset=dataset) if (enable_truncation_rescue and _can_online(engine)) else None
        for rnd in range(4):
            add(2, budget, .7, offset=rnd * 2)
            wave_idxs = [len(traces) - 2, len(traces) - 1]
            if enable_truncation_rescue and _can_online(engine):
                _apply_truncation_rescue(engine, esc_prompt_ids, traces, accepted_answers, aux_records, kind,
                                         indices=wave_idxs, rescued_indices=rescued_indices)
            answers = [accepted_answers.get(len(traces) - 2 + j) or _canonical(traces[len(traces) - 2 + j], kind) for j in range(2)]
            if answers[0] and answers[0] == answers[1]:
                early_exit_answer = answers[0]
                width = (rnd < 3)
                break
    elif method == "cisc":
        add(8, budget, .7)
    elif method == "deepconf":
        # Meta's k_init warmup, then thresholded online decoding of K_max-k_init traces.
        shared = prefill_shared_prefix(engine.model, _prompt_ids(engine, prompt, dataset=dataset), 8) if _can_online(engine) else None
        warm = (_shared_decode(engine, _prompt_ids(engine, prompt, dataset=dataset), 2, budget, .7, sid,
                    not ablate_no_slot_compaction, prefix=shared, prefix_indices=[0, 1]) if shared
                else _call_online(engine, prompt, 2, budget, .7, sid, not ablate_no_slot_compaction, None, dataset=dataset))
        if warm is None: add(2, budget, .7)
        else: traces.extend(warm["traces"])
        lgcs = [_lowest_group_confidence(trace, 64) for trace in traces]
        threshold = conf.get("deepconf_s", _percentile(lgcs, .25))
        def deep_stop(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
            stop = [idx for idx, values in zip(active, conf_hist) if len(values) >= 64 and sum(values[-64:]) / 64 < threshold]
            return stop, 0
        result = (_shared_decode(engine, _prompt_ids(engine, prompt, dataset=dataset), 6, budget, .7, sid + 2,
                    not ablate_no_slot_compaction, deep_stop, prefix=shared, prefix_indices=list(range(2, 8)),
                    count_prefill=False, online_stop_reason="gconf_threshold") if shared else _call_online(engine, prompt, 6, budget, .7, sid + 2,
                    not ablate_no_slot_compaction, deep_stop, online_stop_reason="gconf_threshold", dataset=dataset))
        if result is None: add(6, budget, .7, offset=2)
        else: traces.extend(result["traces"])
    elif method == "deer":
        cue_seen = {}
        def deer_stop(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
            nonlocal early_exit_answer, depth
            stop = []; spent = 0
            for row, toks in zip(active, emitted):
                text = _decode_text(engine, toks)
                previous_text = cue_seen.get(row, "")
                delta = text[len(previous_text):] if text.startswith(previous_text) else text
                cue = any(c in delta for c in ("Wait", "Alternatively", "**Final Answer**")) or ("\n\n" in delta and len(toks) >= 96)
                if cue:
                    cue_seen[row] = text
                    probe = _probe(engine, cache, mask, pos, active.index(row), DEER_SUFFIX, 16)
                    aux_records.append(probe)
                    spent += probe.num_generated_tokens
                    if _guard_passes(_mean_max_prob(probe), conf, "deer_lambda", .95, calibrated=calibrated):
                        ans = _probe_answer(probe, kind)
                        probe.answer = ans
                        early_exit_answer = ans
                        depth = True
                        stop.append(row)
            return stop, spent
        online = _call_online(engine, prompt, 1, budget, 0.0, sid, not ablate_no_slot_compaction, deer_stop, dataset=dataset)
        if online is None:
            add(1, budget, 0.0)
            base = traces[0]
            if any(cue in base.text for cue in ("Wait", "Alternatively", "**Final Answer**")) and hasattr(engine, "probe"):
                probe = engine.probe(base, DEER_SUFFIX, max_new_tokens=16); aux_records.append(probe)
                if _guard_passes(_mean_max_prob(probe), conf, "deer_lambda", .95, calibrated=calibrated):
                    early_exit_answer = _probe_answer(probe, kind)
                    depth = True
        else: traces.extend(online["traces"])
    elif method == "dynasor":
        probe_answers = []
        def dyn_stop(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
            nonlocal early_exit_answer, depth
            if step % 64: return [], 0
            spent = 0
            for j, row in enumerate(active):
                probe = _probe(engine, cache, mask, pos, j, DYNASOR_SUFFIX, 20)
                spent += probe.num_generated_tokens
                aux_records.append(probe)
                answer = _dynasor_answer(probe.text, kind)
                clean = not any(word in probe.text.lower() for word in UNCERTAIN_WORDS)
                probe_answers.append((row, answer, clean))
            recent = probe_answers[-2:]
            if len(recent) == 2 and recent[0][0] == recent[1][0] and all(x[1] and x[2] for x in recent) and recent[0][1] == recent[1][1]:
                early_exit_answer = recent[-1][1]
                depth = True
                return [recent[-1][0]], spent
            return [], spent
        online = _call_online(engine, prompt, 1, budget, 0.0, sid, not ablate_no_slot_compaction, dyn_stop, 64, dataset=dataset)
        if online is None: add(1, budget, 0.0)
        else: traces.extend(online["traces"])
    elif method == "veri_stop":
        width_k = 8 if ablate_no_width_realloc else 2
        probe_counts = {}; depth_stop_rows = set(); prefix_entropy = [None]; wave_offset = [0]
        def depth_callback(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
            if ablate_no_depth_stop or step >= budget: return [], 0
            stopped = []; spent = 0
            for j, row in enumerate(active):
                if len(emitted[j]) < 64: continue
                gslot = wave_offset[0] + int(row)
                if probe_counts.get(gslot, 0) >= 1: continue
                text = _decode_text(engine, emitted[j])
                has_explicit = bool(extract_explicit_answer(text, kind))
                if not (has_explicit or (len(emitted[j]) >= 192 and "\n\n" in text)):
                    continue
                hist = ent_hist[j] if ent_hist and j < len(ent_hist) else []
                prefix_h = prefix_entropy[0] if prefix_entropy[0] is not None else _weighted_mean(hist[:min(32, len(hist))])
                recent_h = _weighted_mean(hist[-16:])
                if not hist or recent_h >= prefix_h: continue
                probe_counts[gslot] = probe_counts.get(gslot, 0) + 1
                probe = _probe(engine, cache, mask, pos, j, VERI_SUFFIX, 16)
                spent += probe.num_generated_tokens
                aux_records.append(probe); answer = _probe_answer(probe, kind)
                if answer and _guard_passes(probe.geom_prob, conf, "tau_depth", .5, calibrated=calibrated):
                    probe.answer = answer; stopped.append(row)
                    depth_stop_rows.add(gslot)
                    accepted_answers[gslot] = answer
            return stopped, spent
        prompt_ids_shared = _prompt_ids(engine, prompt, dataset=dataset) if _can_online(engine) else None
        shared = prefill_shared_prefix(engine.model, prompt_ids_shared, 8) if _can_online(engine) else None
        if shared is not None:
            logits = shared["logits"][0].float(); probs = logits.softmax(-1)
            prefix_entropy[0] = float((-(probs * probs.clamp_min(1e-12).log()).sum()).detach().cpu())
        wave_offset[0] = 0
        first = (_shared_decode(engine, prompt_ids_shared, width_k, budget, .7, sid,
                    not ablate_no_slot_compaction, depth_callback, chunk_size=64, prefix=shared,
                    prefix_indices=list(range(width_k))) if shared else None)
        if first is None: add(width_k, budget, .7)
        else: traces.extend(first["traces"])
        first_traces = list(traces[:width_k]); first_answers = [accepted_answers.get(i) or _canonical(x, kind) for i, x in enumerate(first_traces)]
        lgcs = [_lowest_group_confidence(x, 64) for x in first_traces]
        if not ablate_no_width_realloc and len(first_answers) == 2 and first_answers[0] and first_answers[0] == first_answers[1] and _guard_passes(min(lgcs), conf, "tau_width", .5, calibrated=calibrated):
            width = True
        elif not ablate_no_width_realloc:
            # Wave 2: expand by +2 (total = 4) from the same shared prompt KV.
            wave_offset[0] = 2
            second = (_shared_decode(engine, prompt_ids_shared, 2, budget, .7, sid + 2,
                        not ablate_no_slot_compaction, depth_callback, chunk_size=64, prefix=shared,
                        prefix_indices=[2, 3], count_prefill=False) if shared else None)
            if second is None: add(2, budget, .7, offset=2)
            else: traces.extend(second["traces"])
            w2_answers = [accepted_answers.get(i) or _canonical(x, kind) for i, x in enumerate(traces[:4])]
            w2_lgcs = [_lowest_group_confidence(x, 64) for x in traces[:4]]
            counts = {}
            for a in w2_answers:
                if a: counts[a] = counts.get(a, 0) + 1
            best_w2_ans = max(counts, key=counts.get) if counts else ""
            best_w2_count = counts.get(best_w2_ans, 0)
            sup_lgcs = [w2_lgcs[i] for i, a in enumerate(w2_answers) if a == best_w2_ans]
            if best_w2_ans and best_w2_count >= 3 and _guard_passes(_weighted_mean(sup_lgcs), conf, "tau_width", .5, calibrated=calibrated):
                width = True
            else:
                # Wave 3: expand by +4 (total = 8) on genuinely ambiguous/hard problems.
                wave_offset[0] = 4
                third = (_shared_decode(engine, prompt_ids_shared, 4, budget, .7, sid + 4,
                            not ablate_no_slot_compaction, depth_callback, chunk_size=64, prefix=shared,
                            prefix_indices=[4, 5, 6, 7], count_prefill=False) if shared else None)
                if third is None: add(4, budget, .7, offset=4)
                else: traces.extend(third["traces"])
        depth = bool(depth_stop_rows)
        # Truncation Rescue: extract answers from traces that hit max_tokens without an explicit answer.
        if (not ablate_no_truncation_rescue) and _can_online(engine) and len(traces) <= 8:
            _apply_truncation_rescue(engine, prompt_ids_shared, traces, accepted_answers, aux_records, kind)
        answers = [accepted_answers.get(i) or _canonical(x, kind) for i, x in enumerate(traces)]
        pool = list(dict.fromkeys(a for a in answers if a))
        score = {}
        if pool:
            for answer, weight in zip(answers, [_confidence(x) for x in traces]):
                if answer: score[answer] = score.get(answer, 0.0) + weight
            pool.sort(key=lambda answer: score.get(answer, 0.0), reverse=True)
        pred_choice = None
        if (len(pool) >= 2 and kwargs.get("enable_contrastive_verify", False)
                and not ablate_no_contrastive_verify and _can_online(engine)):
            a1, a2 = pool[0], pool[1]
            top_weight = score.get(a1, 0.0)
            second_weight = score.get(a2, 0.0)
            if top_weight > 0.0 and second_weight >= 0.45 * top_weight:
                trace_confs = [_confidence(x) for x in traces]
                cands_a = [(trace_confs[i], traces[i]) for i, a in enumerate(answers) if a == a1]
                cands_b = [(trace_confs[i], traces[i]) for i, a in enumerate(answers) if a == a2]
                tail_a = max(cands_a, key=lambda pair: pair[0])[1].text[-400:] if cands_a else ""
                tail_b = max(cands_b, key=lambda pair: pair[0])[1].text[-400:] if cands_b else ""
                suffix = (
                    f"\n\nCandidate A reasoning tail:\n{tail_a}\nCandidate A answer: {a1}\n\n"
                    f"Candidate B reasoning tail:\n{tail_b}\nCandidate B answer: {a2}\n\n"
                    f"Compare both derivations carefully, identify any arithmetic or logic error, "
                    f"and output ONLY the correct final answer inside \\boxed{{"
                )
                ids = _encode(engine, suffix); prompt_ids = prompt_ids_shared
                prefix = prefill_shared_prefix(engine.model, prompt_ids, 1)
                vr = run_kv_shared_probe(engine.model, prefix["past_key_values"], prefix["attention_mask"],
                                         prefix["position_ids"], ids, 16, tokenizer=engine.tokenizer)
                vr.prefill_tokens = int(prefix.get("prefill_tokens", 0)) + (int(ids.shape[1]) if ids is not None else 0)
                aux_records.append(vr); verified_ans = _probe_answer(vr, kind); verify = True
                if verified_ans in {a1, a2}:
                    pred_choice = verified_ans
    elif method == "entropy_fork":
        primary = _trace(engine, prompt, 1, budget, 0.0, sid, not ablate_no_slot_compaction, dataset=dataset)[0]
        traces.append(primary); entropy = primary.per_token_entropy
        lo, hi = 32, min(len(entropy), max(33, int(.75 * len(entropy))))
        candidates = range(lo, hi) if hi > lo else range(len(entropy))
        fork = max(candidates, key=lambda i: sum(entropy[max(0, i - 15):i + 1]) / len(entropy[max(0, i - 15):i + 1])) if entropy else 0
        if _can_online(engine) and primary.token_ids:
            prefix_ids = _prompt_ids(engine, prompt, dataset=dataset)
            import torch
            suffix_prefix = torch.tensor(primary.token_ids[:fork], device=prefix_ids.device, dtype=prefix_ids.dtype).reshape(1, -1)
            exact = torch.cat((prefix_ids, suffix_prefix), dim=1)
            branch_prefix = prefill_prefix_tokens(engine.model, exact, 4)
            result = _shared_decode(engine, exact, 4, max(1, budget - fork), .7, sid + 1,
                not ablate_no_slot_compaction, prefix=branch_prefix)
            for branch in result["traces"]:
                branch.token_ids = primary.token_ids[:fork] + branch.token_ids
                branch.text = _decode_text(engine, branch.token_ids)
                branch.num_generated_tokens = len(branch.token_ids) - fork
            traces.extend(result["traces"])
        else: add(4, max(1, budget - fork), .7, offset=1)
        fdiv_step = fork
    else:  # spec_compress
        prefix = _trace(engine, prompt, 1, min(32, budget), 0.0, sid, not ablate_no_slot_compaction, dataset=dataset)[0]
        aux_records.append(prefix); h32 = _weighted_mean(prefix.per_token_entropy)
        if h32 < conf.get("spec_entropy_low", 1.0): k_adapt = 2
        elif h32 < conf.get("spec_entropy_high", 2.0): k_adapt = 4
        else: k_adapt = 8
        default_caps = {2: min(max_tokens, 128), 4: min(max_tokens, 256), 8: max_tokens}
        adaptive_max_tokens = min(max_tokens, int(conf.get("spec_adaptive_max_tokens", default_caps[k_adapt])))
        def margin_stop(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
            stopped = []
            for row, values in zip(active, margin_hist):
                if len(active) - len(stopped) <= 1:
                    break
                if values and sum(values) / len(values) < conf.get("margin_tau", -float("inf")):
                    stopped.append(row)
            return stopped, 0
        if _can_online(engine) and prefix.token_ids:
            import torch
            prompt_ids = _prompt_ids(engine, prompt, dataset=dataset)
            suffix_prefix = torch.tensor(prefix.token_ids, device=prompt_ids.device, dtype=prompt_ids.dtype).reshape(1, -1)
            result = _shared_decode(engine, torch.cat((prompt_ids, suffix_prefix), dim=1), k_adapt,
                max(1, adaptive_max_tokens - len(prefix.token_ids)), .7, sid + 1,
                not ablate_no_slot_compaction, margin_stop, online_stop_reason="margin_prune")
            for branch in result["traces"]:
                branch.token_ids = prefix.token_ids + branch.token_ids
                branch.text = _decode_text(engine, branch.token_ids)
                branch.num_generated_tokens = len(branch.token_ids) - len(prefix.token_ids)
            traces.extend(result["traces"])
        else: add(k_adapt, max(1, adaptive_max_tokens - len(prefix.token_ids)), .7, offset=1)

    if method != "veri_stop" and enable_truncation_rescue and _can_online(engine):
        prompt_ids_shared = _prompt_ids(engine, prompt, dataset=dataset)
        _apply_truncation_rescue(engine, prompt_ids_shared, traces, accepted_answers, aux_records, kind,
                                 rescued_indices=rescued_indices)

    candidate_answers = [accepted_answers.get(i) or _canonical(x, kind) for i, x in enumerate(traces)]
    weighted_methods = {"cisc", "deepconf", "veri_stop", "entropy_fork"}
    weights = ([_bottom_window_confidence(x, 64) for x in traces] if method == "deepconf"
               else [_confidence(x) for x in traces]) if method in weighted_methods else None
    if method == "esc" and early_exit_answer:
        voted_pred = early_exit_answer
    elif method in {"deer", "dynasor"} and early_exit_answer:
        voted_pred = early_exit_answer
    elif method == "deepconf":
        voted_pred = _official_deepconf_vote(traces, kind, accepted_answers=accepted_answers)
    elif method == "spec_compress":
        vote_pairs = [(i, x) for i, x in enumerate(traces) if x.stop_reason != "margin_prune"]
        voted_pred = _vote([accepted_answers.get(i) or _canonical(x, kind) for i, x in vote_pairs], None)
    else:
        voted_pred = _vote(candidate_answers, weights)
    gold = str(problem.get("gold_answer", problem.get("answer", "")))
    preverify_correct = answers_equivalent(voted_pred, gold, kind)
    verified = locals().get("pred_choice")
    pred = verified if verified and verified in set(candidate_answers) else voted_pred
    correct = answers_equivalent(pred, gold, kind)
    verification_flipped = bool(method == "veri_stop" and verify and correct and not preverify_correct)
    toks = sum(x.num_generated_tokens for x in traces) + sum(x.num_generated_tokens for x in aux_records)
    prefill = sum(x.prefill_tokens for x in traces) + sum(x.prefill_tokens for x in aux_records)
    metrics = {key: sum(v for tr in traces for v in getattr(tr, attr)) / max(1, sum(len(getattr(tr, attr)) for tr in traces)) for key, attr in (("mean_entropy", "per_token_entropy"), ("mean_margin", "per_token_margin"))}
    metrics["min_group_conf"] = min((_lowest_group_confidence(x, 64) for x in traces), default=0.0)
    metrics["shared_prefix_kv_hit_rate"] = sum(x.shared_prefix_kv_hit_rate for x in traces) / max(1, len(traces))
    if aux_records:
        metrics["aux_tokens"] = sum(x.num_generated_tokens for x in aux_records)
    if method == "entropy_fork": metrics["fdiv_step"] = fdiv_step
    if method == "spec_compress": metrics.update({"H_32": h32, "K_adapt": k_adapt, "adaptive_max_tokens": adaptive_max_tokens})
    if method == "veri_stop":
        width_used = len(traces)
    elif method == "deepconf": width_used = 8
    elif method == "entropy_fork": width_used = 5
    elif method == "spec_compress": width_used = 1 + k_adapt
    elif method in {"deer", "dynasor"}: width_used = 1
    else: width_used = len(traces)
    return ProblemResult(str(problem.get("problem_id", "")), pred, correct, toks, width_used, depth, width, verify, metrics, traces, prefill, verification_flipped, aux_records)


for _name in sorted(METHODS):
    exec(f"def {_name}(problem,engine,**kw): return run_method(problem,engine,'{_name}',**kw)")
