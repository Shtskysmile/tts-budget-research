#!/usr/bin/env python3
"""Multi-query concurrency throughput benchmark for TTS_Budget_Research.

Compares three batched decoding configurations across concurrency levels Q:
  1. sc8_batched              : static Q * 8 batch, enable_slot_compaction=True
  2. veri_stop_batched        : wave-packed Q * 2 -> Q_w2 * 2 -> Q_w3 * 4 with online
                                depth-stop probes, truncation rescue, and weighted vote,
                                enable_slot_compaction=True
  3. veri_stop_nocomp_batched : same end-to-end VERI-STOP policy as veri_stop_batched,
                                enable_slot_compaction=False
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python3 scripts/bench_throughput.py`.
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from tts_budget.datasets import load_dataset
from tts_budget.engine import InferenceEngine, batched_decode_with_compaction
from tts_budget.methods import (
    VERI_SUFFIX,
    _apply_truncation_rescue,
    _can_online,
    _canonical,
    _confidence,
    _decode_text,
    _lowest_group_confidence,
    _probe,
    _probe_answer,
    _vote,
    _weighted_mean,
)
from tts_budget.parsing import answers_equivalent, extract_explicit_answer

_METHOD_MODES = {
    "sc8_batched": "sc8_batched_compacted",
    "veri_stop_batched": "veri_stop_batched_compacted",
    "veri_stop_nocomp_batched": "veri_stop_batched_uncompacted",
}


def _kind_for_dataset(dataset: str) -> str:
    return "arc_c" if dataset.lower() == "arc_c" else "math"


def validate_calibration(
    calibration: dict[str, Any],
    *,
    model: str,
    dataset: str,
    dtype: str | None = None,
    max_tokens: int | None = None,
) -> None:
    """Validate that a calibration JSON matches the requested benchmark configuration."""
    cal_model = calibration.get("model")
    if cal_model != model:
        raise ValueError(
            f"Calibration model mismatch: expected {model!r}, got {cal_model!r}"
        )
    cal_dataset = calibration.get("dataset")
    if cal_dataset != dataset:
        raise ValueError(
            f"Calibration dataset mismatch: expected {dataset!r}, got {cal_dataset!r}"
        )
    if dtype is not None and "dtype" in calibration and calibration["dtype"] is not None:
        cal_dtype = calibration["dtype"]
        if cal_dtype != dtype:
            raise ValueError(
                f"Calibration dtype mismatch: expected {dtype!r}, got {cal_dtype!r}"
            )
    if max_tokens is not None and "max_tokens" in calibration and calibration["max_tokens"] is not None:
        cal_max_tokens = int(calibration["max_tokens"])
        if cal_max_tokens != int(max_tokens):
            raise ValueError(
                f"Calibration max_tokens mismatch: expected {int(max_tokens)}, got {cal_max_tokens}"
            )


def _ensure_accelerator(device: Any, require_accelerator: bool) -> None:
    if not require_accelerator:
        return
    dev_str = str(device).strip().lower()
    if dev_str == "cpu" or dev_str.startswith("cpu:"):
        raise RuntimeError(
            f"--require-accelerator set, but resolved device is {device!r} (CPU fallback forbidden)."
        )


def _sync_device(device: Any) -> None:
    import torch

    dev_str = str(device).lower()
    if dev_str.startswith("npu") and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    elif dev_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_memory(device: Any) -> None:
    import torch

    dev_str = str(device).lower()
    try:
        if dev_str.startswith("npu") and hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.reset_peak_memory_stats()
        elif dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_memory_gb(device: Any) -> float:
    import torch

    dev_str = str(device).lower()
    try:
        if dev_str.startswith("npu") and hasattr(torch, "npu") and torch.npu.is_available():
            return float(torch.npu.max_memory_allocated()) / (1024.0 ** 3)
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def _cleanup_device(device: Any) -> None:
    gc.collect()
    import torch

    dev_str = str(device).lower()
    try:
        if dev_str.startswith("npu") and hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
        elif dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_oom(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(torch, "OutOfMemoryError", ())
    if isinstance(exc, (MemoryError, oom_cls)):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("oom" in msg) or ("cannot allocate" in msg)


def _left_pad_batch(encoded_list: list[Any], pad_token_id: int, device: Any):
    """Left-pad a sequence of 1D/2D token-id tensors into (input_ids, attention_mask)."""
    import torch

    rows = []
    for t in encoded_list:
        if not hasattr(t, "ndim"):
            t = torch.tensor(t, dtype=torch.long)
        if t.ndim == 2:
            t = t[0]
        rows.append(t.to(dtype=torch.long, device=device))
    max_len = max(int(r.shape[0]) for r in rows)
    batch = len(rows)
    input_ids = torch.full((batch, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for i, r in enumerate(rows):
        length = int(r.shape[0])
        if length > 0:
            input_ids[i, max_len - length :] = r
            attention_mask[i, max_len - length :] = 1
    return input_ids, attention_mask


def _guard_threshold(score: float, threshold: float | None) -> bool:
    if threshold is None:
        return False
    return float(score) >= float(threshold)


def _wave1_resolved(
    traces: list[Any],
    accepted: dict[int, str],
    kind: str,
    tau_width: float | None,
) -> bool:
    if len(traces) < 2:
        return False
    answers = [accepted.get(i) or _canonical(traces[i], kind) for i in range(2)]
    lgcs = [_lowest_group_confidence(traces[i], 64) for i in range(2)]
    return bool(answers[0]) and answers[0] == answers[1] and _guard_threshold(min(lgcs), tau_width)


def _wave2_resolved(
    traces: list[Any],
    accepted: dict[int, str],
    kind: str,
    tau_width: float | None,
) -> bool:
    if len(traces) < 4:
        return False
    answers = [accepted.get(i) or _canonical(traces[i], kind) for i in range(4)]
    lgcs = [_lowest_group_confidence(traces[i], 64) for i in range(4)]
    counts: dict[str, int] = {}
    for a in answers:
        if a:
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return False
    best_ans = max(counts, key=counts.get)
    if counts[best_ans] < 3:
        return False
    sup_lgcs = [lgcs[i] for i, a in enumerate(answers) if a == best_ans]
    mean_lgc = sum(sup_lgcs) / len(sup_lgcs) if sup_lgcs else 0.0
    return _guard_threshold(mean_lgc, tau_width)


def _make_depth_callback(
    engine: Any,
    *,
    kind: str,
    tau_depth: float | None,
    max_tokens: int,
    slot_map: list[tuple[int, int]],
    probe_counts: dict[tuple[int, int], int],
    accepted_by_query: list[dict[int, str]],
    depth_stop_slots: set[tuple[int, int]],
):
    """Build the production VERI-STOP online depth-stopping callback for a batched wave."""

    def depth_callback(step, active, emitted, conf_hist, ent_hist, margin_hist, cache, mask, pos):
        if step >= max_tokens:
            return [], 0
        stopped = []
        spent = 0
        for j, row in enumerate(active):
            if len(emitted[j]) < 64:
                continue
            row_int = int(row)
            if row_int >= len(slot_map):
                continue
            slot_key = slot_map[row_int]
            if probe_counts.get(slot_key, 0) >= 1:
                continue
            text = _decode_text(engine, emitted[j])
            has_explicit = bool(extract_explicit_answer(text, kind))
            if not (has_explicit or (len(emitted[j]) >= 192 and "\n\n" in text)):
                continue
            hist = ent_hist[j] if ent_hist and j < len(ent_hist) else []
            if not hist:
                continue
            prefix_h = float(hist[0])
            recent_h = _weighted_mean(hist[-16:])
            if recent_h >= prefix_h:
                continue
            probe_counts[slot_key] = probe_counts.get(slot_key, 0) + 1
            probe = _probe(engine, cache, mask, pos, j, VERI_SUFFIX, 16)
            spent += int(probe.num_generated_tokens)
            answer = _probe_answer(probe, kind)
            if answer and _guard_threshold(probe.geom_prob, tau_depth):
                probe.answer = answer
                stopped.append(row)
                depth_stop_slots.add(slot_key)
                qi, trace_slot = slot_key
                accepted_by_query[qi][trace_slot] = answer
        return stopped, spent

    return depth_callback


def _run_config_for_q(
    config: str,
    engine: Any,
    items: list[dict[str, Any]],
    encoded_items: list[Any],
    *,
    q: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    kind: str,
    tau_width: float | None,
    tau_depth: float | None,
    pad_token_id: int,
    decode_fn: Any,
) -> dict[str, Any]:
    device = getattr(engine, "device", "cpu")
    n_queries = len(encoded_items)
    total_wall = 0.0
    total_gen_tokens = 0
    total_width = 0
    total_compaction_events = 0
    total_depth_stopped = 0
    total_rescue_probes = 0
    peak_hbm_gb = 0.0
    n_with_gold = 0
    n_correct = 0

    for chunk_start in range(0, n_queries, q):
        chunk = encoded_items[chunk_start : chunk_start + q]
        chunk_items = items[chunk_start : chunk_start + q]
        q_cur = len(chunk)
        q_seed = int(seed) + chunk_start

        _reset_peak_memory(device)
        _sync_device(device)
        t0 = time.perf_counter()

        if config == "sc8_batched":
            prompts = [enc for enc in chunk for _ in range(8)]
            input_ids, attention_mask = _left_pad_batch(prompts, pad_token_id, device)
            out = decode_fn(
                engine.model,
                input_ids,
                attention_mask,
                max_new_tokens=max_tokens,
                enable_slot_compaction=True,
                temperature=temperature,
                tokenizer=engine.tokenizer,
                seed=q_seed,
            )
            traces = out["traces"]
            total_gen_tokens += sum(int(t.num_generated_tokens) for t in traces)
            total_width += q_cur * 8
            total_compaction_events += int(out.get("slot_compaction_events", 0))
            for qi in range(q_cur):
                qt = traces[qi * 8 : (qi + 1) * 8]
                answers = [_canonical(t, kind) for t in qt]
                pred = _vote(answers)
                gold = str(chunk_items[qi].get("gold_answer", chunk_items[qi].get("answer", "")))
                if gold.strip():
                    n_with_gold += 1
                    if answers_equivalent(pred, gold, kind):
                        n_correct += 1
        else:
            compact = config == "veri_stop_batched"
            query_traces: list[list[Any]] = [[] for _ in range(q_cur)]
            accepted_by_query: list[dict[int, str]] = [{} for _ in range(q_cur)]
            probe_counts: dict[tuple[int, int], int] = {}
            depth_stop_slots: set[tuple[int, int]] = set()

            # Wave 1: Q * 2
            w1_prompts = [enc for enc in chunk for _ in range(2)]
            w1_slot_map = [(qi, slot) for qi in range(q_cur) for slot in (0, 1)]
            cb1 = _make_depth_callback(
                engine,
                kind=kind,
                tau_depth=tau_depth,
                max_tokens=max_tokens,
                slot_map=w1_slot_map,
                probe_counts=probe_counts,
                accepted_by_query=accepted_by_query,
                depth_stop_slots=depth_stop_slots,
            )
            input_ids, attention_mask = _left_pad_batch(w1_prompts, pad_token_id, device)
            out1 = decode_fn(
                engine.model,
                input_ids,
                attention_mask,
                max_new_tokens=max_tokens,
                enable_slot_compaction=compact,
                temperature=temperature,
                chunk_size=64,
                tokenizer=engine.tokenizer,
                seed=q_seed,
                online_stop_fn=cb1,
                online_stop_reason="online_prune",
            )
            t1 = out1["traces"]
            total_gen_tokens += sum(int(t.num_generated_tokens) for t in t1)
            total_gen_tokens += int(out1.get("probe_tokens", 0))
            total_compaction_events += int(out1.get("slot_compaction_events", 0))
            unresolved_w2: list[int] = []
            for qi in range(q_cur):
                qt = t1[qi * 2 : (qi + 1) * 2]
                query_traces[qi].extend(qt)
                if not _wave1_resolved(query_traces[qi], accepted_by_query[qi], kind, tau_width):
                    unresolved_w2.append(qi)

            # Wave 2: Q_w2 * 2
            unresolved_w3: list[int] = []
            if unresolved_w2:
                w2_prompts = [chunk[qi] for qi in unresolved_w2 for _ in range(2)]
                w2_slot_map = [(qi, slot) for qi in unresolved_w2 for slot in (2, 3)]
                cb2 = _make_depth_callback(
                    engine,
                    kind=kind,
                    tau_depth=tau_depth,
                    max_tokens=max_tokens,
                    slot_map=w2_slot_map,
                    probe_counts=probe_counts,
                    accepted_by_query=accepted_by_query,
                    depth_stop_slots=depth_stop_slots,
                )
                input_ids, attention_mask = _left_pad_batch(w2_prompts, pad_token_id, device)
                out2 = decode_fn(
                    engine.model,
                    input_ids,
                    attention_mask,
                    max_new_tokens=max_tokens,
                    enable_slot_compaction=compact,
                    temperature=temperature,
                    chunk_size=64,
                    tokenizer=engine.tokenizer,
                    seed=q_seed + 2,
                    online_stop_fn=cb2,
                    online_stop_reason="online_prune",
                )
                t2 = out2["traces"]
                total_gen_tokens += sum(int(t.num_generated_tokens) for t in t2)
                total_gen_tokens += int(out2.get("probe_tokens", 0))
                total_compaction_events += int(out2.get("slot_compaction_events", 0))
                for pos, qi in enumerate(unresolved_w2):
                    qt = t2[pos * 2 : (pos + 1) * 2]
                    query_traces[qi].extend(qt)
                    if not _wave2_resolved(query_traces[qi], accepted_by_query[qi], kind, tau_width):
                        unresolved_w3.append(qi)

            # Wave 3: Q_w3 * 4
            if unresolved_w3:
                w3_prompts = [chunk[qi] for qi in unresolved_w3 for _ in range(4)]
                w3_slot_map = [(qi, slot) for qi in unresolved_w3 for slot in (4, 5, 6, 7)]
                cb3 = _make_depth_callback(
                    engine,
                    kind=kind,
                    tau_depth=tau_depth,
                    max_tokens=max_tokens,
                    slot_map=w3_slot_map,
                    probe_counts=probe_counts,
                    accepted_by_query=accepted_by_query,
                    depth_stop_slots=depth_stop_slots,
                )
                input_ids, attention_mask = _left_pad_batch(w3_prompts, pad_token_id, device)
                out3 = decode_fn(
                    engine.model,
                    input_ids,
                    attention_mask,
                    max_new_tokens=max_tokens,
                    enable_slot_compaction=compact,
                    temperature=temperature,
                    chunk_size=64,
                    tokenizer=engine.tokenizer,
                    seed=q_seed + 4,
                    online_stop_fn=cb3,
                    online_stop_reason="online_prune",
                )
                t3 = out3["traces"]
                total_gen_tokens += sum(int(t.num_generated_tokens) for t in t3)
                total_gen_tokens += int(out3.get("probe_tokens", 0))
                total_compaction_events += int(out3.get("slot_compaction_events", 0))
                for pos, qi in enumerate(unresolved_w3):
                    qt = t3[pos * 4 : (pos + 1) * 4]
                    query_traces[qi].extend(qt)

            # Budget-Boundary Truncation Rescue + geometric-mean confidence-weighted voting
            can_rescue = _can_online(engine)
            for qi in range(q_cur):
                qt = query_traces[qi]
                if can_rescue and len(qt) <= 8:
                    aux_records: list[Any] = []
                    _apply_truncation_rescue(
                        engine,
                        chunk[qi],
                        qt,
                        accepted_by_query[qi],
                        aux_records,
                        kind,
                    )
                    if aux_records:
                        total_rescue_probes += len(aux_records)
                        total_gen_tokens += sum(int(r.num_generated_tokens) for r in aux_records)
                answers = [accepted_by_query[qi].get(i) or _canonical(t, kind) for i, t in enumerate(qt)]
                weights = [_confidence(t) for t in qt]
                pred = _vote(answers, weights)
                gold = str(chunk_items[qi].get("gold_answer", chunk_items[qi].get("answer", "")))
                if gold.strip():
                    n_with_gold += 1
                    if answers_equivalent(pred, gold, kind):
                        n_correct += 1

            total_width += sum(len(qt) for qt in query_traces)
            total_depth_stopped += len(depth_stop_slots)

        _sync_device(device)
        total_wall += time.perf_counter() - t0
        peak_hbm_gb = max(peak_hbm_gb, _peak_memory_gb(device))

    wall_sec = max(total_wall, 1e-9)
    accuracy = round(n_correct / n_with_gold, 4) if n_with_gold > 0 else None
    return {
        "status": "ok",
        "method_mode": _METHOD_MODES[config],
        "q": int(q),
        "n_queries": int(n_queries),
        "accuracy": accuracy,
        "wall_sec": round(wall_sec, 6),
        "queries_per_min": round(60.0 * n_queries / wall_sec, 4),
        "total_generated_tokens": int(total_gen_tokens),
        "tokens_per_sec": round(total_gen_tokens / wall_sec, 4),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "mean_width": round(total_width / max(1, n_queries), 4),
        "slot_compaction_events": int(total_compaction_events),
        "depth_stopped_traces": int(total_depth_stopped),
        "truncation_rescue_probes": int(total_rescue_probes),
        "speedup_vs_sc8": None,
    }


def run_throughput_benchmark(
    engine: Any,
    items: list[dict[str, Any]],
    *,
    calibration: dict[str, Any],
    q_values: list[int],
    max_tokens: int = 512,
    temperature: float = 0.7,
    seed: int = 0,
    dataset: str = "math500",
    decode_fn: Any = None,
) -> dict[str, Any]:
    """Run the multi-query concurrency benchmark across configs and Q values."""
    if decode_fn is None:
        decode_fn = batched_decode_with_compaction
    kind = _kind_for_dataset(dataset)
    tau_width = calibration.get("tau_width", None)
    if tau_width is not None:
        tau_width = float(tau_width)
    tau_depth = calibration.get("tau_depth", None)
    if tau_depth is not None:
        tau_depth = float(tau_depth)
    tokenizer = getattr(engine, "tokenizer", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0) or 0
    device = getattr(engine, "device", "cpu")

    encoded_items = [engine.encode(item["problem"], dataset=dataset) for item in items]
    configs = ("sc8_batched", "veri_stop_batched", "veri_stop_nocomp_batched")
    results: dict[str, dict[str, Any]] = {cfg: {} for cfg in configs}

    for q in q_values:
        q_key = str(int(q))
        for cfg in configs:
            try:
                cell = _run_config_for_q(
                    cfg,
                    engine,
                    items,
                    encoded_items,
                    q=int(q),
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    seed=int(seed),
                    kind=kind,
                    tau_width=tau_width,
                    tau_depth=tau_depth,
                    pad_token_id=int(pad_token_id),
                    decode_fn=decode_fn,
                )
            except Exception as exc:
                if _is_oom(exc):
                    cell = {
                        "status": "oom",
                        "method_mode": _METHOD_MODES[cfg],
                        "q": int(q),
                        "n_queries": len(encoded_items),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _cleanup_device(device)
                else:
                    raise
            results[cfg][q_key] = cell

        # Fill speedup_vs_sc8 for this Q.
        sc8_cell = results["sc8_batched"].get(q_key, {})
        sc8_wall = sc8_cell.get("wall_sec") if sc8_cell.get("status") == "ok" else None
        for cfg in configs:
            cell = results[cfg].get(q_key, {})
            if cell.get("status") == "ok" and sc8_wall and cell.get("wall_sec", 0.0) > 0:
                cell["speedup_vs_sc8"] = round(float(sc8_wall) / float(cell["wall_sec"]), 4)
            elif cell.get("status") == "ok" and cfg == "sc8_batched":
                cell["speedup_vs_sc8"] = 1.0

    return {
        "meta": {
            "model": getattr(engine, "model_name", "unknown"),
            "device": str(device),
            "dataset": dataset,
            "n_queries": len(items),
            "q_values": [int(q) for q in q_values],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "tau_width": tau_width,
            "tau_depth": tau_depth,
            "method_modes": dict(_METHOD_MODES),
        },
        "results": results,
    }


def _check_exit_status(payload: dict[str, Any]) -> int:
    """Fail-closed exit check: require all 3 Q=1 methods ok and at least one Q>1 cell ok."""
    results = payload.get("results") or {}
    required_methods = ("sc8_batched", "veri_stop_batched", "veri_stop_nocomp_batched")
    for cfg in required_methods:
        if ((results.get(cfg) or {}).get("1") or {}).get("status") != "ok":
            return 1
    any_q_gt_1_ok = any(
        (cell or {}).get("status") == "ok"
        for cells in results.values()
        for q_key, cell in (cells or {}).items()
        if int(q_key) > 1
    )
    if not any_q_gt_1_ok:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-query concurrency throughput benchmark.")
    parser.add_argument("--model", required=True, help="Local Hugging Face model directory.")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--dataset", default="math500", choices=("math500", "gsm8k", "arc_c"))
    parser.add_argument("--calibration", required=True, help="Path to calibration JSON.")
    parser.add_argument("--n-queries", type=int, default=16)
    parser.add_argument("--q-values", default="1,2,4", help="Comma-separated concurrency levels.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--require-accelerator",
        action="store_true",
        default=False,
        help="Fail immediately if resolved device is CPU.",
    )
    parser.add_argument("--output", required=True, help="Output JSON path.")
    args = parser.parse_args(argv)

    q_values = [int(x.strip()) for x in args.q_values.split(",") if x.strip()]
    if not q_values or any(q < 1 for q in q_values):
        raise ValueError(f"Invalid --q-values: {args.q_values}")

    cal_path = Path(args.calibration)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {cal_path}")
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    validate_calibration(
        calibration,
        model=args.model,
        dataset=args.dataset,
        dtype=args.dtype,
        max_tokens=int(args.max_tokens),
    )

    items = load_dataset(args.dataset, split="test", data_dir=args.data_dir, limit=int(args.n_queries))
    engine = InferenceEngine(args.model, dtype=args.dtype, local_files_only=True)
    _ensure_accelerator(getattr(engine, "device", "cpu"), bool(args.require_accelerator))

    payload = run_throughput_benchmark(
        engine,
        items,
        calibration=calibration,
        q_values=q_values,
        max_tokens=int(args.max_tokens),
        temperature=float(args.temperature),
        seed=int(args.seed),
        dataset=args.dataset,
    )
    payload["meta"]["dtype"] = args.dtype
    payload["meta"]["calibration"] = str(cal_path)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    exit_code = _check_exit_status(payload)
    if exit_code != 0:
        print(
            f"[ERROR] Throughput benchmark failed closed (Q=1 failure or zero Q>1 successes). "
            f"Diagnostics written to {out_path}",
            file=sys.stderr,
        )
        return exit_code
    print(f"[DONE] Throughput benchmark written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
