#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

PY="/usr/local/python3.11.10/bin/python3"
MODEL="/root/work/models/Qwen2.5-7B-Instruct"
DTYPE="float32"
DATASET="math500"
OUT="$REPO_ROOT/outputs/poc_race_math200_v2"
SHARD_DIR="$OUT/cal_shards"
CAL_OUT="$OUT/calibration_qwen7b_fp32.json"
LOG_DIR="$OUT/logs"

mkdir -p "$OUT" "$SHARD_DIR" "$LOG_DIR"

echo "=== [Stage A] Sharded 8-NPU Calibration (n_cal=250, dtype=$DTYPE, max_tokens=512) ==="
PIDS=()
FAIL=0
for i in 0 1 2 3 4 5 6 7; do
  (
    export ASCEND_RT_VISIBLE_DEVICES="$i"
    "$PY" -m tts_budget.cli calibrate \
      --model "$MODEL" \
      --dtype "$DTYPE" \
      --dataset "$DATASET" \
      --n-cal 250 \
      --seed 0 \
      --max-tokens 512 \
      --num-shards 8 \
      --shard-idx "$i" \
      --output "$SHARD_DIR/qwen7b_${DATASET}_shard${i}.json" \
      > "$LOG_DIR/cal_shard${i}.log" 2>&1
  ) &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
(( FAIL == 0 )) || { echo "[ERROR] Stage A calibration shard failed" >&2; exit 1; }

"$PY" -m tts_budget.cli merge-calibration \
  --shards "$SHARD_DIR/qwen7b_${DATASET}_shard*.json" \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --delta 0.04 \
  --seed 0 \
  --output "$CAL_OUT" \
  > "$LOG_DIR/merge_calibration.log" 2>&1
echo "[INFO] Merged calibration saved to $CAL_OUT"

echo "=== [Stage B] 8-NPU Parallel PoC200 Race (dtype=$DTYPE, max_tokens=512) ==="
run_worker() {
  local dev="$1"
  shift
  export ASCEND_RT_VISIBLE_DEVICES="$dev"
  for spec in "$@"; do
    local method="$spec"
    local suffix="$spec"
    local extra_args=()
    if [[ "$spec" == "veri_stop_nocomp" ]]; then
      method="veri_stop"
      extra_args+=(--ablate-no-slot-compaction)
    fi
    "$PY" -m tts_budget.cli eval \
      --model "$MODEL" \
      --dtype "$DTYPE" \
      --dataset "$DATASET" \
      --split poc200 \
      --method "$method" \
      --seed 0 \
      --max-tokens 512 \
      --resume \
      --calibration "$CAL_OUT" \
      "${extra_args[@]}" \
      --output "$OUT/Qwen2.5-7B-Instruct_${suffix}_seed0" \
      > "$LOG_DIR/eval_${suffix}.log" 2>&1 || return 1
  done
}

PIDS=()
FAIL=0
run_worker 0 greedy agree_only & PIDS+=("$!")
run_worker 1 sc8 & PIDS+=("$!")
run_worker 2 esc cisc & PIDS+=("$!")
run_worker 3 deepconf & PIDS+=("$!")
run_worker 4 deer dynasor & PIDS+=("$!")
run_worker 5 tale_ep entropy_fork & PIDS+=("$!")
run_worker 6 spec_compress & PIDS+=("$!")
run_worker 7 veri_stop veri_stop_nocomp & PIDS+=("$!")

for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
(( FAIL == 0 )) || { echo "[ERROR] Stage B eval worker failed" >&2; exit 1; }

echo "=== [Stage C] Compare vs sc8, Gate Check, and Summary ==="
CANDIDATES=(veri_stop entropy_fork spec_compress deepconf deer dynasor esc cisc agree_only tale_ep greedy veri_stop_nocomp)
BASE_DIR="$OUT/Qwen2.5-7B-Instruct_sc8_seed0"
for cand in "${CANDIDATES[@]}"; do
  "$PY" -m tts_budget.cli compare \
    --run-dir "$OUT/Qwen2.5-7B-Instruct_${cand}_seed0" \
    --baseline-dir "$BASE_DIR" \
    > "$LOG_DIR/compare_${cand}.log" 2>&1
done

GATE_RC=0
"$PY" -m tts_budget.cli gate-check \
  --run-dir "$OUT/Qwen2.5-7B-Instruct_veri_stop_seed0" \
  --n-min 200 \
  > "$OUT/gate_check_veri_stop.json" 2>&1 || GATE_RC=$?

"$PY" - "$OUT" "$GATE_RC" <<'PYEOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
gate_rc = int(sys.argv[2])
base_name = "Qwen2.5-7B-Instruct_sc8_seed0"
methods = [
    "sc8", "veri_stop", "veri_stop_nocomp", "entropy_fork", "spec_compress",
    "deepconf", "deer", "dynasor", "esc", "cisc", "agree_only", "tale_ep", "greedy",
]

lines = [
    "# Qwen2.5-7B-Instruct MATH-500 PoC-200 Race Summary (float32)",
    "",
    f"- Gate check (`veri_stop`, `n_min=200`): exit code `{gate_rc}`",
    "",
    "| Method | n | Acc (%) | Avg Tokens | ΔAcc vs SC8 (pp) | Tok Red vs SC8 (%) | McNemar p | Premature Exit Err |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]

for m in methods:
    run_dir = out / f"Qwen2.5-7B-Instruct_{m}_seed0"
    metrics_file = run_dir / "metrics.jsonl"
    summary_file = run_dir / "summary.json"
    if not metrics_file.exists():
        lines.append(f"| {m} | 0 | - | - | - | - | - | - |")
        continue
    rows = [json.loads(x) for x in metrics_file.read_text().splitlines() if x.strip()]
    n = len(rows)
    acc = 100.0 * sum(bool(r.get("correct")) for r in rows) / max(1, n)
    avg_tok = sum(int(r.get("total_generated_tokens", 0)) for r in rows) / max(1, n)
    summ = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    ps = (summ.get("paired_stats_vs_baselines") or {}).get(base_name) or {}
    if m == "sc8" or not ps:
        dacc = tokred = mcp = pe = "-"
    else:
        dacc = f"{ps.get('acc_diff_pp', 0.0):+.2f}"
        tokred = f"{ps.get('tok_reduction_pct', 0.0):+.2f}"
        mcp = f"{ps.get('mcnemar_p', 1.0):.4g}"
        pe = f"{ps.get('premature_exit_error_rate', 0.0):.4f}"
    lines.append(f"| {m} | {n} | {acc:.2f} | {avg_tok:.1f} | {dacc} | {tokred} | {mcp} | {pe} |")

lines.append("")
(out / "poc_summary.md").write_text("\n".join(lines))
print(f"[INFO] Wrote {out / 'poc_summary.md'}")
PYEOF

cat "$OUT/poc_summary.md"
exit "$GATE_RC"
