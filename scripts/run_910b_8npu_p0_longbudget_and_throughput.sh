#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

PY="/usr/local/python3.11.10/bin/python3"

# ==============================================================================
# Stage 1: Fast Multi-Query Concurrency Throughput Benchmark (NPU 0 & NPU 1)
# ==============================================================================
TP_OUT="$REPO_ROOT/outputs/longbudget_and_throughput"
TP_LOG="$TP_OUT/logs"
mkdir -p "$TP_OUT" "$TP_LOG"

LLAMA_MODEL="/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct"
LLAMA_CAL="$REPO_ROOT/outputs/full_llama8b/calibration/calibration_math500.json"
QWEN_MODEL="/root/work/models/Qwen2.5-7B-Instruct"
QWEN_CAL="$REPO_ROOT/outputs/full_qwen7b/calibration/calibration_math500.json"

for cf in "$LLAMA_CAL" "$QWEN_CAL"; do
  if [ ! -f "$cf" ]; then
    echo "[ERROR] Missing existing MATH-500 calibration: $cf" >&2
    exit 1
  fi
done

echo "[STAGE 1] Running parallel throughput benchmarks on NPU 0 (Llama-3-8B FP16) & NPU 1 (Qwen2.5-7B FP32)..."
( ASCEND_RT_VISIBLE_DEVICES="0" "$PY" "$REPO_ROOT/scripts/bench_throughput.py" \
    --model "$LLAMA_MODEL" --dtype float16 \
    --dataset math500 --calibration "$LLAMA_CAL" \
    --n-queries 16 --q-values 1,4,8 --max-tokens 512 \
    --require-accelerator \
    --output "$TP_OUT/throughput_llama8b_fp16.json" \
    > "$TP_LOG/throughput_llama8b_fp16.log" 2>&1 ) & PID_LLAMA=$!

( ASCEND_RT_VISIBLE_DEVICES="1" "$PY" "$REPO_ROOT/scripts/bench_throughput.py" \
    --model "$QWEN_MODEL" --dtype float32 \
    --dataset math500 --calibration "$QWEN_CAL" \
    --n-queries 16 --q-values 1,2,4 --max-tokens 512 \
    --require-accelerator \
    --output "$TP_OUT/throughput_qwen7b_fp32.json" \
    > "$TP_LOG/throughput_qwen7b_fp32.log" 2>&1 ) & PID_QWEN=$!

TP_FAIL=0
wait "$PID_LLAMA" || TP_FAIL=1
wait "$PID_QWEN" || TP_FAIL=1
if [ "$TP_FAIL" -ne 0 ]; then
  echo "[ERROR] Stage 1 throughput benchmark failed. Check logs in $TP_LOG" >&2
  exit 1
fi

"$PY" - "$TP_OUT/throughput_llama8b_fp16.json" "$TP_OUT/throughput_qwen7b_fp32.json" <<'EOF'
import json, sys
from pathlib import Path

for raw in sys.argv[1:]:
    p = Path(raw)
    if not p.is_file():
        print(f"[ERROR] Missing throughput JSON: {p}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(p.read_text(encoding="utf-8"))
    results = data.get("results") or {}
    required = ("sc8_batched", "veri_stop_batched", "veri_stop_nocomp_batched")
    q1_ok = all(((results.get(m) or {}).get("1") or {}).get("status") == "ok" for m in required)
    qgt1_ok = any(
        (cell or {}).get("status") == "ok"
        for cells in results.values()
        for qk, cell in (cells or {}).items()
        if int(qk) > 1
    )
    if not q1_ok or not qgt1_ok:
        print(f"[ERROR] Incomplete throughput JSON {p}: q1_ok={q1_ok}, qgt1_ok={qgt1_ok}", file=sys.stderr)
        sys.exit(1)
print("[STAGE 1 VERIFIED] Both throughput JSONs contain ok status for all 3 Q=1 methods and at least one Q>1 cell.")
EOF
echo "[STAGE 1 DONE] Outputs in $TP_OUT"

# ==============================================================================
# Stage 2: Long-Budget (L_max=1024) Official MATH-500 (N=500), Qwen2.5-7B FP32
# ==============================================================================
MODEL="$QWEN_MODEL"
MODEL_TAG="Qwen2.5-7B-Instruct"
DTYPE="float32"
OUT="$REPO_ROOT/outputs/longbudget_qwen7b_1024"
CAL_DIR="$OUT/calibration"
LOG_DIR="$OUT/logs"
SHARDS_ROOT="$OUT/shards"
NUM_SHARDS=8
CAL_MATH_1024="$CAL_DIR/calibration_math500_1024.json"

mkdir -p "$OUT" "$CAL_DIR" "$LOG_DIR" "$SHARDS_ROOT"

run_cal_sharded_1024() {
  local shard_dir="$CAL_DIR/math500_1024_shards"
  mkdir -p "$shard_dir"
  if [ -f "$CAL_MATH_1024" ]; then
    echo "[CAL] Reusing existing 1024-token calibration: $CAL_MATH_1024"
    return 0
  fi
  echo "[CAL] Running ${NUM_SHARDS}-NPU sharded calibration: ${MODEL_TAG} math500 (${DTYPE}, max_tokens=1024)"
  local pids=()
  for i in 0 1 2 3 4 5 6 7; do
    ( ASCEND_RT_VISIBLE_DEVICES="$i" "$PY" -m tts_budget.cli calibrate \
        --model "$MODEL" --dtype "$DTYPE" --dataset math500 --n-cal 250 \
        --seed 42 --max-tokens 1024 --num-shards "$NUM_SHARDS" --shard-idx "$i" \
        --output "$shard_dir/shard_${i}.json" \
        > "$LOG_DIR/cal_math500_1024_shard${i}.log" 2>&1 ) & pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" -ne 0 ]; then
    echo "[ERROR] Calibration shard failed for math500 max_tokens=1024" >&2
    exit 1
  fi
  "$PY" -m tts_budget.cli merge-calibration \
    --shards "$shard_dir/shard_*.json" \
    --dataset math500 --model "$MODEL" --seed 42 \
    --output "$CAL_MATH_1024" > "$LOG_DIR/merge_cal_math500_1024.log" 2>&1
}

is_merged_complete() {
  local out_dir="$1" dataset="$2" method="$3" seed="$4" max_tokens="$5" cal_path="${6:-}" extra_flag="${7:-}"
  "$PY" - "$out_dir" "$MODEL" "$DTYPE" "$dataset" "$method" "$seed" "$max_tokens" "$cal_path" "$extra_flag" <<'EOF'
import hashlib, json, sys
from pathlib import Path
out_dir, model, dtype, dataset, method, seed, max_tokens, cal_path, extra_flag = sys.argv[1:10]
expected = {"math500": 500, "gsm8k": 1319, "arc_c": 1172}.get(dataset)
if expected is None:
    sys.exit(1)
p = Path(out_dir)
sp = p / "summary.json"
mp = p / "metrics.jsonl"
if not sp.exists() or not mp.exists():
    sys.exit(1)
try:
    summary = json.loads(sp.read_text(encoding="utf-8"))
    meta = summary.get("meta") or {}
    lines = [ln for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
except Exception:
    sys.exit(1)
if len(rows) != expected or not all(isinstance(r, dict) for r in rows):
    sys.exit(1)
pids = [r.get("problem_id") for r in rows]
if not all(isinstance(pid, str) and pid.strip() for pid in pids):
    sys.exit(1)
if len(set(pids)) != len(rows) or len(rows) != expected:
    sys.exit(1)
expected_ablations = {
    "depth": extra_flag == "--ablate-no-depth-stop",
    "width": extra_flag == "--ablate-no-width-realloc",
    "contrastive": extra_flag == "--ablate-no-contrastive-verify",
    "truncation_rescue": extra_flag == "--ablate-no-truncation-rescue",
    "slot_compaction": extra_flag == "--ablate-no-slot-compaction",
}
if extra_flag == "--enable-truncation-rescue":
    expected_ablations["baseline_rescue"] = True
ok = (
    meta.get("model") == model
    and meta.get("dtype") == dtype
    and meta.get("dataset") == dataset
    and meta.get("split") == "test"
    and meta.get("method") == method
    and meta.get("seed") == int(seed)
    and meta.get("max_tokens") == int(max_tokens)
    and meta.get("n_total") == expected
    and meta.get("ablations") == expected_ablations
)
if ok and method in {"veri_stop", "deer", "deepconf", "spec_compress"}:
    if not cal_path or not Path(cal_path).is_file():
        sys.exit(1)
    try:
        expected_cal_sha = hashlib.sha256(Path(cal_path).read_bytes()).hexdigest()
    except Exception:
        sys.exit(1)
    ok = meta.get("calibration_sha256") == expected_cal_sha
sys.exit(0 if ok else 1)
EOF
}

run_eval_sharded() {
  local dataset="$1" split="$2" method="$3" seed="$4" max_tokens="$5" cal_file="$6" run_name="$7" extra_flag="${8:-}"
  local merged_dir="$OUT/${MODEL_TAG}_${dataset}_${run_name}_seed${seed}"
  local sroot="$SHARDS_ROOT/${dataset}_${run_name}_seed${seed}"
  if is_merged_complete "$merged_dir" "$dataset" "$method" "$seed" "$max_tokens" "$cal_file" "$extra_flag"; then
    echo "[EVAL] Skipping completed run: $merged_dir"
    return 0
  fi
  mkdir -p "$sroot"
  echo "[EVAL] Running ${NUM_SHARDS}-NPU sharded eval: ${dataset}/${split} ${run_name} seed=${seed} max_tokens=${max_tokens} ${extra_flag}"
  local pids=()
  for i in 0 1 2 3 4 5 6 7; do
    local sdir="$sroot/shard_${i}"
    local cmd=("$PY" -m tts_budget.cli eval
      --model "$MODEL" --dtype "$DTYPE"
      --dataset "$dataset" --split "$split"
      --method "$method" --seed "$seed"
      --max-tokens "$max_tokens" --resume
      --num-shards "$NUM_SHARDS" --shard-idx "$i"
      --output "$sdir")
    if [ -n "$cal_file" ]; then
      cmd+=(--calibration "$cal_file")
    fi
    if [ -n "$extra_flag" ]; then
      cmd+=("$extra_flag")
    fi
    ( ASCEND_RT_VISIBLE_DEVICES="$i" "${cmd[@]}" > "$LOG_DIR/${dataset}_${run_name}_seed${seed}_shard${i}.log" 2>&1 ) & pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" -ne 0 ]; then
    echo "[ERROR] Eval shard failed for ${dataset} ${run_name} seed=${seed}" >&2
    exit 1
  fi
  "$PY" -m tts_budget.cli merge-eval \
    --shards "$sroot/shard_*" \
    --dataset "$dataset" --split "$split" \
    --output "$merged_dir" > "$LOG_DIR/merge_${dataset}_${run_name}_seed${seed}.log" 2>&1
}

run_cal_sharded_1024

run_eval_sharded "math500" "test" "sc8" 0 1024 "" "sc8" ""
run_eval_sharded "math500" "test" "esc" 0 1024 "" "esc" ""
run_eval_sharded "math500" "test" "deepconf" 0 1024 "$CAL_MATH_1024" "deepconf" ""
run_eval_sharded "math500" "test" "veri_stop" 0 1024 "$CAL_MATH_1024" "veri_stop" ""
run_eval_sharded "math500" "test" "veri_stop" 0 1024 "$CAL_MATH_1024" "veri_stop_norescue" "--ablate-no-truncation-rescue"

"$PY" -m tts_budget.cli compare \
  --run-dir "$OUT/${MODEL_TAG}_math500_veri_stop_seed0" \
  --baseline-dir "$OUT/${MODEL_TAG}_math500_sc8_seed0"
"$PY" -m tts_budget.cli compare \
  --run-dir "$OUT/${MODEL_TAG}_math500_veri_stop_norescue_seed0" \
  --baseline-dir "$OUT/${MODEL_TAG}_math500_sc8_seed0"

echo "[DONE] P0 long-budget (L_max=1024) + throughput complete -> ${OUT}"
