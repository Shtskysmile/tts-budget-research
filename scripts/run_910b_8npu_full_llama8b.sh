#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

PY="/usr/local/python3.11.10/bin/python3"
MODEL="/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct"
MODEL_TAG="Meta-Llama-3-8B-Instruct"
DTYPE="float16"
OUT="$REPO_ROOT/outputs/full_llama8b"
CAL_DIR="$OUT/calibration"
LOG_DIR="$OUT/logs"
SHARDS_ROOT="$OUT/shards"
REUSE_MATH_CAL="$REPO_ROOT/outputs/poc_race_math200_v2/calibration_llama8b_fp16.json"
NUM_SHARDS=8

mkdir -p "$OUT" "$CAL_DIR" "$LOG_DIR" "$SHARDS_ROOT"

run_cal_sharded() {
  local dataset="$1" max_tokens="$2" cal_out="$3"
  local shard_dir="$CAL_DIR/${dataset}_shards"
  mkdir -p "$shard_dir"
  if [ -f "$cal_out" ]; then
    echo "[CAL] Reusing existing calibration: $cal_out"
    return 0
  fi
  echo "[CAL] Running ${NUM_SHARDS}-NPU sharded calibration: ${MODEL_TAG} ${dataset} (${DTYPE}, max_tokens=${max_tokens})"
  local pids=()
  for i in 0 1 2 3 4 5 6 7; do
    ( ASCEND_RT_VISIBLE_DEVICES="$i" "$PY" -m tts_budget.cli calibrate \
        --model "$MODEL" --dtype "$DTYPE" --dataset "$dataset" --n-cal 250 \
        --seed 42 --max-tokens "$max_tokens" --num-shards "$NUM_SHARDS" --shard-idx "$i" \
        --output "$shard_dir/shard_${i}.json" \
        > "$LOG_DIR/cal_${dataset}_shard${i}.log" 2>&1 ) & pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" -ne 0 ]; then
    echo "[ERROR] Calibration shard failed for ${dataset}" >&2
    exit 1
  fi
  "$PY" -m tts_budget.cli merge-calibration \
    --shards "$shard_dir/shard_*.json" \
    --dataset "$dataset" --model "$MODEL" --seed 42 \
    --output "$cal_out" > "$LOG_DIR/merge_cal_${dataset}.log" 2>&1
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

# Stage 1: Calibration (reuse existing MATH-500 calibration if present)
CAL_MATH="$CAL_DIR/calibration_math500.json"
if [ -f "$REUSE_MATH_CAL" ] && [ ! -f "$CAL_MATH" ]; then
  echo "[CAL] Reusing existing MATH-500 calibration: $REUSE_MATH_CAL"
  cp "$REUSE_MATH_CAL" "$CAL_MATH"
fi
run_cal_sharded "math500" 512 "$CAL_MATH"
CAL_GSM8K="$CAL_DIR/calibration_gsm8k.json"
run_cal_sharded "gsm8k" 512 "$CAL_GSM8K"
CAL_ARC="$CAL_DIR/calibration_arc_c.json"
run_cal_sharded "arc_c" 384 "$CAL_ARC"

# Stage 2: Full Official MATH-500 (test, 500 items, max_tokens=512)
for method in greedy deer dynasor sc8 esc deepconf cisc; do
  cal_arg=""
  if [[ "$method" == "deer" || "$method" == "deepconf" ]]; then
    cal_arg="$CAL_MATH"
  fi
  run_eval_sharded "math500" "test" "$method" 0 512 "$cal_arg" "$method" ""
done
for seed in 0 1 2; do
  run_eval_sharded "math500" "test" "veri_stop" "$seed" 512 "$CAL_MATH" "veri_stop" ""
done
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_nodepth" "--ablate-no-depth-stop"
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_nowidth" "--ablate-no-width-realloc"
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_norescue" "--ablate-no-truncation-rescue"
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_nocomp" "--ablate-no-slot-compaction"

# Stage 3: Full Official GSM8K (test, 1319 items, max_tokens=512)
for method in greedy deer sc8 esc deepconf veri_stop; do
  cal_arg=""
  if [[ "$method" == "deer" || "$method" == "deepconf" || "$method" == "veri_stop" ]]; then
    cal_arg="$CAL_GSM8K"
  fi
  run_eval_sharded "gsm8k" "test" "$method" 0 512 "$cal_arg" "$method" ""
done

# Stage 4: Full Official ARC-Challenge (test, 1172 items, max_tokens=384)
for method in greedy deer sc8 esc deepconf veri_stop; do
  cal_arg=""
  if [[ "$method" == "deer" || "$method" == "deepconf" || "$method" == "veri_stop" ]]; then
    cal_arg="$CAL_ARC"
  fi
  run_eval_sharded "arc_c" "test" "$method" 0 384 "$cal_arg" "$method" ""
done

# Stage 5: Paired comparisons vs SC@8 and gate-check
SC8_MATH="$OUT/${MODEL_TAG}_math500_sc8_seed0"
for seed in 0 1 2; do
  "$PY" -m tts_budget.cli compare \
    --run-dir "$OUT/${MODEL_TAG}_math500_veri_stop_seed${seed}" \
    --baseline-dir "$SC8_MATH"
done
for name in veri_stop_nodepth veri_stop_nowidth veri_stop_norescue veri_stop_nocomp; do
  "$PY" -m tts_budget.cli compare \
    --run-dir "$OUT/${MODEL_TAG}_math500_${name}_seed0" \
    --baseline-dir "$SC8_MATH"
done
"$PY" -m tts_budget.cli compare \
  --run-dir "$OUT/${MODEL_TAG}_gsm8k_veri_stop_seed0" \
  --baseline-dir "$OUT/${MODEL_TAG}_gsm8k_sc8_seed0"
"$PY" -m tts_budget.cli compare \
  --run-dir "$OUT/${MODEL_TAG}_arc_c_veri_stop_seed0" \
  --baseline-dir "$OUT/${MODEL_TAG}_arc_c_sc8_seed0"

set +e
"$PY" -m tts_budget.cli gate-check --run-dir "$OUT/${MODEL_TAG}_math500_veri_stop_seed0" --n-min 500 > "$OUT/gate_check_math500.json" 2>&1
GATE_RC=$?
set -e
echo "[GATE] math500 gate-check rc=$GATE_RC (saved to $OUT/gate_check_math500.json)"
cat "$OUT/gate_check_math500.json"

echo "[DONE] Full official 8-NPU benchmark complete for ${MODEL_TAG} (${DTYPE}) -> ${OUT}"
