#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

PY="/usr/local/python3.11.10/bin/python3"
QWEN="/root/work/models/Qwen2.5-7B-Instruct"
LLAMA="/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct"
OUT="$REPO_ROOT/outputs/poc_race_math200_v2"
CAL_SHARDS="$OUT/cal_shards_v3"
CAL_QWEN="$OUT/calibration_qwen7b_fp32_v3.json"
CAL_LLAMA="$OUT/calibration_llama8b_fp16.json"
LOG_DIR="$OUT/logs_v2"

mkdir -p "$OUT" "$CAL_SHARDS" "$LOG_DIR"

if [ ! -f "$CAL_QWEN" ]; then
  echo "[STAGE A] Running 8-NPU sharded Qwen2.5-7B-Instruct FP32 v3 calibration..."
  CAL_PIDS=()
  for i in 0 1 2 3 4 5 6 7; do
    ( ASCEND_RT_VISIBLE_DEVICES="$i" "$PY" -m tts_budget.cli calibrate \
        --model "$QWEN" --dtype float32 --dataset math500 --n-cal 250 \
        --seed 42 --max-tokens 512 --num-shards 8 --shard-idx "$i" \
        --output "$CAL_SHARDS/shard_${i}.json" \
        > "$LOG_DIR/cal_qwen_v3_shard${i}.log" 2>&1 ) & CAL_PIDS+=($!)
  done
  CAL_FAIL=0
  for pid in "${CAL_PIDS[@]}"; do
    wait "$pid" || CAL_FAIL=1
  done
  if [ "$CAL_FAIL" -ne 0 ]; then
    echo "[ERROR] One or more Stage A v3 calibration shards failed"
    exit 1
  fi
  "$PY" -m tts_budget.cli merge-calibration \
    --shards "$CAL_SHARDS/shard_*.json" \
    --dataset math500 --model "$QWEN" --seed 42 \
    --output "$CAL_QWEN" > "$LOG_DIR/merge_cal_qwen_v3.log" 2>&1
fi

run_v2() {
  local dev="$1" name="$2" seed="$3" extra_flag="${4:-}"
  local out_dir="$OUT/Qwen2.5-7B-Instruct_${name}_seed${seed}"
  if [ -n "$extra_flag" ]; then
    ASCEND_RT_VISIBLE_DEVICES="$dev" "$PY" -m tts_budget.cli eval \
      --model "$QWEN" --dtype float32 --dataset math500 --split poc200 \
      --method veri_stop --seed "$seed" --max-tokens 512 --resume \
      --calibration "$CAL_QWEN" "$extra_flag" \
      --output "$out_dir" > "$LOG_DIR/${name}_seed${seed}.log" 2>&1
  else
    ASCEND_RT_VISIBLE_DEVICES="$dev" "$PY" -m tts_budget.cli eval \
      --model "$QWEN" --dtype float32 --dataset math500 --split poc200 \
      --method veri_stop --seed "$seed" --max-tokens 512 --resume \
      --calibration "$CAL_QWEN" \
      --output "$out_dir" > "$LOG_DIR/${name}_seed${seed}.log" 2>&1
  fi
}

echo "[STAGE V2] Launching VERI-STOP v2 + 4 ablations + 3 seeds + Llama-3-8B FP16 calibration across 8 NPUs..."
PIDS=()
( run_v2 0 "veri_stop_v2" 0 "" ) & PIDS+=($!)
( run_v2 1 "veri_stop_v2_nodepth" 0 "--ablate-no-depth-stop" ) & PIDS+=($!)
( run_v2 2 "veri_stop_v2_nowidth" 0 "--ablate-no-width-realloc" ) & PIDS+=($!)
( run_v2 3 "veri_stop_v2_noverify" 0 "--ablate-no-contrastive-verify" ) & PIDS+=($!)
( run_v2 4 "veri_stop_v2_nocomp" 0 "--ablate-no-slot-compaction" ) & PIDS+=($!)
( run_v2 5 "veri_stop_v2" 1 "" ) & PIDS+=($!)
( run_v2 6 "veri_stop_v2" 2 "" ) & PIDS+=($!)
( ASCEND_RT_VISIBLE_DEVICES=7 "$PY" -m tts_budget.cli calibrate \
    --model "$LLAMA" --dtype float16 --dataset math500 --n-cal 250 \
    --seed 42 --max-tokens 512 \
    --output "$CAL_LLAMA" > "$LOG_DIR/cal_llama8b_fp16.log" 2>&1 ) & PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if [ "$FAIL" -ne 0 ]; then
  echo "[ERROR] One or more V2 workers failed"
  exit 1
fi

SC8_DIR="$OUT/Qwen2.5-7B-Instruct_sc8_seed0"
if [ ! -f "$SC8_DIR/metrics.jsonl" ]; then
  echo "[ERROR] Missing SC@8 baseline metrics: $SC8_DIR/metrics.jsonl"
  exit 1
fi
for name in veri_stop_v2 veri_stop_v2_nodepth veri_stop_v2_nowidth veri_stop_v2_noverify veri_stop_v2_nocomp; do
  "$PY" -m tts_budget.cli compare \
    --run-dir "$OUT/Qwen2.5-7B-Instruct_${name}_seed0" \
    --baseline-dir "$SC8_DIR" \
    --output "$OUT/Qwen2.5-7B-Instruct_${name}_seed0/compare_vs_sc8.json"
done
"$PY" -m tts_budget.cli gate-check --run-dir "$OUT/Qwen2.5-7B-Instruct_veri_stop_v2_seed0" --n-min 200

echo "[DONE] VERI-STOP v2 + 4 ablations + 3 seeds + Llama-3-8B FP16 calibration completed."
