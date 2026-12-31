#!/usr/bin/env bash
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
PY=/usr/local/python3.11.10/bin/python3
OUT="$REPO_ROOT/outputs/poc_race_math200"
MODELS=("/root/work/models/Qwen2.5-7B-Instruct" "/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct" "/root/work/tiankuan/shtskysmile/models/Qwen2.5-7B")
HC_DIRS=("$REPO_ROOT/outputs/health_check/qwen7b" "$REPO_ROOT/outputs/health_check/llama8b" "$REPO_ROOT/outputs/health_check/qwen7b_base")
mkdir -p "$OUT" "${HC_DIRS[@]}"
PIDS=(); FAIL=0
for i in 0 1 2; do (export ASCEND_RT_VISIBLE_DEVICES="$i"; "$PY" -m tts_budget.cli health-check --model "${MODELS[$i]}" --dtypes float16,bfloat16,float32 --limit 50 --output-dir "${HC_DIRS[$i]}" > "$OUT/health_npu$i.json" 2>&1) & PIDS+=("$!"); done
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
(( FAIL == 0 )) || exit 1
DTYPE="$("$PY" -c "import json; d=json.load(open('$REPO_ROOT/outputs/health_check/qwen7b/health_report.json')); print(d.get('recommended_dtype') or 'bfloat16')")"
echo "[INFO] Selected dtype from health check: $DTYPE"
for model in "${MODELS[@]}"; do for dataset in math500 gsm8k arc_c; do caldir="$REPO_ROOT/outputs/calibration"; mkdir -p "$caldir"; "$PY" -m tts_budget.cli calibrate --dtype "$DTYPE" --dataset "$dataset" --model "$model" --n-cal 250 --output "$caldir/$(basename "$model")_${dataset}.json"; done; done
cp "$REPO_ROOT/outputs/calibration/Qwen2.5-7B-Instruct_math500.json" "$OUT/calibration.json"
run_worker(){ local dev="$1";shift; export ASCEND_RT_VISIBLE_DEVICES="$dev"; for method in "$@"; do "$PY" -m tts_budget.cli eval --dtype "$DTYPE" --dataset math500 --split poc200 --method "$method" --seed 0 --calibration "$OUT/calibration.json" --output "$OUT/Qwen2.5-7B-Instruct_${method}_seed0" || return 1; done; }
PIDS=(); run_worker 0 greedy agree_only & PIDS+=("$!"); run_worker 1 sc8 & PIDS+=("$!"); run_worker 2 esc cisc & PIDS+=("$!"); run_worker 3 deepconf & PIDS+=("$!"); run_worker 4 deer dynasor & PIDS+=("$!"); run_worker 5 tale_ep entropy_fork & PIDS+=("$!"); run_worker 6 spec_compress & PIDS+=("$!"); run_worker 7 veri_stop & PIDS+=("$!")
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
(( FAIL == 0 )) || exit 1
"$PY" -m tts_budget.cli eval --dtype "$DTYPE" --dataset math500 --split poc200 --method veri_stop --seed 0 --calibration "$OUT/calibration.json" --ablate-no-slot-compaction --output "$OUT/Qwen2.5-7B-Instruct_veri_stop_nocomp_seed0"
"$PY" -m tts_budget.cli compare --run-dir "$OUT/Qwen2.5-7B-Instruct_veri_stop_seed0" --baseline-dir "$OUT/Qwen2.5-7B-Instruct_sc8_seed0" --output "$OUT/compare"
"$PY" -m tts_budget.cli gate-check --run-dir "$OUT/Qwen2.5-7B-Instruct_veri_stop_seed0" --n-min 200
