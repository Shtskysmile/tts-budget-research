#!/usr/bin/env bash
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
PY=/usr/local/python3.11.10/bin/python3
MODELS=("/root/work/models/Qwen2.5-7B-Instruct" "/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct" "/root/work/tiankuan/shtskysmile/models/Qwen2.5-7B")
METHODS=(greedy sc8 agree_only esc cisc deepconf deer dynasor tale_ep veri_stop entropy_fork spec_compress);DATASETS=(math500 gsm8k arc_c);OUT="$REPO_ROOT/outputs/full_main";mkdir -p "$OUT"
"$PY" -m tts_budget.cli gate-check --run-dir "$REPO_ROOT/outputs/poc_race_math200/Qwen2.5-7B-Instruct_veri_stop_seed0" --n-min 200
JOBS=()
for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for seed in 0 1 2; do
      for method in "${METHODS[@]}"; do
        JOBS+=("${model}|${dataset}|${seed}|${method}|0")
        if [[ "$method" == "veri_stop" ]]; then
          JOBS+=("${model}|${dataset}|${seed}|veri_stop|1")
        fi
      done
    done
  done
done

FAIL=0; PIDS=()
run_npu() {
  local dev="$1"
  export ASCEND_RT_VISIBLE_DEVICES="$dev"
  local idx
  for (( idx=0; idx<${#JOBS[@]}; idx++ )); do
    if (( idx % 8 != dev )); then
      continue
    fi
    IFS='|' read -r model dataset seed method nocomp <<< "${JOBS[$idx]}"
    local cal="$REPO_ROOT/outputs/calibration/$(basename "$model")_${dataset}.json"
    if [[ ! -f "$cal" ]]; then
      echo "missing calibration: $cal" >&2
      return 1
    fi
    local suffix=""
    local extra_args=()
    if [[ "$nocomp" == "1" ]]; then
      suffix="_nocomp"
      extra_args+=(--ablate-no-slot-compaction)
    fi
    "$PY" -m tts_budget.cli eval \
      --dataset "$dataset" \
      --split test \
      --method "$method" \
      --model "$model" \
      --seed "$seed" \
      --calibration "$cal" \
      "${extra_args[@]}" \
      --output "$OUT/$(basename "$model")_${dataset}_${method}${suffix}_seed${seed}" || return 1
  done
}
for dev in 0 1 2 3 4 5 6 7; do run_npu "$dev" & PIDS+=("$!"); done
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
(( FAIL == 0 )) || exit 1
