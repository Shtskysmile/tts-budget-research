#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

PY="/usr/local/python3.11.10/bin/python3"
MODEL="/root/work/models/Qwen2.5-7B-Instruct"
MODEL_TAG="Qwen2.5-7B-Instruct"
DTYPE="float32"
OUT="$REPO_ROOT/outputs/full_qwen7b"
CAL_DIR="$OUT/calibration"
LOG_DIR="$OUT/logs"
SHARDS_ROOT="$OUT/shards"
NUM_SHARDS=8

mkdir -p "$OUT" "$CAL_DIR" "$LOG_DIR" "$SHARDS_ROOT"

CAL_MATH="$CAL_DIR/calibration_math500.json"
if [ ! -f "$CAL_MATH" ]; then
  echo "[ERROR] Missing existing MATH-500 calibration: $CAL_MATH" >&2
  exit 1
fi
echo "[CAL] Reusing existing MATH-500 calibration: $CAL_MATH"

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

# P0 Rescue & Ablations Suite on MATH-500 (test, 500 items, max_tokens=512)
# 1. Complete 3-seed Qwen N=500
run_eval_sharded "math500" "test" "veri_stop" 2 512 "$CAL_MATH" "veri_stop" ""
# 2. VeriStop without truncation rescue
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_norescue" "--ablate-no-truncation-rescue"
# 3. SC@8 with fair post-budget truncation rescue
run_eval_sharded "math500" "test" "sc8" 0 512 "" "sc8_rescue" "--enable-truncation-rescue"
# 4. ESC with fair post-budget truncation rescue
run_eval_sharded "math500" "test" "esc" 0 512 "" "esc_rescue" "--enable-truncation-rescue"
# 5. VeriStop without depth stop
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_nodepth" "--ablate-no-depth-stop"
# 6. VeriStop without width reallocation
run_eval_sharded "math500" "test" "veri_stop" 0 512 "$CAL_MATH" "veri_stop_nowidth" "--ablate-no-width-realloc"

# Paired comparisons vs sc8 and sc8_rescue
SC8_MATH="$OUT/${MODEL_TAG}_math500_sc8_seed0"
SC8_RESCUE_MATH="$OUT/${MODEL_TAG}_math500_sc8_rescue_seed0"
VS0_MATH="$OUT/${MODEL_TAG}_math500_veri_stop_seed0"
VS_NORESCUE_MATH="$OUT/${MODEL_TAG}_math500_veri_stop_norescue_seed0"

if [ -d "$SC8_MATH" ]; then
  for dir in "$VS0_MATH" "$VS_NORESCUE_MATH"; do
    if [ -d "$dir" ]; then
      "$PY" -m tts_budget.cli compare --run-dir "$dir" --baseline-dir "$SC8_MATH"
    fi
  done
else
  echo "[WARN] Baseline dir not found, skipping compare vs sc8: $SC8_MATH" >&2
fi

if [ -d "$SC8_RESCUE_MATH" ]; then
  for dir in "$VS0_MATH" "$VS_NORESCUE_MATH"; do
    if [ -d "$dir" ]; then
      "$PY" -m tts_budget.cli compare --run-dir "$dir" --baseline-dir "$SC8_RESCUE_MATH"
    fi
  done
fi

echo "[DONE] P0 rescue & ablations complete for ${MODEL_TAG} (${DTYPE}) -> ${OUT}"
