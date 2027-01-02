#!/usr/bin/env bash
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/add-ons:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
export PYTHONPATH="$REPO/src:$REPO:${PYTHONPATH:-}"
PY=""
for cand in "$(which python3 2>/dev/null || true)" "/usr/local/python3.11.10/bin/python3" "/usr/local/python3.12.16/bin/python3" "/usr/local/bin/python3"; do
  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import torch, torch_npu; from vllm import LLM, SamplingParams" >/dev/null 2>&1; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then echo "No compatible Python with torch, torch_npu, and vLLM found" >&2; exit 1; fi
for f in data/math500_test.jsonl data/math_cal_250.jsonl data/gsm8k_test.jsonl data/arc_c_test.jsonl; do
  [ -f "$REPO/$f" ] || { echo "Missing required input: $REPO/$f" >&2; exit 1; }
done
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
OUT="$REPO/outputs/vllm_8npu_${RUN_TAG}"; mkdir "$OUT"
ln -sfn "$(basename "$OUT")" "$REPO/outputs/vllm_8npu_latest"
QWEN3_CALIB="$OUT/qwen3_8b_math_calib_${RUN_TAG}.json"
QWEN3_CAL_READY="$OUT/.qwen3_cal_ready_${RUN_TAG}"
QWEN3_CAL_FAILED="$OUT/.qwen3_cal_failed_${RUN_TAG}"
METHODS=(greedy sc8 sc8_rescue esc esc_rescue veri_stop_no_rescue veri_stop)
run_eval() {
  local dev="$1" model="$2" task="$3" data="$4" max_tokens="$5" chunk="$6" shard="$7" shards="$8" cal="$9" calib="${10}"; shift 10
  local methods=("$@")
  local job_out="$OUT/${model##*/}_${task}_L${max_tokens}_s${shard}of${shards}"
  mkdir -p "$job_out"
  local extra=()
  if [ -n "$cal" ]; then extra+=(--cal_data_path "$REPO/$cal"); fi
  if [ -n "$calib" ]; then extra+=(--calib_json "$calib"); fi
  ASCEND_RT_VISIBLE_DEVICES="$dev" "$PY" "$REPO/scripts/run_vllm_eval.py" \
    --model_path "$model" --task "$task" --data_path "$REPO/$data" --out_dir "$job_out" \
    --methods "${methods[@]}" --num_paths 8 --max_new_tokens "$max_tokens" --chunk_tokens "$chunk" \
    --dtype bfloat16 --tp_size 1 --gpu_mem_util 0.88 --shard_idx "$shard" --num_shards "$shards" \
    "${extra[@]}"
}
PIDS=()
cal_shared() {
  ASCEND_RT_VISIBLE_DEVICES=0 "$PY" "$REPO/scripts/run_vllm_eval.py" --model_path /root/work/models/Qwen3-8B --task math500 --data_path "$REPO/data/math500_test.jsonl" --cal_data_path "$REPO/data/math_cal_250.jsonl" --calib_json "$QWEN3_CALIB" --calibrate_only --out_dir "$OUT" --max_new_tokens 4096 --chunk_tokens 256 --dtype bfloat16 --tp_size 1 --gpu_mem_util 0.88
}
lane0() { cal_shared || { touch "$QWEN3_CAL_FAILED"; return 1; }; touch "$QWEN3_CAL_READY"; run_eval 0 /root/work/models/Qwen3-8B math500 data/math500_test.jsonl 4096 256 0 4 "" "$QWEN3_CALIB" "${METHODS[@]}"; }
wait_shared_cal() { while [ ! -f "$QWEN3_CAL_READY" ]; do [ -f "$QWEN3_CAL_FAILED" ] && return 1; sleep 2; done; }
lane1() { wait_shared_cal; run_eval 1 /root/work/models/Qwen3-8B math500 data/math500_test.jsonl 4096 256 1 4 "" "$QWEN3_CALIB" "${METHODS[@]}"; }
lane2() { wait_shared_cal; run_eval 2 /root/work/models/Qwen3-8B math500 data/math500_test.jsonl 4096 256 2 4 "" "$QWEN3_CALIB" "${METHODS[@]}"; }
lane3() { wait_shared_cal; run_eval 3 /root/work/models/Qwen3-8B math500 data/math500_test.jsonl 4096 256 3 4 "" "$QWEN3_CALIB" "${METHODS[@]}"; }
lane4() {
  run_eval 4 /root/work/models/Qwen2.5-7B-Instruct math500 data/math500_test.jsonl 512 64 0 1 data/math_cal_250.jsonl "$OUT/qwen25_7b_math512_calib.json" "${METHODS[@]}"
  run_eval 4 /root/work/models/Qwen2.5-7B-Instruct math500 data/math500_test.jsonl 1024 64 0 1 data/math_cal_250.jsonl "$OUT/qwen25_7b_math1024_calib.json" "${METHODS[@]}"
}
lane5() {
  run_eval 5 /root/work/models/Qwen2.5-7B-Instruct gsm8k data/gsm8k_test.jsonl 512 64 0 1 "" "" "${METHODS[@]}"
  run_eval 5 /root/work/models/Qwen2.5-7B-Instruct arc_c data/arc_c_test.jsonl 512 64 0 1 "" "" "${METHODS[@]}"
}
lane6() {
  local model=/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct
  run_eval 6 "$model" math500 data/math500_test.jsonl 512 64 0 1 data/math_cal_250.jsonl "$OUT/llama3_8b_math512_calib.json" "${METHODS[@]}"
  run_eval 6 "$model" math500 data/math500_test.jsonl 1024 64 0 1 data/math_cal_250.jsonl "$OUT/llama3_8b_math1024_calib.json" "${METHODS[@]}"
  run_eval 6 "$model" gsm8k data/gsm8k_test.jsonl 512 64 0 1 "" "" "${METHODS[@]}"
  run_eval 6 "$model" arc_c data/arc_c_test.jsonl 512 64 0 1 "" "" "${METHODS[@]}"
}
lane7() { run_eval 7 /root/work/models/Qwen3-4B math500 data/math500_test.jsonl 4096 256 0 1 data/math_cal_250.jsonl "$OUT/qwen3_4b_math_calib.json" "${METHODS[@]}"; }
lane0 & PIDS+=("$!"); lane1 & PIDS+=("$!"); lane2 & PIDS+=("$!"); lane3 & PIDS+=("$!")
lane4 & PIDS+=("$!"); lane5 & PIDS+=("$!"); lane6 & PIDS+=("$!"); lane7 & PIDS+=("$!")
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
[ "$FAIL" -eq 0 ] || exit 1
"$PY" - "$OUT" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
expected=[]
for shard in range(4):
    expected.append((f"Qwen3-8B_math500_L4096_s{shard}of4", f"vllm_summary_shard{shard}of4.json"))
for model, task, budgets in [
    ("Qwen2.5-7B-Instruct", "math500", (512, 1024)),
    ("Qwen2.5-7B-Instruct", "gsm8k", (512,)),
    ("Qwen2.5-7B-Instruct", "arc_c", (512,)),
    ("Meta-Llama-3-8B-Instruct", "math500", (512, 1024)),
    ("Meta-Llama-3-8B-Instruct", "gsm8k", (512,)),
    ("Meta-Llama-3-8B-Instruct", "arc_c", (512,)),
    ("Qwen3-4B", "math500", (4096,)),
]:
    for budget in budgets:
        expected.append((f"{model}_{task}_L{budget}_s0of1", "vllm_summary.json"))
summaries=[]
for dirname, filename in expected:
    path=root/dirname/filename
    if not path.is_file():
        raise SystemExit(f"missing expected summary: {path}")
    try:
        data=json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"malformed expected summary {path}: {exc}")
    if not isinstance(data,dict) or not isinstance(data.get("methods"),dict):
        raise SystemExit(f"invalid summary schema: {path}")
    required={"greedy","sc8","sc8_rescue","esc","esc_rescue","veri_stop_no_rescue","veri_stop","matched_pool_replay"}
    missing=required-set(data["methods"])
    if missing:
        raise SystemExit(f"summary missing methods {sorted(missing)}: {path}")
    summaries.append(data)
groups={}
for summary in summaries:
    key=(summary.get("model_path"),summary.get("task"),summary.get("max_new_tokens"))
    groups.setdefault(key,[]).append(summary)
def merge(rows):
    count=sum(int(r.get("num_queries",0)) for r in rows)
    total_traces=sum(int(r.get("total_traces",0)) for r in rows)
    correct=sum(int(r.get("correct_count",0)) for r in rows)
    truncated=sum(int(r.get("truncated_traces",0)) for r in rows)
    rescued=sum(int(r.get("rescued_traces",0)) for r in rows)
    total_tokens=sum(int(r.get("total_tokens",0)) for r in rows)
    total_rounds=sum(int(r.get("total_rounds",0)) for r in rows)
    depth=sum(int(r.get("depth_stopped_count",0)) for r in rows)
    width=sum(int(r.get("width_exited_count",0)) for r in rows)
    has_timing=all(r.get("total_wall_sec") is not None for r in rows)
    start_ts_vals=[float(r["start_ts"]) for r in rows if r.get("start_ts") is not None]
    end_ts_vals=[float(r["end_ts"]) for r in rows if r.get("end_ts") is not None]
    if not has_timing:
        makespan=None; device_wall=None; sec_per_query=None; qps=None
    else:
        device_wall=sum(float(r.get("total_wall_sec",0)) for r in rows)
        if start_ts_vals and end_ts_vals:
            makespan=max(end_ts_vals)-min(start_ts_vals)
        else:
            makespan=max((float(r.get("total_wall_sec",0)) for r in rows),default=0.0)
        sec_per_query=makespan/max(count,1)
        qps=count/makespan if makespan>0 else 0.0
    out={"num_queries":count,"accuracy_pct":100*correct/max(count,1),
        "avg_tokens":total_tokens/max(count,1),"avg_rounds":total_rounds/max(count,1),
        "max_rounds":max((int(r.get("max_rounds",0)) for r in rows),default=0),
        "total_wall_sec":makespan,"makespan_wall_sec":makespan,"device_wall_sec":device_wall,
        "sec_per_query":sec_per_query,"qps":qps,
        "total_traces":total_traces,"truncated_traces":truncated,"rescued_traces":rescued,
        "correct_count":correct,"total_tokens":total_tokens,"total_rounds":total_rounds,
        "depth_stopped_count":depth,"width_exited_count":width,
        "truncation_rate_pct":100*truncated/max(total_traces,1),
        "rescue_rate_pct":100*rescued/max(total_traces,1),
        "depth_stop_rate_pct":100*depth/max(count,1),"width_exit_rate_pct":100*width/max(count,1)}
    if has_timing and start_ts_vals and end_ts_vals:
        out["start_ts"]=min(start_ts_vals); out["end_ts"]=max(end_ts_vals)
    return out
aggregates=[]
for (model,task,max_tokens), shard_summaries in groups.items():
    methods={}
    names=sorted({name for item in shard_summaries for name in item["methods"] if name!="matched_pool_replay"})
    for name in names:
        methods[name]=merge([item["methods"][name] for item in shard_summaries if name in item["methods"]])
    replay_names=sorted({
        name for item in shard_summaries
        for name, val in item["methods"].get("matched_pool_replay",{}).items()
        if isinstance(val, dict)
    })
    if replay_names:
        merged_replay={
            name:merge([item["methods"]["matched_pool_replay"][name] for item in shard_summaries if isinstance(item["methods"].get("matched_pool_replay",{}).get(name), dict)])
            for name in replay_names
        }
        shared_pool_walls=[float(item["methods"]["matched_pool_replay"]["shared_pool_wall_sec"]) for item in shard_summaries if item["methods"].get("matched_pool_replay",{}).get("shared_pool_wall_sec") is not None]
        if shared_pool_walls:
            merged_replay["shared_pool_wall_sec"]=max(shared_pool_walls)
        methods["matched_pool_replay"]=merged_replay
    aggregates.append({"model_path":model,"task":task,"max_new_tokens":max_tokens,"methods":methods})
qwen=[x for x in aggregates if x["task"]=="math500" and x["max_new_tokens"]==4096 and str(x["model_path"]).endswith("Qwen3-8B")]
if len(qwen)!=1 or qwen[0]["methods"].get("greedy",{}).get("num_queries")!=500:
    raise SystemExit("Qwen3-8B MATH-500 shards did not merge into one 500-query record")
master={"summaries":summaries,"num_summary_files":len(summaries),"aggregates":aggregates,"qwen3_8b_math500":qwen[0]}
(root/"vllm_8npu_master_summary.json").write_text(json.dumps(master,indent=2)+"\n")
PY
