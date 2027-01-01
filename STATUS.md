# TTS_Budget_Research — STATUS

- **Last Updated**: 2027-01-01 09:57 CST
- **Target Venue**: CCF-A (ACL / NeurIPS / ICML / ICLR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Remote Git**: `https://github.com/Shtskysmile/tts-budget-research.git` (`main`, commit `88439cb`)
- **Huanxin Shared Path**: `/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research`
- **Huanxin Job Naming Convention**: All future 8-NPU jobs MUST use `qwen3-mfu-a*` prefix (e.g., `qwen3-mfu-a1`, `qwen3-mfu-a2`).

## Verified Completed Milestones
1. **Phase-1 Ascend 910B2 3-Model Precision Health Check (COMPLETE)**:
   - `Qwen2.5-7B-Instruct`: `float16` 0.0% / `bfloat16` 34.0% / **`float32` 94.0% (`padding_ok=True, slot_compaction_events=1`)** -> locked to `float32`.
   - `Qwen2.5-7B` (Base): `float16` 0.0% / `bfloat16` 8.0% / **`float32` 76.0% (`padding_ok=True`)**.
   - `Meta-Llama-3-8B-Instruct`: `float16` 48.0% (`1.00` zero-drift vs `float32` 48.0%, `padding_ok=True`) -> added explicit `\boxed{}` math system prompt (`engine.py`) and locked to `float16`.
2. **`gpt-6.3-astra` Pre-Compute Audit**: **GO** (`88439cb`) — exact Conformal Risk Control `(bad+1)/(n+1) <= delta`, tie-group atomicity, unconditional `None` fail-closed sentinel, runtime-matched `VERI_SUFFIX` & `DEER_SUFFIX` probe calibration, `schema_version=2` resume/merge provenance, **37/37 unit tests PASS** on Huanxin Ascend Python (`3.11.10`).
3. **Cleanup**: Stopped `tts-budget-poc1` before 09:00 CST and deleted its task record cleanly.

## Active 8-NPU Compute
- **`tts-budget-poc2`**: **`运行中`** (submitted `2027-01-01 09:56:44 CST`, `1×8 Ascend 910B2`, `160 CPU`, `1280 GB RAM`, `自主生态-昇腾适配-yy`, cmd: `/usr/bin/env bash /root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/scripts/run_910b_8npu_poc200_fast.sh`, output: `outputs/poc_race_math200_v2/`).
  - Stage A (~15 min): 8-NPU sharded zero-leakage CRC calibration (`n_cal=250`, 31–32 items/NPU, `float32`, `max_tokens=512`) + `merge-calibration`.
  - Stage B (~45–60 min): 8-NPU `poc200` MATH-500 race across 12 methods + `veri_stop_nocomp` ablation.
  - Stage C: Paired `compare` vs `sc8` + fail-closed `gate-check` + `poc_summary.md`.
- Next check: 5-minute startup health check (`~10:02 CST`).
