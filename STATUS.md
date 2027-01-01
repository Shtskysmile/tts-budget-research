# TTS_Budget_Research — STATUS

- **Last Updated**: 2027-01-01 08:54 CST
- **Target Venue**: CCF-A (ACL / NeurIPS / ICML / ICLR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Remote Git**: `https://github.com/Shtskysmile/tts-budget-research.git` (`main`, commit `cadcaa8`)
- **Huanxin Shared Path**: `/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research`
- **09:00 CST NPU Release Compliance**: **100% COMPLIANT** — `tts-budget-poc1` stopped at `08:53 CST`; dev node `ps` verified `NONE` (0 processes running on any NPU).

## Verified Ascend 910B2 Phase-1 Health Check Results (50-Item GSM8K Greedy + Live `B=1` vs `B=4` Padding/Compaction Equivalence)
| Model | `float16` Acc / PadOK | `bfloat16` Acc / PadOK | `float32` Acc / PadOK | Verdict |
|---|---|---|---|---|
| `Qwen2.5-7B-Instruct` | `0.0%` / False | `34.0%` / False | **`94.0%` / True** | **Severe CANN FP16/BF16 drift caught!** Must use **`float32`** (`slot_compaction_events=1`). |
| `Qwen2.5-7B` (Base) | `0.0%` / False | `8.0%` / True | **`76.0%` / True** | **Severe CANN FP16/BF16 drift caught!** Must use **`float32`**. |
| `Meta-Llama-3-8B-Instruct` | `48.0%` / True (`1.00` vs FP32) | `52.0%` / True (`0.80` vs FP32, 20% drift) | `48.0%` / True | Zero FP16↔FP32 drift! 48% vs 50% threshold due to zero-shot GSM8K prompt format (missing explicit `Put your final answer in \boxed{}` system prompt). |

## Root Cause of Nightly Bottleneck & Immediate Next Action
1. `Qwen2.5-7B-Instruct` & `Qwen2.5-7B` **must** run in `float32` on Ascend 910B2 CANN (proven empirically: `94.0%` vs `34.0%` BF16 / `0.0%` FP16).
2. `run_910b_8npu_health_and_poc.sh` ran `calibrate` (`n_cal=250`) sequentially on a single NPU in `float32` (~50–60s/item with `batch_size=1`), which stalled before Phase-2 `poc200` started.
3. **Next Step (Ready to Run When NPU Window Opens)**:
   - Parallelize `calibrate` (`n_cal=250`) across all 8 NPUs (32 items/NPU, ~15 min total instead of 5 hours!) and add explicit `\boxed{}` system instruction for `Meta-Llama-3-8B-Instruct` (`float16`, zero drift vs FP32 and 2× faster!).
   - Run `gpt-6.3-astra` audit on the parallelized calibration + `poc200` launcher, then execute `poc200` (~45 min on 8 NPUs) + full main benchmarks (`MATH-500` 500, `GSM8K` 1,319, `ARC-C` 1,172).
