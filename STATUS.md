# TTS_Budget_Research — STATUS

- **Last Updated**: 2027-01-02 09:05 CST
- **Target Venue**: CCF-A (ACL ARR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Remote Git**: `https://github.com/Shtskysmile/tts-budget-research.git` (`main`)
- **NPU Status**: **ALL NPUs RELEASED BEFORE 09:00 CST** (`qwen3-mfu-a2` and `qwen3-mfu-a3` stopped & deleted at `08:49 CST`).

## Completed Deliverables
1. **Official Full `MATH-500` (`N=500`) Evaluation (Archived in `outputs_huanxin/` & `docs/final_metrics_summary.json`)**:
   - `Qwen2.5-7B-Instruct` (FP32): **`VERI-STOP` 61.00%** (2-seed mean `60.60% ± 0.40%`) @ `2,366.6 tok` — beats `SC@8` by **`+8.60 pp`** ($p=9.05\times 10^{-9}$, `-31.5%` tok), `CISC` (`+8.20 pp`), `DeepConf` (`+8.80 pp`, `-16.8%` tok), `ESC` (`+7.60 pp`). Paired premature-exit error `1.40%`.
   - `Meta-Llama-3-8B-Instruct` (FP16): **`VERI-STOP` 3-seed mean 32.13% ± 0.52%** (`seed0` `32.60%` @ `1,811.7 tok`) — beats `SC@8`/`CISC` by `+2.40 pp` & `-10.2%` tok (`-10.8%` multi-seed). Paired premature-exit error `4.40%`.
   - Controlled `N=200` Ablations (`Qwen2.5-7B-Instruct`): `Full` `60.50%` (`2,413 tok`), `w/o Depth` `61.00%` (`2,517 tok`), `w/o Prog. Width` `60.00%` (`3,389 tok`), `w/o Slot Compact.` `60.50%` (`2,392 tok`).
2. **Figures (`paper/figures/fig{1..4}.{pdf,png}`)**: 4 publication vector figures generated & visually inspected.
3. **ACL Paper & Dual Review Loop**:
   - `paper/main.tex` + `paper/main.pdf` (9 pages w/ Appendix A, **0 errors, 0 warnings, 0 Overfull**, `audit_tex.py`: 0 AI fillers / 0 forbidden terms) + `paper/main_zh.md`.
   - Completed isolated Mode A cold-start blind review (`paper/review_1.md`) + `gpt-6.3-astra` formula-to-code audit; applied all math/formula/consistency/appendix fixes and wrote `paper/revision_handoff.md` with the exact next-window compute checklist (`SC@8+Rescue`, `w/o Rescue`, `GSM8K`, `ARC-C`, `Q>1` throughput).
