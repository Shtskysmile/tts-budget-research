# Best-Paper Writing Report (`paper/main.tex`)

- **Route**: Method Paper (L1, Dual-Axis Optimal Stopping for Test-Time Scaling)
- **Core Claim**: `VERI-STOP` advances the accuracy--token Pareto frontier on official MATH-500 (+8.60 pp over `SC@8` with 31.5% fewer tokens on Qwen2.5-7B-Instruct; -10.8% tokens across three seeds on Meta-Llama-3-8B-Instruct) because it coordinates conformal depth stopping, progressive width reallocation ($2 \rightarrow 4 \rightarrow 8$), and budget-boundary truncation rescue in one training-free framework.
- **Tension Type**: Tradeoff / Cost-Accuracy Tension ("Uniform test-time compute treats easy and hard problems alike.")
- **Insight**: Easy problems need early exit along both depth and width, while hard problems need their truncated reasoning rescued.
- **Closest Work**: `ESC` (Li et al., ICLR 2024; width-only early stopping) and `DeepConf` (Fu et al., 2025; online confidence filtering without truncation rescue or finite-sample stopping bounds).
- **Headline Numbers**: `+8.60 pp` ($p = 9.05 \times 10^{-9}$), `-31.5%` tokens on Qwen2.5-7B-Instruct; `-10.8%` tokens (3-seed) on Meta-Llama-3-8B-Instruct.

## Checker Verification Summary
- **`bestpaper-writing/scripts/check_draft.py`**: **0 errors**, 3 minor corpus-percentile notes (benchmark/model names contain digits).
- **`bestpaper-writing/scripts/check_figures.py`**: **0 errors, 0 warnings, 0 notes** (Figure 1 placed on Page 1 and referenced in Introduction; all captions open with crisp `<20`-word takeaway sentences).
- **`paper-fine-revision/scripts/audit_tex.py`**: Abstract **193 words** (3 paren pairs), **0 AI filler words**, **0 em-dashes**, **0 forbidden terms**, mean sentence length **20.8 words** (squarely inside award-paper 20–24w band).
- **`pdflatex`**: **0 errors, 0 warnings, 0 Overfull `\hbox`** (9 pages including Appendix A).
- **Notes Deliberately Kept in Limitations (Excluded from Abstract/Intro)**: Single-benchmark scope (`MATH-500`), decoupling `SC@8/ESC + Rescue` and `w/o Rescue`, arithmetic-error dominance on Llama-3-8B, and $Q>1$ continuous-batching throughput measurement.
