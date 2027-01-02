# Paper Revision Handoff (`TTS_Budget_Research` — `VERI-STOP`)

- **Updated**: 2027-01-02 09:05 CST
- **Paper Artifacts**:
  - LaTeX source: `paper/main.tex` (official ACL template `acl.sty` + `acl_natbib.bst`, 9 pages including Appendix A, **0 errors, 0 warnings, 0 Overfull `\hbox`**, `audit_tex.py`: 0 AI fillers, 0 em-dashes, 0 forbidden terms, Abstract 249 words)
  - Compiled PDF: `paper/main.pdf`
  - 1:1 Chinese draft: `paper/main_zh.md`
  - Figures (`paper/figures/`): `fig1_pareto.{pdf,png}`, `fig2_l1_l5_scaling.{pdf,png}`, `fig3_ablation_and_compaction.{pdf,png}`, `fig4_whitebox_calibration.{pdf,png}`
  - Cold-start blind review (Mode A, isolated PDF-only subagent): `paper/review_1.md` (`2.0 / 5.0` initial cold score)

---

## 1. Completed Auto-Pass Fixes (Applied Immediately After Mode A + Formula-Code Audit)

| Issue Source | Fix Applied in `paper/main.tex` & `paper/figures/` | Status |
|---|---|---|
| **Mode A W3 + Astra Audit** (Theorem 1 scope & monotonicity) | Explicitly stated **at most one depth probe per trace** (matching `probe_counts.get(gslot, 0) >= 1` in `methods.py`, ensuring strict monotonicity in $\lambda_d$); narrowed Theorem 1 strictly to the calibrated primary-trace depth gate and Wave-1 ($k_0=2$) width gate, while transparently noting Wave-2 heuristic threshold reuse and reporting empirical query-level paired rates (`1.40%` Qwen2.5-7B, `4.40%` Llama-3-8B). | **Fixed** |
| **Mode A W3 + Astra Audit** (Theorem 2 independence & attention FLOPs) | Replaced false independence factorization with the exact covariance identity $\mathbb{E}[\kappa]\mathbb{E}[\bar{\sigma}] + \operatorname{Cov}(\kappa, \bar{\sigma}) + \mathbb{E}[C_{\text{aux}}]$; separated linear FFN/projection FLOPs $\sum_j (\sigma_j + O(\Delta))$ from quadratic attention FLOPs $\sum_j O(\sigma_j^2)$. | **Fixed** |
| **Astra Formula Audit** (Eq. 1 voting weight & Rescue KV prefill) | Corrected Eq. (1) from arithmetic mean to geometric-mean top-1 probability $\tilde{p}(\tau^{(j)})$ (matching `methods.py:53-55`); corrected Truncation Rescue description to state full prefix prefill + 16-token greedy extraction probe. | **Fixed** |
| **Mode A W4 & W5** (Chart axis, label consistency, `Agree-Only`, Slot Compaction honesty) | Changed Fig. 1 x-axis from `(← lower is faster)` to `(← lower token cost)`; reconciled Sec. 4.3 (`86.0%`/`76.7%` total width-exit) vs. Fig. 4(a) (`Depth-Stopped (any W)` + `Width-Exited Only` mutually exclusive partition); aligned seed-0 (`-10.2%`) vs. multi-seed (`-10.8%`) on Llama-3-8B; explicitly defined `Agree-Only`; honestly reported `w/o Slot Compaction` `72.0` vs. `72.9 s/q` at $Q=1$. | **Fixed** |
| **Mode A Reproducibility** (Missing hyperparameters & thresholds) | Added **Appendix A** with exact unified system prompt, exact held-out calibrated thresholds $(\hat{\lambda}_d, \hat{\lambda}_w, \lambda_{\text{DEER}}, s_{\text{DeepConf}})$, `ECE`, `Brier`, `AUROC`, `n_cal=250`, `overlap=0`, and top-$k$ (`k=20`, `W=64`) details. | **Fixed** |

---

## 2. Remaining Compute-Dependent P0/P1 Items (For Next NPU Compute Window)

Because the 09:00 CST NPU release deadline was strictly honored (all 16 NPUs released and `qwen3-mfu-a2` / `qwen3-mfu-a3` deleted by 08:49 CST), the following **compute-only** experiments remain to lift the paper from Borderline/Resubmit (`2.0`) to Main Conference Accept (`3.5–4.0`):

1. **[P0 — Decouple Truncation Rescue Confound]** (Code flag `--ablate-no-truncation-rescue` is ALREADY implemented and tested in `fde2703`):
   - Run `VERI-STOP w/o Truncation Rescue` (`--ablate-no-truncation-rescue`) on official `MATH-500` (`N=500`), PLUS fair post-budget rescue baselines `SC@8 + Rescue` and `ESC + Rescue`, and at least one larger token cap (`L_max = 2048`) to cleanly isolate dual-axis stopping gains from post-budget extraction.
2. **[P0 — Multi-Benchmark Coverage]** (Calibrations for `gsm8k` and `arc_c` are ALREADY completed on Huanxin for both Qwen2.5-7B and Llama-3-8B!):
   - Resume `scripts/run_910b_8npu_full_llama8b.sh` and `scripts/run_910b_8npu_full_qwen7b.sh` (both support `--resume` and `is_merged_complete`!) to finish `Qwen2.5-7B` `veri_stop` seed 2 + 4 `N=500` ablations, plus full `GSM8K` (`1,319`) and `ARC-Challenge` (`1,172`).
3. **[P1 — Continuous-Batching ($Q > 1$) Throughput Benchmark]**:
   - Measure actual end-to-end throughput (`queries/min` & `tok/s`) at $Q \in \{4, 8, 16\}$ to empirically verify the wall-clock benefit of token reduction and dynamic slot compaction.

---

## 3. Hard Red Lines (Locked)
- Never include legacy prototypes (`V1/V2`, `ENTROPY-FORK`, `SPEC-COMPRESS`) or internal jargon (`poc200`, `stop-loss`, `zero-leakage` spam, `---` em-dashes, AI filler words).
- Never run `Qwen2.5-7B-Instruct` in `bf16` or `fp16` on Ascend 910B2 CANN (must remain `float32`; `Meta-Llama-3-8B-Instruct` is verified drift-free in `float16`).
- Always pass `gpt-6.3-astra` read-only audit (`GO`) before any new NPU submission and use `qwen3-mfu-a*` job naming.
