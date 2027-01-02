# ZLab Phase 4 — Section-by-Section Conference Reviewer Critique

## Abstract
- **Strengths**: Sharp problem hook contrasting uniform `SC@8` waste on easy queries against truncation on hard queries; concise mechanism summary.
- **Weaknesses**: Selective seed reporting (`seed 0` for Qwen2.5 vs `3-seed` for Llama-3-8B, omitting `p=0.188` on Llama and `ESC` comparison — `Search: "reduces token cost by 10.8\% across three seeds"`); omits single-dataset `L_{\max}=512` scope (`Search: "On official MATH-500"`).

## Section 1: Introduction
- **Strengths**: Concrete diagnosis (`84.5%` truncation errors) and crisp positioning against `ESC`, `CISC`, `DeepConf`, `Dynasor`, `DEER`.
- **Weaknesses**: Overclaims Pareto improvement on *both* models when `ESC` dominates multi-seed `VERI-STOP` on Llama-3-8B (`Search: "advances the accuracy--token Pareto frontier on full official MATH-500 across both"`); omits `L_{\max}=512` when citing `84.5%` truncation (`Search: "hard truncation accounts for 84.5\%"`); implementation constants (`16-token`, `2 -> 4 -> 8`) appear before Section 3.

## Section 2: Related Work
- **Strengths**: Well-structured 3-axis coverage including 2024–2026 baselines.
- **Weaknesses**: Omits anytime answer-forcing / conformal selective prediction literature; discusses `DSC` (`Search: "while \textsc{DSC} \citep{wang2025dsc}"`) without explaining its absence from Section 4.

## Section 3: Methodology
- **Strengths**: Clean 2D stopping formulation, split CRC with tie-group atomicity & fail-closed sentinel, transparent Theorem 1 scope caveat.
- **Weaknesses**: `c_u = -\frac{1}{k}\sum \log p_{u,(r)}` lacks `\epsilon`-clamping detail and intuitive explanation (`Search: "mean negative log softmax probability"`); three ununified confidence metrics across axes; unablated heuristic constants (`\Delta=64`, `192`, `k=20`, `H_0(x)`); Theorem 2 FLOPs omits Truncation Rescue re-prefill cost.

## Section 4: Experiments
- **Strengths**: Rigorous Ascend 910B2 precision audit, strict zero-overlap calibration, exact official MATH-500 L1–L5 stratification, paired McNemar + 10k bootstrap CIs, candid reporting.
- **Weaknesses**: Missing `w/o Truncation Rescue`, `SC@8+Rescue`, and `ESC+Rescue` ablations (`Search: "Budget-Boundary Truncation Rescue is strongly implicated"`); single benchmark at tight `L_{\max}=512`; weak Llama-3-8B results (`p=0.188`, dominated by `ESC`); untested `Q \gg 1` throughput while `Q=1` is 2.3x slower than `SC@8`; `Figure 4(c)` evaluates paired disagreement vs `SC@8` rather than Theorem 1's absolute error vs `y^*`.

## Section 5: Conclusion & Limitations
- **Strengths**: Candid 4-part Limitations section.
- **Weaknesses**: Conclusion paraphrases Abstract and switches Llama-3-8B back to seed-0 (`10.2%`) (`Search: "and +2.40 pp with 10.2\% fewer tokens"`); Limitations defers the core rescue ablation to future work.

## Appendix A
- **Strengths**: Publishes exact prompt, zero-overlap check, and calibrated thresholds.
- **Weaknesses**: Unexplained alarming calibration diagnostics (`ECE=0.466`, `AUROC=0.522` — `Search: "Calibration ECE / Brier & 0.466 / 0.466"`); lacks algorithm pseudocode, error taxonomy table, and qualitative examples; ~70% blank page.
