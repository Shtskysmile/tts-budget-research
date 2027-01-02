# ZLab Phase 3 — PDF Page-by-Page Layout & Raw Figure Visual Audit

- **🔴 FAIL (10)**:
  1. Vertical rules (`|`) in Table 1 & Table 2 (`Search: "\begin{tabular}{l|rrrrr|rrrrr}"`, `Search: "\begin{tabular}{l|cc|cc|cc}"`) — inconsistent with booktabs Tables 3–4.
  2. Non-best bolding in Table 1 (`VERI-STOP (multi-seed)` bolded even when below seed-0 or `ESC` on Llama-3-8B) and Table 3 (`Full VERI-STOP` bolded even when `w/o Depth Stopping` has higher Acc `61.00` and `w/o Slot Compaction` / `ESC` have lower `Tok/q`) — `Search: "\textbf{VERI-STOP (multi-seed)}"`, `Search: "\textbf{Full \textsc{VERI-STOP}}"`.
  3. Cross-document seed/number mixing: Abstract/Intro cite Qwen seed-0 (`+8.60 pp`, `31.5%`) + Llama 3-seed (`10.8%`), Fig. 1 plots multi-seed (`+8.2 pp`, `-31.2%` / `+1.9 pp`, `-10.8%`), Conclusion cites seed-0 for both (`+2.40 pp`, `10.2%`) — `Search: "outperforms \textsc{SC}@8 by +8.60 pp"`.
  4. Symbol collision on $W$: sliding-window size in Sec. 3.2 (`Search: "\frac{1}{W}\sum_{u=t}^{t+W-1} c_u"`) vs. mean active width in Sec. 4.3 (`Search: "mean width $W = 2.98$"`) and Fig. 4(a).
  5. Page 9 Appendix A has ~70% blank whitespace and unexplained `ECE / Brier / AUROC` diagnostics in Table 4 (`Search: "Calibration ECE / Brier & 0.466 / 0.466"`).
  6. `fig1_pareto.png`: Callout box overlaps `SC@8 / CISC` markers in Panel (b) and touches `ESC`/`CISC` in Panel (a) (`Search: "Figure 1: \textsc{VERI-STOP} shifts"`).
  7. `fig2_l1_l5_scaling.png`: Bottom legend & tick text render ~5.5–6.5 pt at 100% zoom (`Search: "Figure 2: Difficulty-stratified accuracy"`).
  8. `fig3_ablation_and_compaction.png`: Panel (b) title and caption omit model name (`Qwen2.5-7B-Instruct`) and seed parity (`Search: "(b) Single-query latency and peak HBM"`).
  9. `fig3_ablation_and_compaction.png`: Panel (b) title sits higher than Panel (a) with cramped legend touching both title and top spine.
  10. `fig4_whitebox_calibration.png`: In Panel (a), black marker for `W=6.03` sits directly over white `51%` label on L4 and L1 top `5%` sliver is unlabeled; Panel (b) omits percentage labels on `SC@8 wins` slices; 3-panel text shrinks to ~4.5–5.5 pt at 100% zoom (`Search: "Figure 4: White-box diagnostics confirm"`).

- **🟡 WARN (11)**:
  - Equation (4) pushes `(4)` onto an orphan line; Table 1 `\resizebox` crowds `±` cells; Figures 3–4 appear 2 pages after first reference; Abstract/Intro/Sec. 4.2/Limitations contain 19–30 line paragraphs; `k_0` vs `\kappa`, `float32` vs `FP32`, 1-decimal vs 2-decimal precision, `\textsc{}` vs plain text in tables; duplicate legends in Fig. 2; low contrast white text on sky-blue bar in Fig. 3(a); shortened `Qwen2.5`/`Llama` labels in Fig. 4(c).

- **🟢 PASS (6)**:
  - Zero widow/orphan lines across pages 1–9; clean caption grammar; round axis ticks & landscape subplots; chronological citations & clean `\citet`/`\citep` spacing; no subsubsections or lone subsections; zero em-dashes in prose; all 4 included figures are vector PDFs.
