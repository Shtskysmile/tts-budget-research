# ZLab 投稿前全量体检审稿报告（中文版）

> **免责声明**：本报告由自动化多阶段论文质检流水线（ZLab Writing Guide + Figure Guide + 全量文献联网核真）生成，自动化规则可能存在误报或漏报，请在改稿前逐项人工核实。

- **审校对象**：`paper/main.tex` / `paper/main.pdf`（9 页，ACL 官方模板，编译 0 error / 0 warning / 0 Overfull `\hbox`）
- **参考文献**：`paper/references.bib`（20 篇，**0 篇编造文献**）
- **体检汇总**：**10 项 `🔴 FAIL`**、**17 项 `🟡 WARN`**、**13 项 `🟢 PASS`**

---

## 一、规则脚本与全量参考文献核真（Phase 2 & Phase 5）
- 🟢 **PASS `[BIB.1/2]`**：20 条 BibTeX 键无重复，正文中全部 18 条引用均可解析，**零虚假文献**。
- 🟢 **PASS `[CITE.1 / STYLE.1–2 / FIG.1]`**：引用空格规范，零口语缩写，正文零破折号，4 张矢量 PDF 图件齐全。
- 🟡 **WARN `[REF.2 / APP.1]`**：附录标签 `\label{app:repro}` 从未在正文引用 — `Search: "\label{app:repro}"`。
- 🟡 **WARN `[BIB.3]`**：2 条未引用文献（`clark2018arc`、`cobbe2021gsm8k`）。
- 🟡 **WARN `[BIB.V1–V3]`**：3 篇 arXiv 预印本经联网核真已有正式顶会录用记录，建议升级为正式会刊条目：
  - `yang2025deer` → **ICLR 2026**（https://arxiv.org/abs/2504.15895）— `Search: "yang2025deer"`
  - `fu2025dynasor` → **NeurIPS 2025**（题为 *Efficiently Scaling LLM Reasoning with Certaindex*，https://arxiv.org/abs/2412.20993）— `Search: "fu2025dynasor"`
  - `zhang2025lightthinker` → **EMNLP 2025 (Oral)**（https://arxiv.org/abs/2502.15589）— `Search: "zhang2025lightthinker"`

---

## 二、逐页排版、表格与原图目检（Phase 3）
- 🔴 **FAIL `[TAB.1]`**：Table 1 与 Table 2 使用了竖线（`|`），违反 booktabs 规范且与 Table 3–4 风格不统一 — `Search: "\begin{tabular}{l|rrrrr|rrrrr}"`。
- 🔴 **FAIL `[TAB.2]`**：Table 1（Llama 多随机种子 `32.13` 低于 `ESC` `32.40` 仍加粗）与 Table 3（`Full VERI-STOP` 准确率低于 `w/o Depth` `61.00`、token 高于 `w/o Slot` `2,391.6` 仍加粗）存在非最优值加粗 — `Search: "\textbf{VERI-STOP (multi-seed)}"`、`Search: "\textbf{Full \textsc{VERI-STOP}}"`。
- 🔴 **FAIL `[NUM.1]`**：全文 seed-0 与 multi-seed 口径混用（摘要/引言混用 Qwen seed-0 与 Llama 3 种子、图 1 用多种子均值、结论两模型均切回 seed-0）— `Search: "outperforms \textsc{SC}@8 by +8.60 pp"`。
- 🔴 **FAIL `[SYM.1]`**：符号 $W$ 冲突（Sec. 3.2 表示 64-token 滑动窗口大小，Sec. 4.3 与 Fig. 4a 又用于平均激活宽度）— `Search: "\frac{1}{W}\sum_{u=t}^{t+W-1} c_u"`、`Search: "mean width $W = 2.98$"`。
- 🔴 **FAIL `[APP.2/5]`**：第 9 页附录 A 留白约 70%，且 Table 4 中的 `ECE=0.466`、`AUROC=0.522` 缺乏任何文字解释 — `Search: "Calibration ECE / Brier & 0.466 / 0.466"`。
- 🔴 **FAIL `[FIG.1]`**：`fig1_pareto.png` 注释框在 (b) 中遮挡 `SC@8 / CISC` 散点，在 (a) 中贴碰 `ESC`/`CISC` — `Search: "Figure 1: \textsc{VERI-STOP} shifts"`。
- 🔴 **FAIL `[FIG.2]`**：`fig2_l1_l5_scaling.png` 底部图例与刻度在 100% 缩放下仅 ~5.5–6.5 pt — `Search: "Figure 2: Difficulty-stratified accuracy"`。
- 🔴 **FAIL `[FIG.3a]`**：`fig3_ablation_and_compaction.png` 子图 (b) 标题与图注未标明模型名（Qwen2.5-7B-Instruct）及种子口径 — `Search: "(b) Single-query latency and peak HBM"`。
- 🔴 **FAIL `[FIG.3b]`**：`fig3_ablation_and_compaction.png` 子图 (b) 标题位置高于 (a)，图例夹在标题与边框之间过挤。
- 🔴 **FAIL `[FIG.4]`**：`fig4_whitebox_calibration.png` 子图 (a) L4 黑点 `W=6.03` 直接遮挡柱内 `51%` 且漏标 L1 `5%`；子图 (b) 漏标 `SC@8 wins` 百分比；三栏并排导致 100% 缩放字号仅 ~4.5–5.5 pt — `Search: "Figure 4: White-box diagnostics confirm"`。
- 🟡 **WARN `[LAY.1–11]`**：公式 (4) 编号孤行换行；Table 1 `\resizebox` 挤压 `±` 列；图 3/4 距首次引用超 1 页；部分段落偏长（19–30 行）；`k_0`/`\kappa`、`float32`/`FP32`、小数位及图 2 重复图例可进一步统一。

---

## 三、逐节顶会审稿人深度评议（Phase 4）
- **摘要与引言**：双痛点叙事清晰，但在 Llama-3-8B 多随机种子均值被 `ESC` 支配的情况下宣称“双模型均推进帕累托前沿”偏满（`Search: "advances the accuracy--token Pareto frontier on full official MATH-500 across both"`），且引用 `84.5%` 截断率时未注明 `L_{\max}=512`。
- **相关工作**：2024–2026 基线覆盖全，建议补充任意时刻答案强制抽取/共形选择性预测文献，并说明未测 `DSC` 的原因。
- **方法**：2D 停时建模与定理 1 适用范围声明坦诚，但三轴使用了三种不同置信度指标未作统一/消融，需补充 `c_u` 数值截断说明并在定理 2 算量中计入截断抢救重预填充。
- **实验**：昇腾精度体检与零重叠校准严谨，但**核心归因缺口仍需补实验**：缺 `w/o Truncation Rescue`、`SC@8+Rescue`、`ESC+Rescue`，单数据集且 `L_{\max}=512` 偏紧，以及缺 $Q \gg 1$ 吞吐实测。
- **结论、局限性与附录**：结论基本复述摘要且 Llama 口径切回 seed-0；附录 Table 4 需补充文字解释为何全局 `AUROC=0.522` 下高阈值 CRC 门控依然有效。
