# ACL Rolling Review (ARR) 冷启动 PDF-Only 盲审报告（Mode A）

- **评审对象**：`paper/main.pdf`（初稿，8 页，无附录）
- **审稿模式**：Mode A（严格隔离只读子代理，PDF-Only 零引导冷启动盲审）
- **总体结论**：**2.0 / 5.0（Resubmit Next Cycle）** — 检出 3 项 Critical（W1 截断救援混杂、W2 消融倒挂与 Slot Compaction 差异、W3 定理 1/2 数学漏洞）及 2 项 Major（W4 单数据集与延迟口径、W5 数值/图表冲突与缺失附录）。

## 1. Overall Scores Table（ACL ARR 五分制）

| 维度 | 评分 | 简要说明 |
| :--- | :---: | :--- |
| Originality | 2.5 | Split CRC + 深度探针 + 渐进宽度 + 截断救援的系统整合 |
| Technical Soundness | 2.0 | 截断救援未做公平基线对照、消融倒挂、Theorem 1/2 漏洞 |
| Experimental Quality | 2.0 | 单数据集 MATH-500、$L_{\max}=512$ 偏紧、缺 `SC@8+Rescue` / `w/o Rescue`、缺 $Q>1$ 实测 |
| Significance | 2.5 | 剥离截断救援红利前，双轴停时净贡献待证 |
| Reproducibility | 2.5 | 缺附录与校准阈值 $(\hat{\lambda}_d, \hat{\lambda}_w)$、系统提示词、基线超参 |
| Presentation | 3.0 | 行文清晰，但 Fig. 4(a) 重叠、Fig. 1 横轴误导、Sec. 4.3 与 Fig. 4(a) 冲突 |
| Excitement | 2.0 | 现有证据不足以单独归因双轴停时 |
| **Overall Assessment** | **2.0** | **Resubmit Next Cycle** |
| Reviewer Confidence | 4.5 | 逐页独立复核公式、分层加权平均、配对检验与图表 |

## 2. Strengths
- **S1**：白盒误差归因定量指出 $L_{\max}=512$ 下 Qwen2.5-7B 的 SC@8 错误中 201/238（84.5%）为硬截断，并解释了 Llama-3-8B 以算术错误为主（269/337）的差异。
- **S2**：严格的 $n_{\text{cal}}=250$ 零 SHA-256 重叠校准隔离，以及 Ascend 910B2 上主动发现 Qwen2.5-7B BF16/FP16 漂移并锁定 FP32 的工程严谨度。
- **S3**：配对 McNemar $p$-value 与 10,000 次 Bootstrap CI 报告透明，局限性披露坦诚。
- **S4**：L1–L5 分层趋势清晰（L1/L2 token 降 62.3%/53.6%，L4/L5 精度升 +10.2/+13.5 pp）。

## 3. Major Weaknesses（按拒稿风险排序）
- **W1 `[Critical]`**：核心精度涨幅与 post-$L_{\max}$ 截断救援混杂，缺失 `w/o Truncation Rescue`、`SC@8 + Rescue`、`ESC + Rescue` 公平对照；Llama-3-8B 多随机种子均值被 ESC 支配。
- **W2 `[Critical]`**：`w/o Depth Stopping`（61.00%）反超完整版（60.50%）；`w/o Slot Compaction`（2,391.6 tok, 72.0s）在 token 与延迟上均优于完整版（2,413.0 tok, 72.9s）。
- **W3 `[Critical]`**：Theorem 1 未覆盖 Wave-2 不同统计量与多检查点单调性边界，校准口径（绝对）与实证口径（配对）不一致；Theorem 2 错误假设 $\kappa$ 与 $\sigma_j$ 独立并忽略注意力二次方 FLOPs。
- **W4 `[Major]`**：仅测单数据集 MATH-500 与 $L_{\max}=512$；$Q=1$ 延迟慢 2.3× 且无 $Q>1$ 吞吐实测；Fig. 1 横轴标注 `(← lower is faster)` 误导读者。
- **W5 `[Major]`**：Sec. 4.3（86.0%/76.7%）与 Fig. 4(a)（58%+37%）口径冲突；seed-0（-10.2%）与 multi-seed（-10.8%）混用；Table 3 `Agree-Only` 未定义；Fig. 4(a) 标签重叠；缺附录与超参表。

## 4. 同步代码–公式审计（`gpt-6.3-astra`）补充发现
- Eq. (1) 投票权重正文写算术平均，代码实为几何平均 top-1 概率。
- 截断救援代码实际对整条轨迹重新 prefill，不应表述为无重算共享 KV。
- `truncation` 误差分类仅看首条轨迹长度，需在方法/评测口径中如实说明。
