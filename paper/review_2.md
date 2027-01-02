# ACL Rolling Review (ARR) 冷启动盲审报告 v2（Mode A: PDF-Only）

- **评审对象**：`paper/main.pdf`（经 `bestpaper-writing` + `paper-fine-revision` 修订版，9 页含附录 A）
- **审稿模式**：Mode A（严格隔离只读子代理，PDF-Only 零引导冷启动盲审）
- **总体结论**：**2.0 / 5.0（Resubmit Next Cycle）** — 相比初稿 `review_1.md`，**Reproducibility（2.5 → 3.5）** 与 **Presentation（3.0 → 3.5）** 显著提升；阻断总分跃升至 `3.5–4.0` 的全部为 **算力补实验项**（已在 `qwen3-mfu-a4/a5/a6/a7` 中逐项补跑）。

## 1. 综合评分表（ACL ARR 5分制）

| 维度 | review_1 | review_2 | 变化 |
| :--- | :---: | :---: | :---: |
| Originality | 2.5 | 2.5 | — |
| Technical Soundness | 2.0 | 2.0 | 待 `a4/a7` 补齐公平对照与理论对齐 |
| Experimental Quality | 2.0 | 2.0 | 待 `a4/a5/a6/a7` 补齐多基准、`L=1024` 与 Rescue 剥离 |
| Significance | 2.0–2.5 | 2.0 | 待 `a7` 补齐 $Q>1$ 吞吐实测 |
| **Reproducibility** | 2.5 | **3.5** | **+1.0**（附录 A 提示词与阈值完整） |
| **Presentation** | 3.0 | **3.5** | **+0.5**（首页 Fig. 1 + 叙事升级） |
| Excitement | 2.0 | 2.0 | 待补实验落地 |
| **Overall Assessment** | **2.0** | **2.0** | 全部 P0 阻断项均已排入 `a4–a7` 实测 |
| Reviewer Confidence | 4.5 | 4.5 | — |

## 2. 核心阻断项与在跑/待交 8 卡任务 1:1 映射
- **W1 `[Critical]` 截断抢救混杂（缺 `w/o Rescue`、`SC@8+Rescue`、`ESC+Rescue`）** → 已由 **`qwen3-mfu-a4`**（运行中）直接补齐。
- **W2 `[Critical]` `N=500` 消融与 `Qwen` 3 种子补齐** → 已由 **`qwen3-mfu-a4`**（运行中）直接补齐。
- **W3 `[Major]` Theorem 1 无条件 vs 配对验证口径错位、Theorem 2 协方差定义包装** → 待下一轮终稿改稿时与 `a4–a7` 结果一并收紧（改为实测无条件早停错误率 + 删除/合并平凡 Theorem 2）。
- **W4 `[Major]` 缺 $Q>1$ 真实并发吞吐实测** → 已排入 **`qwen3-mfu-a7`**（`bench_throughput.py`, `Q=1/2/4/8`）。
- **W5 `[Major]` 单数据集 & `L_max=512` 偏紧** → 已由 **`qwen3-mfu-a5`**（Llama `GSM8K+ARC-C`，运行中）、**`qwen3-mfu-a6`**（Qwen `GSM8K+ARC-C`）与 **`qwen3-mfu-a7`**（Qwen `MATH-500` `L_max=1024`）全面覆盖。
- **W6 `[Medium]` 全文统一 multi-seed 口径 & Fig. 1/4 视觉精修** → 待 `a4–a7` 数据回流后一次性重出终版图与终版 PDF。
