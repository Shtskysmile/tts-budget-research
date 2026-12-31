# TTS_Budget_Research: Survey, Orthogonality Audit, and Research Plan

## 1. Sibling Repository Orthogonality Audit (Read-Only Check)

To guarantee strict novelty and zero overlap with existing projects in `/Users/shtsky/VScodeProjects/research/`:

| Sibling Project | Core Mechanism | Our Strict Orthogonality Boundary (`TTS_Budget_Research`) |
|---|---|---|
| `TTS_Research` (`ProgCasc-TTS`) | Cross-model (small $\to$ large) progressive-width cascading SC | **Single-model only**; no weak-to-strong model cascade (also avoids unfavorable $\alpha=P_S/P_L>0.2$ regimes). |
| `TTS_Tree_Research` (`ConfCasc-Tree`) | Conformal 2-probe cross-model cascade + adaptive-depth KV tree | No cross-model routing; focuses on **intra-trace overthinking compression + inter-trace verification-guided budget reallocation**. |
| `QuantTTS_Research` (`SW-MPCasc`) | W4A4/W4A16+LR32 quantization-assisted mixed-precision TTS | Full-precision / native-dtype inference only; no weight/activation quantization. |

## 2. 2025–2026 CCF-A Test-Time Scaling SOTA Audit (8 Papers)

1. **DeepConf** (*Deep Think with Confidence*, Fu/Zhao et al., Meta AI & UCSD, ICLR 2026 / arXiv:2508.15260, `facebookresearch/deepconf`):
   - *Official Code Audit (`deepconf/processors.py:28-55`, `utils.py:42-220`)*: Uses `conf_topk=20`, $C_i = -\frac{1}{k}\sum_{j=1}^k \log P(v_j \mid y_{<i})$ (**higher value = sharper/more confident distribution** because low-tail top-$k$ probabilities have large negative logs), sliding-window mean `conf_grouped / len < threshold` triggers online EOS masking, and offline/online voting weights traces by `bottom_window_confidence` (bottom 10% window mean).
   - *Limitation*: (a) Online warmup consumes upfront budget and does not early-stop *overconfident post-convergence overthinking*; (b) No dynamic slot compaction for `batch_size > 1`.
2. **Dynasor / Certaindex** (Fu et al., UCSD Hao AI Lab, 2025, `hao-ai-lab/Dynasor`):
   - *Official Code Audit (`dynasor/core/cot.py:11-140`)*: Probes every `chunk_size=64` tokens with `probeing_suffix = "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"` (`max_tokens=20`), checks last `threshold=2` (`high` effort) answers are non-empty, equal, and free of `uncertain_words = ["wait", "hold", "but", "okay", "no", "hmm"]`.
   - *Limitation*: Single-trace only; fixed-interval probing wastes probe tokens on early/trivial segments without width reallocation on hard queries.
3. **DEER** (*Dynamic Early Exit in Reasoning Models*, Yang et al., arXiv:2504.15895, `iie-ycx/DEER`):
   - *Official Code Audit (`vanilla_deer.py:60-240`)*: Native HF Transformers + `DynamicCache`, non-destructive `deepcopy(kv_cache)` probe with `"\n**Final Answer**\n\nThe final answer is \\boxed"`, stopping on `"Wait"`/`"**"`/`"</think>"`, computing `mean(max_prob)` over answer tokens against `threshold=0.95`. **Bug found in official code (`vanilla_deer.py:100`)**: `(total_prob_max - max_value) / (total_steps - 2)` divides by zero or goes negative when a trial answer is 1–2 tokens long! We guard `max(1, n_ans_tokens)` in our faithful reproduction.
   - *Limitation*: Relies heavily on R1-style `"Wait"` cues (under-triggers on standard instruct models) and lacks width reallocation.
4. **CISC** (*Confidence Improves Self-Consistency in LLMs*, Taubenfeld et al., Google Research, ACL 2025 Findings):
   - *Mechanism*: Replaces unweighted SC majority vote with confidence-weighted voting.
   - *Code/Assumption Audit*: Purely post-hoc width aggregation; does not reduce per-trace overthinking tokens or adapt $K$ per query.
5. **DSC** (*Difficulty-Adaptive Self-Consistency*, Wang et al., NAACL 2025, `WangXinglin/DSC`):
   - *Mechanism*: Prior difficulty ranking + easy/hard split + posterior early stopping.
   - *Code/Assumption Audit*: Requires batch-level cross-query ranking (leaks test distribution statistics in online single-query serving); no intra-trace compression.
6. **TALE** (*Token-Budget-Aware LLM Reasoning*, Han et al., ACL 2025 Findings, `txhan/TALE`):
   - *Mechanism*: Estimates optimal token budget $B^*$ and prompts the model to finish within $B^*$ tokens.
   - *Code/Assumption Audit*: Soft prompt constraints are frequently violated by RL-tuned reasoning models; cannot recover when $B^*$ is underestimated on hard L4/L5 problems.
7. **s1** (*Simple Test-Time Scaling*, Muennighoff et al., EMNLP 2025, `simplescaling/s1`):
   - *Mechanism*: Budget forcing via hard truncation or appending `"Wait"` to extend thinking.
   - *Code/Assumption Audit*: Uniform budget across queries; blind extension induces overthinking flips (correct $\to$ wrong).
8. **ESC / ASC** (*Early-Stopping / Adaptive Self-Consistency*, Li et al., ICLR 2024; Aggarwal et al., 2023):
   - *Mechanism*: Sequential window-based consensus stopping (e.g., window $w=2$ up to $K=8$).
   - *Code/Assumption Audit*: Stops width expansion only after full traces finish; zero intra-trace overthinking reduction.

## 3. Orthogonal Candidate Paradigms (Pareto-Balance 4-Step Engine B + Engine A)

We design **3 strictly orthogonal, training-free single-model prototypes** for controlled $n \ge 200$ PoC competition:

### Candidate P1 (Primary): `VERI-STOP` — Dual-Axis Verification-Guided Optimal Stopping & Dynamic Slot-Compacted Budget Allocation
- **First Principle**: Formulate single-model TTS as a **2D Sequential Optimal Stopping & Budget Reallocation** problem over `(depth t, width k)` under finite-sample risk control.
- **Step 1 (Algorithmic Baseline)**: `DeepConf` + `CISC` + `ESC` on identical single-model backbones.
- **Step 2 (Targeted Relaxation for +3–5 pp Accuracy Gain)**:
  - **Depth Axis (Model-Agnostic Convergence Probing)**: Trigger lightweight KV-shared stability probes only at natural structural boundaries (`\n\n` or candidate-answer emergence / entropy drop), avoiding `"Wait"`-only lexical fragility. Terminate redundant post-convergence verification (eliminating `overthinking_tokens`) when consecutive stability and calibrated confidence pass $\tau_{\text{depth}}$.
  - **Width Axis (Disagreement-Driven Reallocation + Contrastive Self-Verification)**: Start every query with minimal width $k_0 = 2$ (sharing prompt KV-Cache). If the 2 probes agree *and* minimum step confidence exceeds zero-leakage calibrated $\tau_{\text{width}}$, exit immediately (saving 75%–85% tokens on easy queries). On disagreement or low confidence, reallocate saved budget to expand up to $K_{\max}=8$ and run a **KV-shared Contrastive Self-Verification** pass (8–16 tokens) between the top-2 competing candidate answers to break ties and suppress overconfident hallucinations.
- **Step 3 (Systems-Level Zero-Loss Overhead Elimination)**:
  - **Shared-Prefix KV-Cache** across parallel width probes and verification queries;
  - **Dynamic Slot Compaction** for `batch_size > 1`: evict finished/early-stopped sequences from the active batch tensor every chunk, eliminating left-padding idle FLOPs and converting theoretical token cuts directly into wall-clock speedup and peak HBM reduction;
  - **Host-Sync-Free Vectorized Telemetry**: accumulate token entropy, top-$k$ confidence, and logit margin purely on-device.
- **Step 4 (First-Principles Theory)**:
  - *Theorem 1 (Finite-Sample Dual-Axis Stopping Risk Bound)*: Under zero-leakage calibration ($n_{\text{cal}} \ge 200$), false early-stop rate is bounded by $\delta + O(\sqrt{\ln(1/\alpha)/n_{\text{cal}}})$.
  - *Theorem 2 (Expected Token Complexity & Variance Reduction)*: Proves strict Pareto dominance over fixed-width SC@K and width-only ESC whenever overthinking ratio $\rho_{\text{ot}} > 0$ and easy-query mass $p_{\text{easy}} > 0$.

### Candidate P2: `ENTROPY-FORK` — Bifurcation-Aware Selective Suffix Resampling
- Generate 1 primary trace while tracking sliding-window entropy $H_t$; locate the first high-entropy logical bifurcation step $t_{\text{fork}}$, share the exact KV prefix $[0, t_{\text{fork}})$, and branch $K_{\text{sub}}$ suffixes from $t_{\text{fork}}$ with confidence-weighted voting.

### Candidate P3: `SPEC-COMPRESS` — Margin-Guided Adaptive Budget & Trajectory Pruning
- Estimate per-query difficulty from initial 32-token entropy to pre-allocate `(L_i, K_i)`, and prune active trajectories online using **Cumulative Top-1/Top-2 Logit Margin** instead of raw log-prob confidence.

## 4. Hardware, Models, Datasets & Strict Zero-Leakage Protocol

- **Models (Pre-cached on Huanxin, zero download wait)**:
  1. `/root/work/models/Qwen2.5-7B-Instruct` (Standard Instruct LLM)
  2. `/root/work/tiankuan/shtskysmile/models/Meta-Llama-3-8B-Instruct` (Cross-Family Instruct LLM)
  3. `/root/work/models/Qwen3-8B` (Native Long-CoT Reasoning LLM)
- **Official Benchmarks (Hard Assertions on Denominators & Stratification)**:
  1. **GSM8K**: Official test (`1,319` items); zero-leakage calibration from `gsm8k_train.parquet` ($n_{\text{cal}}=250$).
  2. **MATH-500**: Official `HuggingFaceH4/MATH-500` (`500` items, strictly asserting `L1=43, L2=90, L3=105, L4=128, L5=134`); zero-leakage calibration from `/root/work/data/math/level{1..5}_train.parquet` ($n_{\text{cal}}=250$, SHA-256 overlap = 0).
  3. **ARC-Challenge**: Official test (`1,172` items); zero-leakage calibration from train split ($n_{\text{cal}}=250$, SHA-256 overlap = 0).
- **Mandatory Pre-Flight Health Checks (2-min gate before PoC/Full)**:
  1. **Ascend 910B2 Precision Sanity Check**: 50-item GSM8K greedy (`T=0`) comparing `float16` / `bfloat16` / `float32` to detect CANN BF16 drift.
  2. **Dataset Denominator & Zero-Overlap Assertion**.
  3. **Left-Padding Batch Equivalence Unit Test (`B=1` vs `B=4`)** verifying logits, entropy, confidence, and KV states match within tight tolerance.
- **Statistical Rigor**: Paired McNemar $p$-value + 10,000-resample Bootstrap 95% CI on all full-benchmark head-to-head comparisons.
