# TTS_Budget_Research — STATUS

- **Last Updated**: 2026-12-31 23:45 CST
- **Target Venue**: CCF-A (ACL / NeurIPS / ICML / ICLR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Huanxin Shared Path**: `/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research`
- **Deadline Constraint**: All NPU jobs MUST complete and release before **09:00 CST** (active wrap-up at **08:50 CST**).
- **Current Phase**: Stage 3 codebase implemented locally; CPU smoke checks and Bash syntax validation complete. Ascend execution and pytest suite await a Huanxin/runtime environment with `pytest` installed.

## Orthogonality Confirmed
- `TTS_Research`: cross-model progressive-width cascade.
- `TTS_Tree_Research`: conformal 2-probe cross-model cascade + KV tree.
- `QuantTTS_Research`: W4A4/W4A16 mixed-precision quantization TTS.
- **`TTS_Budget_Research` (Ours)**: Single-model, training-free **Dual-Axis Verification-Guided Optimal Stopping & Dynamic Slot-Compacted Budget Allocation (`VERI-STOP`)** vs. `ENTROPY-FORK` & `SPEC-COMPRESS` in $n \ge 200$ PoC race, competing against 6 2025–2026 SOTA baselines (`DeepConf`, `DEER`, `Dynasor-CoT`, `CISC`, `TALE-EP`, `ESC`) + `Greedy`, `Agree-Only`, `SC@8`.

## Active Compute
- None yet (Dev NPUs 0/4/5/7 busy with sibling projects; will launch dedicated 8-NPU Pod jobs after `gpt-6.3-astra` audit passes).
