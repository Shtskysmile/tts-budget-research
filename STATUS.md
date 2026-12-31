# TTS_Budget_Research — STATUS

- **Last Updated**: 2027-01-01 01:07 CST
- **Target Venue**: CCF-A (ACL / NeurIPS / ICML / ICLR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Remote Git**: `https://github.com/Shtskysmile/tts-budget-research.git` (`main`, commit `7d412a1`)
- **Huanxin Shared Path**: `/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research`
- **Deadline Constraint**: All NPU jobs MUST complete and release before **09:00 CST** (active wrap-up at **08:50 CST**), and completed task records deleted immediately after pulling logs.

## Pre-Compute Verification Gate (ALL PASSED)
- **`gpt-6.3-astra` Sign-Off**: **GO** (all Round 1–5 Critical/Major blockers resolved; Hall's theorem verified on 3,000 cases for MATH calibration).
- **Huanxin Ascend Python (`3.11.10`, `torch 2.1.0`, `torch_npu`, `transformers 4.44.0`)**: **30/30 unit tests PASS**.
- **Remote Datasets & Zero-Leakage SHA-256 Overlap**:
  - `gsm8k`: test=1,319, cal=250, overlap=0
  - `math500`: test=500 (`L1=43,L2=90,L3=105,L4=128,L5=134`), cal=250, overlap=0
  - `arc_c`: test=1,172, cal=250, overlap=0
  - `poc200`: 200 (`L1=17,L2=36,L3=42,4=51,5=54`)

## Active 8-NPU Compute
- **`tts-budget-poc1`**: `启动中` (submitted `2027-01-01 01:06:57 CST`, `1×8 Ascend 910B2`, `160 CPU`, `1280 GB RAM`, `自主生态-昇腾适配-yy`, cmd: `/usr/bin/env bash /root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/scripts/run_910b_8npu_health_and_poc.sh`).
  - Phase 1: 3-model 50-item GSM8K precision drift check (`fp32/bf16/fp16`) + live `B=1` vs `B=4` padding/compaction equivalence check.
  - Phase 2: Zero-leakage calibration (`n_cal=250`) + `poc200` MATH-500 race across 12 methods (`greedy`, `sc8`, `agree_only`, `esc`, `cisc`, `deepconf`, `deer`, `dynasor`, `tale_ep`, `entropy_fork`, `spec_compress`, `veri_stop` + `nocomp` ablation) + paired `compare` + fail-closed `gate-check`.
- Next check: 5-minute startup health & log inspection (`~01:12 CST`).
