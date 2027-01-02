# TTS_Budget_Research — STATUS

- **Last Updated**: 2027-01-02 09:27 CST
- **Target Venue**: CCF-A (ACL ARR)
- **Workspace**: `/Users/shtsky/VScodeProjects/research/TTS_Budget_Research`
- **Remotes**: GitHub `origin` (`https://github.com/Shtskysmile/tts-budget-research.git`, `7401173`, `Astra GO`, 57/57 tests PASS) + Gitee `gitee` (`git@gitee.com:shtskysmile/tts-budget-research.git`, awaiting SSH key verify)

## Active Daytime 8-NPU P0 Jobs (Both `运行中` & `Astra GO` on `7401173`)
1. **`qwen3-mfu-a4`** (`运行中`, `1×8 Ascend 910B2 / 160 CPU / 1280 GB RAM`, `自主生态-昇腾适配-yy`, `shtsky V6`):
   - Cmd: `/usr/bin/env bash /root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/scripts/run_910b_8npu_p0_rescue_and_ablations.sh`
   - Scope: `Qwen2.5-7B-Instruct` FP32 on official `MATH-500` (`N=500`): `veri_stop` seed 2 + `VERI-STOP w/o Rescue` + fair `SC@8 + Rescue` + fair `ESC + Rescue` + full `N=500` `nodepth` & `nowidth` ablations.
2. **`qwen3-mfu-a5`** (`运行中`, `1×8 Ascend 910B2 / 160 CPU / 1280 GB RAM`, `自主生态-昇腾适配-yy`, `shtsky V6`):
   - Cmd: `/usr/bin/env bash /root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/scripts/run_910b_8npu_p0_multibench_llama.sh`
   - Scope: `Meta-Llama-3-8B-Instruct` FP16 on official full `GSM8K` (`1,319`) & `ARC-Challenge` (`1,172`) (`greedy`, `sc8`, `esc`, `deepconf`, `veri_stop`).

## Completed Paper & Audits
- Official ACL `paper/main.pdf` (9 pages w/ Appendix A, 0 errors/warnings/Overfull) + `paper/main_zh.md` + 4 vector figures + `paper/bestpaper_report.md` + ZLab bilingual `paper/PAPER_CHECK_REPORT{,_CN}.md` + `paper/review_1.md` (`review_2.md` in progress).
- Next check: **~10:12 CST** (45-min timer).
