# White-Box Telemetry & Pre-Flight Gate Specification

Every benchmark and PoC run MUST emit exactly four clean files under `outputs/<run_name>/` (no `tqdm` progress bars or noisy debug spam in `run.log`):

## 1. `layer_diagnostics.json` (< 50–100 KB per run)
Aggregated mechanistic probes per run:
- `calibration`: `{ece, auroc_conf_vs_correct, auroc_margin_vs_correct, brier_score, n_cal, tau_depth, tau_width, sha256_overlap_count}`
- `entropy_by_stage`: `{prefix_mean_entropy, mid_reasoning_mean_entropy, post_convergence_mean_entropy, bifurcation_entropy_p90}`
- `trigger_rates`: `{depth_early_stop_rate, width_early_exit_rate, verification_trigger_rate, slot_compaction_events, shared_prefix_kv_hit_rate}`
- `overthinking_dynamics`: `{mean_first_converge_tok, mean_total_tok, mean_overthinking_tok, overthinking_ratio, premature_exit_error_rate, overthinking_flip_rate}`
- `delta_vs_baseline`: `{acc_delta_pp, tok_reduction_pct, sec_per_q_speedup, hbm_delta_gb}`
- `red_flags`: list of triggered warning codes (e.g., `LOW_AUROC`, `HIGH_PREMATURE_EXIT`, `OVERTHINKING_FLIP_INVERSION`, `PADDING_DRIFT`, `TOKEN_REDUCTION_BELOW_15PCT`)

## 2. `metrics.jsonl` (1 JSON object per problem)
```json
{
  "problem_id": "math500_0042",
  "dataset": "math500",
  "difficulty_level": "L4",
  "gold_answer": "42",
  "pred_answer": "42",
  "correct": true,
  "oracle_best_of_n": true,
  "total_generated_tokens": 612,
  "first_converge_token": 298,
  "overthinking_tokens": 64,
  "fdiv_step": 145,
  "width_used": 4,
  "depth_stopped": true,
  "width_early_exited": false,
  "verification_triggered": true,
  "verification_flipped_to_correct": true,
  "mean_entropy": 0.312,
  "min_group_conf": -0.418,
  "mean_margin": 3.42,
  "error_type": "none",
  "latency_sec": 4.82,
  "peak_hbm_gb": 29.4
}
```
Allowed `error_type`: `"none"`, `"arithmetic"`, `"logic_break"`, `"format"`, `"truncation"`, `"overthinking_flip"`.

## 3. `summary.json`
- `meta`: `{method, model, dtype, dataset, split, n_total, seed, batch_size, hyperparams, git_commit, timestamp}`
- `overall`: `{accuracy, total_tokens_mean, total_tokens_median, mean_tflops, sec_per_q, tokens_per_sec, peak_hbm_gb}`
- `paired_stats_vs_baselines`: `{baseline_name: {mcnemar_p, bootstrap_ci95_low, bootstrap_ci95_high, acc_diff_pp, tok_reduction_pct}}`
- `stratified`:
  - `by_difficulty_level` (`L1`–`L5` for MATH-500)
  - `by_reasoning_depth` (`short <256`, `medium 256-768`, `long >768`)
  - `by_token_budget_bin` (`<=512`, `512-1536`, `>1536`)
  - `by_error_type` (counts & percentages)

## 4. `run.log`
Concise milestone lines only (`[START]`, `[CALIB]`, `[PROG 50/500]`, `[DONE]`, `[GATE]`).

## 5. Mandatory 5-Minute Pre-Flight Gate ($n \ge 200$ Validation)
Before launching any 8-NPU full-benchmark job, verify on $n \ge 200$ items:
1. Verification / confidence signal `auroc_conf_vs_correct >= 0.60` (strictly above random 0.50);
2. `premature_exit_error_rate <= 0.04` and no `overthinking_flip` inversion;
3. `tok_reduction_pct >= 15.0%` vs matched `SC@8` without accuracy collapse (or `>= +2.0 pp` at matched token budget).
If any gate fails, halt immediately, inspect `layer_diagnostics.json` + `metrics.jsonl`, and revise before touching 8-NPU compute.
