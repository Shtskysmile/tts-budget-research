# TTS Budget Research Codebase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the single-model TTS benchmark package, Ascend scripts, and CPU verification suite.

**Architecture:** Shared data, parsing, inference, policy, calibration, telemetry, and CLI modules with hardware orchestration in shell scripts.

**Tech Stack:** Python, PyTorch, Transformers, optional SymPy/pyarrow, pytest, Bash.

**Spec:** `docs/survey_and_plan.md`, `docs/telemetry_spec.md`

## Global Constraints

- Use GSM8K 1319, MATH-500 500 with L1–L5 counts 43/90/105/128/134, and ARC-C 1172 official test denominators.
- Normalize problem text as lowercase/collapsed whitespace before SHA-256 leakage checks.
- Emit exactly `layer_diagnostics.json`, `metrics.jsonl`, `summary.json`, and `run.log` per run.
- Use left padding, explicit attention masks/position IDs, CPU/CUDA/NPU-compatible real tensor operations.
- Ascend scripts use `set -eo pipefail`, prescribed library paths, Python 3.11.10, preserve PYTHONPATH, and pass `bash -n`.

## Review Focus

- Padded batch/cache position alignment: unit test B=1 vs B=4 and slot compaction parity.
- Fixture data schemas and deterministic stratified samples: cover JSONL and VERL parquet parsing.
- Leakage and official denominators: cover normalized overlap and `--limit` behavior.
- Numerical metric edge cases: cover symbolic math fallback, ARC labels, McNemar and bootstrap.
- CPU-only import behavior: ensure no unconditional NPU dependency.

---

### Task 1: Data and Parsing

**Files:** `src/tts_budget/{__init__,datasets,parsing}.py`, `tests/test_parsing_and_telemetry.py`

- [ ] Add red tests for math/ARC parsing, error classification, normalized SHA-256 overlap, official denominator guards, and deterministic MATH `poc200` strata.
- [ ] Implement dataset record normalization, JSONL/parquet readers, calibration sampling, and overlap assertions.
- [ ] Implement unified answer extraction/equivalence and error classifier.
- [ ] Run focused tests.

### Task 2: Telemetry and Calibration

**Files:** `src/tts_budget/{telemetry,calibration}.py`, test file above

- [ ] Add tests for exact four-file output schema, McNemar, bootstrap CI, and calibration leakage.
- [ ] Implement summary/diagnostic aggregation, FLOPs, peak memory, gate checker, and clean logging.
- [ ] Implement risk-target calibration and score metrics.
- [ ] Run focused tests.

### Task 3: Inference Engine and Methods

**Files:** `src/tts_budget/{engine,methods}.py`, `tests/test_padding_equivalence.py`

- [ ] Add tiny local HF model tests for padded logits/telemetry equivalence and compaction parity.
- [ ] Implement device/model adapter, shared-prefix KV, chunked decode with telemetry and compaction, and shared-KV probe.
- [ ] Implement all named baselines, P1/P2/P3 policies, common result type, and ablation switches.
- [ ] Run CPU engine tests.

### Task 4: CLI and Ascend Scripts

**Files:** `src/tts_budget/cli.py`, `scripts/run_910b_8npu_{health_and_poc,full_main}.sh`

- [ ] Implement health-check, calibrate, eval/resume, gate-check, and compare commands.
- [ ] Implement requested parallel NPU layouts, calibration, PoC, full benchmarks, and output summary.
- [ ] Set executable bits and run `bash -n scripts/*.sh`.

### Task 5: Full Verification

- [ ] Run the requested pytest command (fallback to available Python if the specified interpreter is absent).
- [ ] Run `bash -n scripts/*.sh` and inspect generated schema via tests.
- [ ] Report implementation and any hardware-only limits.
