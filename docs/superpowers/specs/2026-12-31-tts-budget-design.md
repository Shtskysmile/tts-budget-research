# TTS Budget Research Codebase Design

## Intent
Build a reproducible, zero-leakage, single-model test-time scaling benchmark for adaptive reasoning budgets, verification, and CoT compression across GSM8K, MATH-500, and ARC-C.

## Goals and constraints
Implement the package APIs, compatible inference primitives, baseline/candidate methods, calibration, schema-exact telemetry, CLI, Ascend 910B2 launch scripts, and CPU tests from `docs/survey_and_plan.md` and `docs/telemetry_spec.md`. Keep hardware paths configurable, load models locally, preserve left-padding correctness, and keep logs concise. Full benchmark scripts must provide three seeds, requested model families, and all ablations.

## Approaches
1. Build a thin mock-only scaffold: fast, but would not support real inference or useful hardware runs.
2. Implement cohesive modules around a shared inference engine with deterministic dataset, parsing, telemetry, and CLI interfaces: moderate scope and supports CPU validation plus NPU/CUDA use. **Selected** because the user requests a working research codebase and specifies those interfaces.
3. Implement every method as a separate standalone runner: easy to prototype, but duplicates inference and weakens telemetry comparability.

## Architecture
`datasets.py` normalizes local/remote benchmark records and leakage checks. `engine.py` owns HF model loading, KV operations, and vectorized telemetry. `methods.py` expresses policies through shared generation primitives. `parsing.py`, `calibration.py`, and `telemetry.py` own answer metrics, calibration, and output artifacts. `cli.py` provides local and remote commands; shell scripts orchestrate parallel NPUs.

## Review focus
- Padding and cache alignment: test batched-vs-single logits and compaction parity.
- Local fixture compatibility and official denominator guards: test small fixtures and bypass assertions under `--limit`.
- Calibration leakage: test normalized text hashing and split separation.
- Exact telemetry artifact/schema: validate all four outputs and error labels.
- Hardware unavailability: ensure CPU import and CLI paths do not import NPU-only modules eagerly.
