# Interpretability Metric Configurations (`conf/metric/`)

## 1. Directory Purpose
Hydra config group defining pluggable `BaseInterpretabilityMetric` / `InterpretabilityEvaluator` presets instantiated via `_target_`.

## 2. Available Presets
- `tiered_t2.yaml` (default): `TieredGatedInterpretabilityEvaluator(max_tier=2)` — Tier 1 FFT/TV gate + Tier 2 `dinov2_vitl14` cross-seed coherence.
- `tiered_t1.yaml`: `TieredGatedInterpretabilityEvaluator(max_tier=1)` — Tier 1 spectral/TV gate only.
- `tiered_t3.yaml`: `TieredGatedInterpretabilityEvaluator(max_tier=3)` — Full 3-tier pipeline with VLM judge.
- `spectral.yaml`: `SpectralInterpretabilityMetric` — Non-tiered FFT/TV + cross-seed pixel diversity.
- `mock.yaml`: `MockInterpretabilityEvaluator` — Deterministic offline evaluator for CI/tests.

## 3. Adding & Switching Metrics
- Add `<my_metric>.yaml` with `_target_: <module.ClassName>` (subclassing `BaseInterpretabilityMetric`) and constructor kwargs.
- Switch via CLI: `python main.py stage=evolution metric=<my_metric>` or sweep `--multirun metric=mock,spectral,tiered_t2`.
