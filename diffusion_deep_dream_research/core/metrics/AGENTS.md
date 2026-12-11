# Interpretability Metrics Operational Guide (`diffusion_deep_dream_research/core/metrics/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/metrics/` implements the Stage 2 Tiered Gated Agentic Interpretability Metric defined in `research/10_AGENTIC_INTERPRETABILITY_METRIC.md`. It evaluates batches of $K$ multi-seed feature visualizations into a normalized scalar score in `[0.0, 1.0]` with full per-tier diagnostics.

## 2. Key Components and Files
- `__init__.py`: Re-exports the public metric types, evaluator implementations, and backend factory.
- `interpretability_metric.py`:
  - `EvaluatorDiagnostics`: Frozen dataclass capturing per-tier telemetry (`tier_reached`, gate flags, spectral/TV metrics, DINOv2 coherence, VLM rubric scores, and raw API payload).
  - `InterpretabilityResult`: Frozen dataclass pairing a validated `score` in `[0.0, 1.0]` with optional `diagnostics` (default `EvaluatorDiagnostics()`), optional `diversity_score` in `[0.0, 1.0]`, custom `metrics` dict, and `resolved_diversity_score()`.
  - `InterpretabilityEvaluator`: `@runtime_checkable` structural `Protocol` defining `evaluate(images, feature_id=None) -> InterpretabilityResult`.
  - `BaseInterpretabilityMetric`: Abstract base class (`ABC`) implementing `InterpretabilityEvaluator`, `__call__`, `.name`, `.to(device)` hook, and `_normalize_images` / `_to_pil_images` helpers so alternative (non-tiered) metrics can be authored cleanly.
  - `MockInterpretabilityEvaluator`: Deterministic, zero-cost, offline evaluator for local CI and fast testing.
  - `SpectralInterpretabilityMetric`: Non-tiered 2D FFT spectral + TV + pairwise pixel L2 diversity metric.
  - `TieredGatedInterpretabilityEvaluator`: Production 3-tier gated evaluator (`Tier 1` FFT/TV -> `Tier 2` `dinov2_vitl14` -> `Tier 3` VLM judge).
  - `METRIC_REGISTRY` / `register_interpretability_metric` / `list_interpretability_metrics` / `build_interpretability_evaluator(backend="mock", **kwargs)`: Extensible factory accepting registry names (`"mock"`, `"spectral"`, `"tiered_t1"`, `"tiered_t2"`, `"tiered_t3"`, `"tiered"`), Hydra config mappings (`_target_` via `conf/metric/*.yaml`), or evaluator instances.

## 3. Dependencies and Relationships
- Relies only on standard dependencies already declared in `pyproject.toml` (`torch`, `numpy`, `Pillow`, stdlib).
- Lazy `torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", trust_repo=True)` is only triggered when Tier 2 runs without a custom `dinov2_loader`.
- Consumed by `diffusion_deep_dream_research/stages/s08_evolution.py`.
- Tested in `tests/metrics/test_interpretability_metric.py`.

## 4. Interfaces and Contracts
- `evaluate(images, feature_id=None)` accepts either a `Sequence[PIL.Image.Image]` or a `torch.Tensor` of shape `(K, C, H, W)` (or `(C, H, W)`), auto-normalizing `[0, 255]` and `[-1, 1]` ranges into `[0.0, 1.0]` and sanitizing non-finite values.
- All returned `InterpretabilityResult.score` values are guaranteed finite and clamped to `[0.0, 1.0]`.
- Negative Tier 2 cosine similarities are preserved in `diagnostics.dinov2_coherence` while clamped to `[0.0, 1.0]` when computing composite scores.

## 5. Operational Instructions for AI Agents
- **Strict Decoupling**: Keep this package independent of Hydra configs and pipeline stages (`stages/`).
- **Offline Testing**: Inject `dinov2_loader` and `vlm_judge_fn` (or a mock `vlm_client`) in unit tests so `tests/metrics/` never requires network access or model downloads.
- **Verification**: Run `ruff check` and `MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH=. pytest tests/metrics/ -v` sandboxed.
