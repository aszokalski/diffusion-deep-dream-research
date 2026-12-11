# Whole-Pipeline Evolutionary Optimization Guide (`diffusion_deep_dream_research/core/evolution/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/evolution/` implements the Stage 2 14-dimensional whole-pipeline genome and epistasis-aware multi-objective NSGA-II optimizer specified in `research/09_WHOLE_PIPELINE_EVOLUTIONARY_TUNING.md`. It jointly optimizes Phase 1 (`s04_prior`) steering parameters and Phase 2 (`s05_deep_dream`) optimization/regularisation parameters against three competing objectives: interpretability, compute cost, and cross-seed diversity.

## 2. Key Components and Files
- `genome.py`:
  - `STEER_TIMESTEPS_MODES`: Supported timestep steering strategies (`"active_timesteps"`, `"activity_peaks"`, `"all_timesteps"`).
  - `WholePipelineGenome`: 14D dataclass (4 `s04_prior` dims + 10 `s05_deep_dream` dims) providing normalized unit-hypercube encoding (`to_vector` / `from_vector`), domain-respecting random sampling (`sample_random`), Stage 1 SD 1.4 baseline (`default_sd14`), JSON serialization (`to_dict` / `from_dict`), compute estimation (`estimate_compute_cost`), and non-mutating Hydra stage override translation (`to_stage_overrides`).
- `nsga2.py`:
  - Data models: `Individual`, `NSGA2Config`, `EvolutionRunResult`.
  - Pure multi-objective primitives: `fast_non_dominated_sort`, `assign_crowding_distance`, exact 3D Z-sweep `compute_hypervolume_3d`, and min-max utopia-distance `select_knee_point`.
  - Epistasis-aware variation operators: `rotated_de_crossover` (Front-1 covariance eigendecomposition with safe fallback), `pcx_crossover` (Parent-Centric Crossover), `sbx_crossover`, and bounded `polynomial_mutation`.
  - `NSGA2Optimizer`: Elitist $(\mu + \mu)$ NSGA-II loop with deterministic per-generation RNG seeding, atomic per-individual JSONL checkpointing (`flush()` + `os.fsync()`), and crash-safe mid-generation resume.
- `__init__.py`: Re-exports the complete public contract for downstream stages (`s08_evolution.py`) and tests.

## 3. Dependencies and Relationships
- Depends strictly on Python stdlib and `numpy` (zero dependency on `pymoo`, Hydra, PyTorch, or higher-level `stages/`).
- Consumed by `diffusion_deep_dream_research/stages/s08_evolution.py`.
- Verified by `tests/evolution/test_evolution.py`.

## 4. Interfaces and Contracts
- **Unit-Hypercube Representation**: `WholePipelineGenome.to_vector()` returns a `float64` array of shape `(14,)` in `[0.0, 1.0]`. `from_vector()` clamps inputs to `[0.0, 1.0]` and enforces `gradient_smoothing_sigma_end <= gradient_smoothing_sigma_start`.
- **Objective Minimization Convention**: `Individual.objectives` is always a 3-tuple of minimized objectives `(-interpretability, compute_cost, -diversity)` evaluated against default hypervolume reference point `(0.0, 350.0, 0.0)`.
- **Atomic Resume Contract**: `NSGA2Optimizer.run(..., history_path=..., resume=True)` flushes and fsyncs every individual to JSONL immediately upon evaluation and reconstructs population state without re-evaluating completed candidates on restart.

## 5. Operational Instructions for AI Agents
- **Strict Decoupling**: Keep this subpackage independent of Hydra configs, model pipelines, and third-party evolutionary libraries (`pymoo`).
- **Immutability**: `to_stage_overrides(..., max_num_steps=..., max_prior_steps=...)` must never mutate the genome instance.
- **Verification**: Run `ruff check diffusion_deep_dream_research/core/evolution tests/evolution` and `MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH=. pytest tests/evolution/ -v` after any modification.
