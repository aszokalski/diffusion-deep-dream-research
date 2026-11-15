# Stages Configuration Operational Guide (`conf/stages/`)

## 1. Directory Purpose
`conf/stages/` provides hyperparameter specifications and dependency linkages for each individual pipeline stage (`provision`, `capture`, `timestep_analysis`, `plots`, `prior`, `deep_dream`, `representation`).

## 2. Key Components and Files
- `provision.yaml`: Stage s00 asset provisioning configuration.
- `capture.yaml`: Stage s01 activation capture parameters (`num_images_per_prompt: 5`, `batch_size: 1`, `num_workers: 1`, `dev_n_prompts`).
- `timestep_analysis.yaml`: Stage s02 activation frequency and peak detection parameters (`top_k: 20`, `total_timesteps: 1000`, `peak_threshold: 0`, `peak_separation: 100`, `top_peak_count: 3`).
- `plots.yaml`: Stage s03 GIF/PNG plot generation settings (`frame_duration: 0.1`).
- `prior.yaml`: Stage s04 unconditioned steering parameters (`steer_strength_scale: 50`, `steer_strength_scale_sae: 500`, `timesteps: active_timesteps`, `seeds`).
- `deep_dream.yaml`: Stage s05 optimization hyperparameters:
  - Optimizer: `learning_rate: 0.05`, `num_steps: 100`.
  - Penalties: `total_variation_penalty_weight: 0.5` (raw) / `0` (SAE), `range_penalty_weight: 0.5`, `moment_penalty_weight: 0.0` (raw) / `0.5` (SAE).
  - Regularisation: `jitter_max: 1`, `rotate_max: 5`, `scale_max: 1.1`, `use_gradient_spectral_filtering: true`.
- `representation.yaml`: Stage s06 data aggregation and indexing paths.
- Target additions:
  - `train_sae.yaml`: Stage s07 isolated TopK/JumpReLU SAE training parameters.
  - `evolutionary_tuning.yaml`: Joint whole-pipeline evolutionary search parameters.

## 3. Dependencies and Relationships
- Each file binds to its corresponding schema in `diffusion_deep_dream_research.config.config_schema`:
  - `defaults: [- <stage>_schema, - _self_]`
- Stages form an acyclic dependency graph:
  - `s02` references `capture_results_dir` from `s01`.
  - `s03`, `s04`, `s05` reference `timestep_analysis_results_dir` from `s02`.
  - `s05` references `prior_results_dir` from `s04`.
  - `s06` references outputs from `s02`, `s04`, and `s05`.

## 4. Interfaces and Contracts
- **Dynamic SAE Resolution**: Fields ending in `_sae` override the base field when `use_sae: true` via `utils.config_utils.resolve_sae_config`.
- **Interpolation**: Inter-stage dependencies point to prior run directories (e.g., `timestep_analysis_results_dir: e0/Stage.timestep_analysis/...`).

## 5. Operational Instructions for AI Agents
- **Preserve Stage Contracts**: Do not break schema conformance when adding options.
- **Overriding Paths in CLI**: When running downstream stages, provide output paths via command line:
  `python main.py stage=deep_dream stages.deep_dream.prior_results_dir=/path/to/priors`
- **Validation**: Verify any stage config with `python main.py stage=<stage_name> --cfg job`.
