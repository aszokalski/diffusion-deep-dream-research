# Configuration Root Operational Guide (`conf/`)

## 1. Directory Purpose
`conf/` contains declarative Hydra configuration files governing all experiments, models, datasets, infrastructure targets, and pipeline stages. It separates experiment hyperparameter specifications from Python code execution.

## 2. Key Components and Files
- `conf/config.yaml`: The master configuration file establishing Hydra defaults:
  - `base_config`: Schema backing from `diffusion_deep_dream_research.config.config_schema.ExperimentConfig`.
  - Default models: `stable_diffusion_v_1_4`, `saeuron`, `style50`.
  - Default dataset: `unlearn_canvas`.
  - Default stages: `provision`, `capture`, `timestep_analysis`, `plots`, `prior`, `deep_dream`, `representation`.
  - Default infrastructure: `athena` (Slurm cluster).
  - Global variables: `project_name`, `experiment_name`, `model_to_analyse`, `target_layer_name`, `sae`, `use_sae`, `stage`.
  - Output directory format definitions for single runs and sweeps.
- Subdirectories:
  - `datasets/`: Dataset source definitions and pathing.
  - `infrastructure/`: Compute resource configurations (local, athena, brev).
  - `models/`: Diffusion models, SAE checkpoints, and adapter definitions.
  - `stages/`: Stage-specific hyperparameters for s00 through s06.
  - `transformation_robustness/`: Latent augmentation and regularization presets.

## 3. Dependencies and Relationships
- Loaded dynamically by `main.py` via `@hydra.main(config_path="conf", config_name="config")`.
- Strictly mirrored and validated by Python dataclasses registered in `diffusion_deep_dream_research/config/config_schema.py`.
- Interpolates environment variables such as `data_root` and `PLG_GROUPS_STORAGE`.

## 4. Interfaces and Contracts
- **Hydra Syntax**: Uses `${...}` for OmegaConf interpolations.
- **Dynamic SAE Overrides**: Any key suffixed with `_sae` (e.g., `steer_strength_scale_sae`, `total_variation_penalty_weight_sae`) is dynamically resolved by `utils/config_utils.py:resolve_sae_config` when `use_sae: true`.
- **Validation**: Every configuration option must correspond to a field in `ExperimentConfig` or registered `StageConfig` subclasses.

## 5. Operational Instructions for AI Agents
- **No Manual Mutation of Tracked YAMLs**: Never modify existing YAML files directly without explicit milestone clearance.
- **Adding New Configurations**: Add modular configuration files in corresponding subdirectories (e.g. `conf/infrastructure/brev.yaml`, `conf/models/flux2_klein_4b.yaml`).
- **Verifying Schema**: Test newly added YAMLs by running `python main.py <group>=<name> --cfg job` to inspect resolved configuration without executing compute.
