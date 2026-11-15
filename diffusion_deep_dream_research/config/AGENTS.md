# Configuration Schema Operational Guide (`diffusion_deep_dream_research/config/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/config/` houses the programmatic schema definitions and ConfigStore registration mechanisms that statically validate all Hydra YAML configurations at startup.

## 2. Key Components and Files
- `config_schema.py`: Primary schema declaration module containing:
  - Enums: `AssetSourceType` (`huggingface`, `gdrive`), `AssetType` (`model`, `dataset`), `Stage` (`provision`, `capture`, `timestep_analysis`, `plots`, `prior`, `deep_dream`, `representation`), `Timesteps` (`active_timesteps`, `all_timesteps`, `activity_peaks`).
  - Dataclasses: `AssetConfig`, `StageConfig`, `ProvisionStageConfig`, `CaptureStageConfig`, `TimestepAnalysisStageConfig`, `PlotsStageConfig`, `PriorStageConfig`, `DeepDreamStageConfig`, `RepresentationStageConfig`, `FabricConfig`, and `ExperimentConfig`.
  - Registration: `register_configs()` registering schemas with Hydra's `ConfigStore.instance()`.

## 3. Dependencies and Relationships
- Imports `get_project_root` from `diffusion_deep_dream_research.root`.
- Called by `main.py:26` (`register_configs()`) before Hydra initialization.
- Validates every YAML node loaded from `conf/`.

## 4. Interfaces and Contracts
- All config classes are standard `@dataclass` definitions utilizing `omegaconf.MISSING` for mandatory fields.
- Polymorphic stage configurations: `ExperimentConfig.stage_config` resolves dynamically to `${stages.${stage}}`.
- Any new stage added to the pipeline (e.g. `s07_train_sae`) must be registered in the `Stage` enum and added to `ConfigStore` via `register_configs()`.

## 5. Operational Instructions for AI Agents
- **Sync with YAML**: Any addition or modification to files under `conf/` must have a corresponding typed field in `config_schema.py`.
- **Validation**: Verify registration and schemas by running:
  `python -c "from diffusion_deep_dream_research.config.config_schema import register_configs, ExperimentConfig; register_configs()"`
- **Immutable Core**: Do not remove existing fields to avoid breaking legacy stage YAMLs.
