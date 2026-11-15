# Transformation Robustness Configuration Operational Guide (`conf/transformation_robustness/`)

## 1. Directory Purpose
`conf/transformation_robustness/` specifies discrete preset levels for spatial latent augmentation used during DeepDream optimization (`s05_deep_dream`) to prevent high-frequency adversarial pattern collapse.

## 2. Key Components and Files
- `level_0.yaml`: Baseline / no spatial augmentation (`jitter_max: 0`, `rotate_max: 0`, `scale_max: 1.0`).
- `level_1.yaml`: Mild spatial perturbation (`jitter_max: 1`, `rotate_max: 5`, `scale_max: 1.1`).
- `level_2.yaml`: Moderate spatial perturbation (`jitter_max: 2`, `rotate_max: 10`, `scale_max: 1.15`).
- `level_3.yaml`: Aggressive spatial perturbation (`jitter_max: 4`, `rotate_max: 15`, `scale_max: 1.2`).

## 3. Dependencies and Relationships
- Packages into Hydra namespace `# @package stages.deep_dream`.
- Consumed by `diffusion_deep_dream_research/stages/s05_deep_dream.py` to instantiate `LatentAugmenter` in `core/regularisation/latent_augumenter.py`.
- Interacts with gradient transforms (`GradientPreconditioner`, `GradientSmoother`) and TV penalty to govern optimization stability.

## 4. Interfaces and Contracts
- Must specify package directive: `# @package stages.deep_dream`.
- Required parameters:
  - `jitter_max`: Integer maximum circular pixel shift via `torch.roll`.
  - `rotate_max`: Float maximum affine rotation in degrees via `torchvision.transforms.functional.affine`.
  - `scale_max`: Float maximum affine scaling factor.

## 5. Operational Instructions for AI Agents
- **Preset Preservation**: Keep existing levels intact for benchmark comparisons with the author's paper.
- **Whole-Pipeline Evolution**: In evolutionary tuning mode, individual augmentation parameters are tuned continuously rather than via discrete presets.
- **Validation**: Test preset injection via `python main.py stage=deep_dream +transformation_robustness=level_2 --cfg job`.
