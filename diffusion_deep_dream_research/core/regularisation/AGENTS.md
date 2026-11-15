# Latent Regularisation Operational Guide (`diffusion_deep_dream_research/core/regularisation/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/regularisation/` contains spatial augmentation tools, gradient post-processing transformations, and loss penalty regularizers applied during DeepDream optimization (`s05_deep_dream`) to restrict latent trajectories to valid natural image manifolds.

## 2. Key Components and Subpackages
- `latent_augumenter.py`: `LatentAugmenter`:
  - Applies random circular translation shifts (`torch.roll`) bounded by `jitter_max`.
  - Applies random affine rotations bounded by `[-rotate_max, rotate_max]` and scalings in `[1.0, scale_max]` via `torchvision.transforms.functional.affine`.
- `gradient_transforms/`: Frequency-domain and spatial gradient conditioners (`GradientPreconditioner`, `GradientSmoother`).
- `penalties/`: Loss functions penalizing high-frequency spatial variation and outlier amplitudes (`TotalVariationPenalty`, `RangePenalty`, `MomentPenalty`).

## 3. Dependencies and Relationships
- Uses PyTorch (`torch`, `torch.fft`) and torchvision functional transforms.
- Submodules implement `BaseGradientTransform` and `BasePenalty`.
- Consumed directly by `stages/s05_deep_dream.py` inside the AdamW optimization loop.

## 4. Interfaces and Contracts
- **Augmentation Signature**: `LatentAugmenter.__call__(latents: torch.Tensor) -> torch.Tensor` preserving tensor shape and dtype.
- **Combined Regularisation in DeepDream**:
  $$\text{Loss} = - \text{Activation} + \sum_{p} \lambda_p \mathcal{L}_p(\text{latents})$$
  followed by gradient transforms:
  $$\nabla z \leftarrow \text{Smooth}(\text{Precondition}(\nabla z))$$

## 5. Operational Instructions for AI Agents
- **Preserve Augmenter Types**: Ensure `torchvision.transforms.functional.affine` arguments match the pinned torchvision version.
- **DiT Latent Scaling**: Note that FLUX.2 latents possess 32 latent channels (packed to 128) vs 4 channels in SD 1.4; penalty weights and gradient normalizers must scale accordingly.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.core.regularisation.latent_augumenter import LatentAugmenter; aug = LatentAugmenter(); import torch; t = aug(torch.randn(1, 4, 64, 64))"` to confirm operation.
