# Latent Penalties Operational Guide (`diffusion_deep_dream_research/core/regularisation/penalties/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/regularisation/penalties/` provides penalty loss terms added to the DeepDream activation maximization objective to keep optimized latent representations within the valid generative prior manifold of the VAE.

## 2. Key Components and Files
- `base_penalty.py`: `BasePenalty(BaseModel, ABC)`:
  - Base class defining scalar penalty weight multiplier: `__call__(latents) -> weight * compute_penalty(latents)`.
- `total_variation_penalty.py`: `TotalVariationPenalty`:
  - Computes spatial Total Variation (TV) across adjacent vertical and horizontal latent pixels:
    $$\mathcal{L}_{\text{TV}} = \text{mean}(|z_{:,:,1:,:} - z_{:,:,-1,:}|) + \text{mean}(|z_{:,:,:,1:} - z_{:,:,:,-1}|)$$
  - Prevents checkerboard grid patterns and high-frequency noise.
- `range_penalty.py`: `RangePenalty`:
  - Applies quadratic penalty to latent activations exceeding threshold (typically 3.0 standard deviations):
    $$\mathcal{L}_{\text{range}} = \text{mean}(\text{ReLU}(|z| - \text{threshold})^2)$$
  - Prevents extreme latent outliers from causing VAE decoder color blowouts.
- `moment_penalty.py`: `MomentPenalty`:
  - Encourages latent distributions to match standard Gaussian statistics ($\mu = 0, \sigma = 1$):
    $$\mathcal{L}_{\text{moment}} = \|\text{mean}(z)\| + \|\text{std}(z) - 1.0\|$$
  - Crucial when optimizing SAE features without priors to maintain realistic global contrast.

## 3. Dependencies and Relationships
- Subclasses `pydantic.BaseModel` with `ConfigDict(arbitrary_types_allowed=True)`.
- Consumed by `stages/s05_deep_dream.py`.
- Penalty weights are configured in `conf/stages/deep_dream.yaml` and resolved for SAE vs raw channels via `utils.config_utils.resolve_sae_config`.

## 4. Interfaces and Contracts
- Signature: `compute_penalty(self, latents: torch.Tensor) -> torch.Tensor` returning a differentiable scalar tensor.
- Multiplied automatically by `self.weight` in `__call__`.

## 5. Operational Instructions for AI Agents
- **Channel Invariance**: For FLUX.2 latents ($C=32$ vs $C=4$), ensure penalty reductions (`mean` vs `sum`) retain expected gradient magnitudes.
- **Differentiability**: Ensure all penalty computations preserve the autograd graph for backward passes during gradient ascent.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.core.regularisation.penalties.total_variation_penalty import TotalVariationPenalty; p = TotalVariationPenalty(weight=0.5); import torch; print(p(torch.randn(1, 4, 64, 64)))"` to confirm execution.
