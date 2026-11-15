# Gradient Transforms Operational Guide (`diffusion_deep_dream_research/core/regularisation/gradient_transforms/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/regularisation/gradient_transforms/` implements spatial and frequency-domain filters applied directly to backpropagated gradients $\nabla_z \mathcal{L}$ prior to the AdamW optimizer step in DeepDream optimization (`s05_deep_dream`).

## 2. Key Components and Files
- `base_gradient_transform.py`: `BaseGradientTransform(BaseModel, ABC)`:
  - Base class enforcing `__call__(grad: torch.Tensor) -> torch.Tensor`.
- `gradient_preconditioning.py`: `GradientPreconditioner`:
  - Performs 2D Fourier preconditioning.
  - Generates frequency grid $f = \sqrt{X^2 + Y^2}$ and scales Fourier coefficients by $1 / (f + 1.0)$.
  - Restores spatial gradients via inverse FFT (`torch.fft.ifft2`) and renormalizes by standard deviation ratio $\sigma_{\text{original}} / \sigma_{\text{decorrelated}}$ to maintain update scale while suppressing high frequencies.
- `gradient_smoothing.py`: `GradientSmoother`:
  - Applies Gaussian spatial blurring (`torchvision.transforms.functional.gaussian_blur`) to gradients.
  - Dynamically updates Gaussian bandwidth $\sigma$ with linear decay from `sigma_start` to `sigma_end` across optimization steps.

## 3. Dependencies and Relationships
- Subclasses `pydantic.BaseModel` with `ConfigDict(arbitrary_types_allowed=True)`.
- Uses PyTorch Fast Fourier Transforms (`torch.fft`) and torchvision functional blur.
- Instantiated and invoked in `stages/s05_deep_dream.py`.

## 4. Interfaces and Contracts
- Call contract: Takes gradient tensor `grad` of shape `(batch, channels, height, width)`, returns filtered tensor of identical shape, device, and dtype.
- `GradientSmoother.update_current_step(step: int)` must be invoked before each optimization step.

## 5. Operational Instructions for AI Agents
- **Avoid Division by Zero**: `GradientPreconditioner` includes a $1e-8$ epsilon in standard deviation renormalization. Preserve this guard.
- **Device Alignment**: Ensure Fourier scale grid `_scale` in `GradientPreconditioner` is initialized on the active accelerator device.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.core.regularisation.gradient_transforms.gradient_preconditioning import GradientPreconditioner; p = GradientPreconditioner(latent_height=64, latent_width=64, device='cpu')"` to verify.
