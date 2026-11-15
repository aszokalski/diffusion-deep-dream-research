# Model Wrapper & Pipeline Adapter Operational Guide (`diffusion_deep_dream_research/core/model/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/model/` provides pipeline instrumentation and high-level model wrapper interfaces that encapsulate Diffusers pipelines, attach forward hooks, manage prompt embeddings, and execute feature activation maximization.

## 2. Key Components and Files
- `modified_diffusion_pipeline_adapter.py`:
  - `ModifiedDiffusionPipelineAdapter(pipe: DiffusionPipeline)`:
  - Intercepts `pipe.unet.forward` to record `pipe.unet.current_timestep = timestep`.
  - Disables safety checker (`pipe.safety_checker = None`).
  - Hardcodes discrete scheduling timesteps to 50 (`pipe.scheduler.set_timesteps(50)`).
  - Exposes underlying pipeline via `.pipe` property.
- `hooked_model_wrapper.py`:
  - `HookedModelWrapper(nn.Module)`:
  - Classmethods: `from_layer(pipe, target_layer_name)` and `from_sae(pipe, target_layer_name, sae)`.
  - Methods:
    - `forward(prompts, num_images_per_prompt, seeds, output_type)`: Generates standard images/latents.
    - `forward_with_capture(prompts, timesteps, ...)`: Generates samples while capturing layer activations.
    - `steer(prompts, strength, timesteps, channel, ...)`: Generates samples with steered activations.
    - `activation(z, channel, timestep)`: Executes target activation computation for DeepDream gradient ascent using `_empty_embeddings(batch_size)` and `EarlyExit`.

## 3. Dependencies and Relationships
- Encapsulates `diffusers.DiffusionPipeline`.
- Depends on `CaptureHookFactory` and `SteeringHookFactory` from `core/hooks/`.
- Uses `submodules.SAeUron.SAE.sae.Sae` for SAE loading and steering dictionary vectors.
- Consumed by stages `s01_capture`, `s04_prior`, and `s05_deep_dream`.

## 4. Interfaces and Contracts
- **Activation Maximization Protocol**: `activation(z, channel, timestep) -> torch.Tensor` returns a scalar mean activation for the target channel/feature under unconditional prompt embeddings (`prompt=""`).
- **Target Layer Resolution**: `dict(pipe.unet.named_modules()).get(target_layer_name)` resolves target layer submodules.

## 5. Operational Instructions for AI Agents
- **Decoupling from UNet**: Notice that lines 44–47 and 66–69 in `hooked_model_wrapper.py` and lines 17–36 in `modified_diffusion_pipeline_adapter.py` assume `pipe.unet`. For FLUX.2-klein-base-4B, implement a generalized adapter supporting `pipe.transformer` and continuous flow-matching timesteps without breaking backward compatibility for UNet pipelines.
- **Empty Embeddings**: Remember that `_empty_embeddings` operates unconditionally. DeepDream optimization runs strictly in unconditional mode.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.core.model.hooked_model_wrapper import HookedModelWrapper"` to verify imports.
