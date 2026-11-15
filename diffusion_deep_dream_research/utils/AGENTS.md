# Utilities Operational Guide (`diffusion_deep_dream_research/utils/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/utils/` contains helper functions, data readers, tensor manipulation primitives, and distributed logging infrastructure supporting all pipeline stages.

## 2. Key Components and Files
- `torch_utils.py`:
  - `reshape_to_batch_spatial_channels(module, activations)`: Standardizes module activation tensors to `(batch_size, spatial_tokens, channels)`.
  - `restore_from_batch_spatial_channels(module, activations, original_shape)`: Inverse operation restoring original tensor layout.
  - `get_dtype()`: Returns `torch.float16` for CUDA or `torch.float32` for CPU.
  - `generate_random_priors_from_seeds()`: Seeds generator for deterministic Gaussian latent initialization.
- `config_utils.py`:
  - `resolve_sae_config(config)`: Dynamically swaps any field ending in `_sae` into the active parameter name.
- `logging.py`:
  - `setup_distributed_logging(global_rank)`: Configures loguru to log cleanly across multi-GPU / multi-node distributed jobs.
- `path_utils.py`: Path manipulation and output directory validation.
- `capture_results_reading_utils.py`: Reads safetensors and metadata from stage s01 directories.
- `prior_results_reading_utils.py`: Loads prior latents and images from stage s04 directories.
- `deep_dream_results_reading_utils.py`: Reads DeepDream optimization outputs and statistics from stage s05.

## 3. Dependencies and Relationships
- Uses `torch`, `diffusers`, `pydantic`, `loguru`, and `safetensors`.
- Imported across all pipeline stages (`s01` through `s06`) and core hooks.

## 4. Interfaces and Contracts
- Tensor reshaping functions must strictly handle `(B, S, C)` and `(B, C, H, W)` tensors without data corruption.
- Reading utilities must gracefully handle missing files and return typed dictionaries or generators.

## 5. Operational Instructions for AI Agents
- **Extending for FLUX.2**: Extend `reshape_to_batch_spatial_channels` in `torch_utils.py` to support `Flux2Transformer2DModel` sequence outputs `(B, S, D)` where $S = S_{\text{txt}} + S_{\text{img}}$, including slicing functions.
- **Pure Functions**: Keep utility methods pure and stateless without side-effects.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.utils.config_utils import resolve_sae_config"` to verify imports.
