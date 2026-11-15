# Core Engine Operational Guide (`diffusion_deep_dream_research/core/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/` contains the fundamental domain primitives of the diffusion interpretability framework: data iteration, forward hook abstractions, model pipeline adapters, and latent regularisation/gradient transforms.

## 2. Key Components and Subpackages
- `data/`: Dataset management for unique prompts and rank sharding (`UniquePromptDataset`, `IndexDataset`).
- `hooks/`: PyTorch hook execution infrastructure (`BaseHook`, `CaptureHook`, `SteeringHook`, `create_target_hook_context`, `EarlyExit`).
- `model/`: Model instrumentation and interception (`ModifiedDiffusionPipelineAdapter`, `HookedModelWrapper`).
- `regularisation/`: Loss penalties, gradient preconditioning, Gaussian smoothing, and spatial augmenters.

## 3. Dependencies and Relationships
- Relies on PyTorch (`torch`, `torch.nn`), torchvision transforms, and Hugging Face `diffusers`.
- Submodules: SAeUron submodule contract for Sparse Autoencoder loading.
- Consumed by pipeline stages in `diffusion_deep_dream_research/stages/`.
- Tested in `tests/hooks/` and `tests/mocks/`.

## 4. Interfaces and Contracts
- **Stateless Execution**: Core primitives avoid internal mutable global state. Hooks store results per forward pass and clean up via Python context managers.
- **Model Agnosticism**: Target modules must expose PyTorch forward hooks. Slicing and tensor manipulation are standardized via `utils/torch_utils.py`.

## 5. Operational Instructions for AI Agents
- **Strict Decoupling**: Core modules must never depend on higher-level stages or Hydra configurations.
- **Unit Testing**: Any changes or extensions to `core/` must be accompanied by unit tests in `tests/`.
- **Backward Compatibility**: Maintain the existing UNet pipeline adapter interfaces while introducing generalized transformer adapters.
