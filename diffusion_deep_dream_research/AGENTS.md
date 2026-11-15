# Core Package Operational Guide (`diffusion_deep_dream_research/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/` is the primary Python application package implementing the diffusion mechanistic interpretability engine, hook abstractions, regularizers, pipeline stages, and serialization utilities.

## 2. Key Components and Files
- `root.py`: Root path resolver (`get_project_root()`), locating the workspace directory dynamically without hardcoded absolute paths.
- `config/`: Hydra configuration schema definitions and registration logic (`config_schema.py`).
- `core/`: Fundamental domain abstractions:
  - `data/`: Dataset loaders (`UniquePromptDataset`, `IndexDataset`).
  - `hooks/`: PyTorch execution hook abstractions (`CaptureHook`, `SteeringHook`, `BaseHook`).
  - `model/`: Pipeline adapter (`ModifiedDiffusionPipelineAdapter`) and `HookedModelWrapper`.
  - `regularisation/`: Latent augmenters, gradient preconditioning, smoothing, and loss penalties.
- `stages/`: Standalone executable pipeline stages (`s00_provision` to `s06_representation`).
- `utils/`: Data readers, serialization, logging, and PyTorch tensor reshaping utilities.

## 3. Dependencies and Relationships
- Bound to `conf/` via Hydra config store.
- Invoked by root `main.py`.
- Third-party dependencies: `torch`, `diffusers`, `lightning` (Fabric), `pydantic`, `hydra-core`, `omegaconf`, `safetensors`, `scipy`, `imageio`, `loguru`.

## 4. Interfaces and Contracts
- **Clean Separation**: Subpackages do not perform cross-stage mutations. Stages import strictly from `core/`, `config/`, and `utils/`.
- **Typing & Linting**: Code follows strict static typing with Pydantic and dataclasses; jaxtyping is enabled in tests.
- **Root Resolution**: All workspace-relative filesystem lookups MUST use `get_project_root()`.

## 5. Operational Instructions for AI Agents
- **Do Not Move `root.py`**: As stated in its docstring, moving `root.py` breaks project root path resolution.
- **Maintain Modular Boundaries**: Never import stage scripts into `core/`. Core modules must remain purely functional and reusable.
- **Verification**: Run `python -c "import diffusion_deep_dream_research; print('Package imported successfully')"` to verify package pathing.
