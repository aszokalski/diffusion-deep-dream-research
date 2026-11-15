# Forward Hooks Operational Guide (`diffusion_deep_dream_research/core/hooks/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/hooks/` provides PyTorch forward-hook abstractions that dynamically intercept, capture, and manipulate internal intermediate representations of diffusion models during forward passes.

## 2. Key Components and Files
- `base_hook.py`:
  - `BaseHook(ABC, BaseModel)`: Abstract base class for all hooks.
  - `EarlyExit(Exception)`: Exception caught by the hook context manager to terminate model forward passes immediately after target layer activation is recorded, avoiding unnecessary downstream computation.
  - `hook_context(target, hook)`: Context manager safely registering and deregistering hooks (`handle.remove()`).
  - `create_target_hook_context(target)`: Factory binding a target module to a reusable hook context lambda.
- `capture_hook.py`:
  - `CaptureHook`: Intercepts activations at specified timesteps, flattens spatial tokens via `reshape_to_batch_spatial_channels`, computes spatial-mean activations for raw and SAE-encoded features (`sae.pre_acts`), and stores them in `_activations[timestep]`.
  - `CaptureHookFactory`: Factory producing configured `CaptureHook` instances with or without SAE encoding.
- `steering_hook.py`:
  - `BaseSteeringHook`: Base class for activation modification.
  - `ChannelSteeringHook`: Directly adds scalar steering strength along a single native channel index.
  - `VectorSteeringHook`: Adds directional perturbation along an arbitrary vector (such as an SAE decoder dictionary atom $W_{\text{dec}}[\text{channel}]$).
  - `SteeringHookFactory`: Factory creating steering hooks for raw channels or SAE decoder atoms.

## 3. Dependencies and Relationships
- Subclasses `pydantic.BaseModel` with `ConfigDict(arbitrary_types_allowed=True)`.
- Uses `ModifiedDiffusionPipelineAdapter` to read the current trajectory timestep `pipe.unet.current_timestep`.
- Leverages `reshape_to_batch_spatial_channels` and `restore_from_batch_spatial_channels` from `utils.torch_utils`.
- Consumed by `HookedModelWrapper` in `core/model/hooked_model_wrapper.py`.

## 4. Interfaces and Contracts
- PyTorch hook signature: `__call__(self, module: nn.Module, input: Any, output: Any) -> Any`.
- `CaptureHook.get_last_activations() -> dict[int, dict[ActivationType, torch.Tensor]]`.
- Hooks must handle tuple outputs from attention blocks (`output[0]` vs `output`).

## 5. Operational Instructions for AI Agents
- **Context Manager Discipline**: Always invoke hooks through `create_target_hook_context` or `hook_context` to guarantee that hook handles are cleanly removed even if exceptions or early exits occur.
- **Handling FLUX.2 Sequences**: For FLUX single-stream blocks where image and text tokens are concatenated along dimension 1 ($S_{\text{txt}} + S_{\text{img}}$), hooks must slice out image tokens ($z[:, S_{\text{txt}}:, :]$) before computing spatial means or applying steering.
- **Unit Testing**: Test hook behavior using `tests/hooks/test_capture_hook.py` and `tests/hooks/test_steering_hook.py`.
