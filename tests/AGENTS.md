# Test Suite Operational Guide (`tests/`)

## 1. Directory Purpose
`tests/` contains automated unit tests and mock implementations validating the functionality of forward hooks, model wrappers, regularizers, and SAE abstractions.

## 2. Key Components and Files
- `hooks/`:
  - `test_capture_hook.py`: Unit tests validating activation capture, spatial pooling, raw vs encoded modes, detached tensors, and early exit behavior.
  - `test_steering_hook.py`: Unit tests validating channel steering and vector steering across specified timesteps.
- `mocks/`:
  - `mock_sae.py`: `MockSae(Sae)`: Identity mock Sparse Autoencoder providing `W_enc`, `W_dec`, `b_dec`, `pre_acts`, and `select_topk` for deterministic unit testing without external checkpoint downloads.

## 3. Dependencies and Relationships
- Uses `pytest` as the test runner with `jaxtyping` plugin.
- Direct imports from `diffusion_deep_dream_research.core.hooks` and `diffusion_deep_dream_research.core.model`.
- Submodule notice: Tests currently import `from submodules.SAeUron.SAE.sae import Sae`. In environments where `submodules/SAeUron` is not initialized, test discovery fails with `ModuleNotFoundError: No module named 'submodules'`.

## 4. Interfaces and Contracts
- Pytest standard conventions: test files named `test_*.py`, test classes named `Test*`, test functions named `test_*`.
- Unit tests use `unittest.mock.MagicMock` to simulate `ModifiedDiffusionPipelineAdapter` and `pipe.unet`.

## 5. Operational Instructions for AI Agents
- **Running Tests**: Run `pytest tests/` to execute all tests.
- **Submodule Mocking**: When running tests in worktrees without `submodules/SAeUron` checked out, introduce a lightweight first-party mock or fallback import for `Sae` to enable test execution.
- **Behavior-Based Testing**: Always test expected behavior and invariants (shapes, dtypes, numerical values) rather than private implementation details.
