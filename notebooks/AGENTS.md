# Notebooks Operational Guide (`notebooks/`)

## 1. Directory Purpose
`notebooks/` contains interactive Jupyter notebooks illustrating pipeline usage, demonstrating `HookedModelWrapper` APIs, and providing visual sanity checks for feature capture and steering.

## 2. Key Components and Files
- `hooked_model_wrapper_example.ipynb`:
  - Demonstrates loading `CompVis/stable-diffusion-v1-4` with Diffusers.
  - Demonstrates loading an SAE checkpoint via `Sae.load_from_disk`.
  - Instantiates `HookedModelWrapper.from_sae`.
  - Executes sample generations with `steer()` and plots comparative before/after steering images.

## 3. Dependencies and Relationships
- Consumes `diffusion_deep_dream_research.core.model.hooked_model_wrapper`.
- Depends on `jupyter`, `ipykernel`, `matplotlib`, and `PIL`.
- Loads assets downloaded via `s00_provision`.

## 4. Interfaces and Contracts
- Interactive presentation format. Outputs inline rendered images and logs.

## 5. Operational Instructions for AI Agents
- **Do Not Clear or Overwrite Notebook Outputs**: Unless explicitly requested, preserve executed cell outputs in tracked notebooks.
- **Environment Kernels**: When testing notebooks, ensure the active Python kernel points to the project virtual environment (`diffusion-deep-dream-research-env`).
- **Headless Execution**: Do not execute interactive notebooks in automated headless CI environments without `nbconvert --execute`.
