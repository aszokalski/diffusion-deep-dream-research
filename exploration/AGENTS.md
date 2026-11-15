# Exploration Directory Operational Guide (`exploration/`)

## 1. Directory Purpose
`exploration/` serves as an archival scratchpad containing initial research scripts, experimental prototypes, and architectural sanity checks developed during the initial conception of the project (arXiv:2605.08218).

## 2. Key Components and Subdirectories
- `README.md`: Explains that exploration scripts are archival scratchpads excluded from Ruff/Ty linting.
- `01-stable-diffusion-1-5-archtecture/`: Prototyping UNet attention layer interception.
- `02-lucent/`: Experiments with Lucent feature visualization porting to diffusion latents.
- `03-entangled-deep-dream/`: Early unconstrained DeepDream activation maximization experiments.
- `04-entangled-steering/`: Early activation steering without SAEs.
- `05-entangled-prior-deep-dream/`: Experiments evaluating steered prior latents as optimization starting points.
- `06-entangled-timestep-analysis/`: Early activation frequency analysis across diffusion timesteps.
- `07-sae-deep-dream/`:
  - `sae_deep_dream.py`: Self-contained standalone implementation of `SaeConfig`, `Sae` (TopK/ReLU Sparse Autoencoder), and DeepDream optimization on SD 1.4 without requiring external submodule checkouts.

## 3. Dependencies and Relationships
- Not part of the production package `diffusion_deep_dream_research`.
- Excluded from static type checking and automated unit testing.
- Serves as a vital reference implementation for the internal mathematical structure of SAeUron TopK SAEs (`sae_deep_dream.py:46-149`).

## 4. Interfaces and Contracts
- No formal interface contracts. Scripts in this folder are intended for manual, one-off execution.

## 5. Operational Instructions for AI Agents
- **Archival Immutability**: Do NOT modify or refactor scripts in `exploration/`. They document historical research progression.
- **Reference Material**: Consult `07-sae-deep-dream/sae_deep_dream.py` for exact mathematical formulations of decoder bias subtraction ($x - b_{\text{dec}}$), unit normalization of $W_{\text{dec}}$, and TopK latent selection.
- **Do Not Import into Production**: Never import modules from `exploration/` into `diffusion_deep_dream_research/`.
