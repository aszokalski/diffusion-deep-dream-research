# Pipeline Stages Operational Guide (`diffusion_deep_dream_research/stages/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/stages/` implements the seven core pipeline execution stages (s00 through s06). Each module exposes a single entrypoint function `run_<stage_name>(config: ExperimentConfig)` that receives validated configuration, distributes execution via PyTorch Lightning Fabric where appropriate, writes checkpointed artifacts with `.done` markers, and logs status.

## 2. Key Components and Files
- `s00_provision.py`: `run_provision(config)`:
  - Downloads model checkpoints and datasets from Hugging Face or Google Drive into `${assets_dir}`.
- `s01_capture.py`: `run_capture(config)`:
  - Distributed generation over `UniquePromptDataset` using Fabric (`strategy="ddp"`).
  - Captures raw and SAE-encoded target layer activations across timesteps.
  - Saves `prompts.json`, sample PNGs, and `capture_{raw,encoded}.safetensors` per batch.
- `s02_timestep_analysis.py`: `run_timestep_analysis(config)`:
  - Reads stage s01 tensors, computes top-k activation frequency matrix and max activation curves per channel.
  - Interpolates curves over $t \in [0, 1000]$ and extracts activity peaks via `scipy.signal.find_peaks`.
  - Outputs `active_timesteps{_sae}.json`, `activity_peaks{_sae}.json`, and `frequency_in_top_k_sorted_timesteps_max_activation{_sae}.pkl`.
- `s03_plots.py`: `run_plots(config)`:
  - Generates multi-panel animated GIF/PNG diagnostic plots for active channels.
- `s04_prior.py`: `run_prior(config)`:
  - Generates steered unconditional visual priors ($c = \emptyset$) using `VectorSteeringHook` or `ChannelSteeringHook`.
  - Saves `prior_image_{j:04d}.png` and `prior_latent_{j:04d}.safetensors` per channel.
- `s05_deep_dream.py`: `run_deep_dream(config)`:
  - Performs Latent Visualization by Optimization (LVO) with AdamW gradient ascent.
  - Combines activation loss, latent penalties (`TotalVariation`, `Range`, `Moment`), gradient preconditioning, and Gaussian smoothing.
  - Outputs `deep_dream_image_{j:04d}.png`, `deep_dream_latent_{j:04d}.safetensors`, and `stats.json`.
- `s06_representation.py`: `run_representation(config)`:
  - Bundles outputs into per-channel pickled data structures (`channel_{id:05d}.pkl`) and `index_metadata.pkl` for UI inspection.

## 3. Dependencies and Relationships
- Invoked dynamically by `main.py` via the `stages` dictionary.
- Depends on `core/data`, `core/hooks`, `core/model`, `core/regularisation`, and `utils/`.
- Stages form an acyclic lineage: $s00 \rightarrow s01 \rightarrow s02 \rightarrow (s03, s04 \rightarrow s05) \rightarrow s06$.

## 4. Interfaces and Contracts
- Entrypoint contract: `def run_<stage_name>(config: ExperimentConfig) -> None`.
- Resumability: Distributed stages (`s01`, `s04`, `s05`) check for `.done` files to safely resume interrupted multirun jobs without repeating work.
- Config resolution: Uses `utils.config_utils.resolve_sae_config(config.stage_config, config.use_sae)` to swap `_sae` fields into active parameters.

## 5. Operational Instructions for AI Agents
- **Fault Tolerance**: Respect `.done` markers. Do not delete `.done` markers unless performing an intentional clean recalculation.
- **Fabric Distributed Safety**: Always barrier ranks with `fabric.barrier()` before aggregating artifacts across ranks.
- **Stage Isolation**: Stages must not directly import or invoke other stages. All inter-stage communication must occur via output files and Hydra paths.
