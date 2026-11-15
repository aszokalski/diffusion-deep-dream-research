# Comprehensive Codebase Pipeline Survey and Architectural Mapping

## 1. Observation

### 1.1 Complete Repository Directory and File Catalog
At git commit `b199b5a`, the repository `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning` contains the following tracked and active non-hidden directory hierarchy:

```
.
├── LICENSE
├── Makefile
├── README.md
├── pyproject.toml
├── main.py
├── .gitmodules
├── conf/
│   ├── config.yaml
│   ├── datasets/
│   │   └── unlearn_canvas.yaml
│   ├── infrastructure/
│   │   ├── athena.yaml
│   │   └── local.yaml
│   ├── models/
│   │   ├── saeuron.yaml
│   │   ├── stable_diffusion_v_1_4.yaml
│   │   └── style50.yaml
│   ├── stages/
│   │   ├── capture.yaml
│   │   ├── deep_dream.yaml
│   │   ├── plots.yaml
│   │   ├── prior.yaml
│   │   ├── provision.yaml
│   │   ├── representation.yaml
│   │   └── timestep_analysis.yaml
│   └── transformation_robustness/
│       ├── level_0.yaml
│       ├── level_1.yaml
│       ├── level_2.yaml
│       └── level_3.yaml
├── diffusion_deep_dream_research/
│   ├── __init__.py
│   ├── root.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── config_schema.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── index_dataset.py
│   │   │   └── unique_prompt_dataset.py
│   │   ├── hooks/
│   │   │   ├── __init__.py
│   │   │   ├── base_hook.py
│   │   │   ├── capture_hook.py
│   │   │   └── steering_hook.py
│   │   ├── model/
│   │   │   ├── __init__.py
│   │   │   ├── hooked_model_wrapper.py
│   │   │   └── modified_diffusion_pipeline_adapter.py
│   │   └── regularisation/
│   │       ├── __init__.py
│   │       ├── latent_augumenter.py
│   │       ├── gradient_transforms/
│   │       │   ├── __init__.py
│   │       │   ├── base_gradient_transform.py
│   │       │   ├── gradient_preconditioning.py
│   │       │   └── gradient_smoothing.py
│   │       └── penalties/
│   │           ├── __init__.py
│   │           ├── base_penalty.py
│   │           ├── moment_penalty.py
│   │           ├── range_penalty.py
│   │           └── total_variation_penalty.py
│   ├── stages/
│   │   ├── __init__.py
│   │   ├── s00_provision.py
│   │   ├── s01_capture.py
│   │   ├── s02_timestep_analysis.py
│   │   ├── s03_plots.py
│   │   ├── s04_prior.py
│   │   ├── s05_deep_dream.py
│   │   └── s06_representation.py
│   └── utils/
│       ├── __init__.py
│       ├── capture_results_reading_utils.py
│       ├── config_utils.py
│       ├── deep_dream_results_reading_utils.py
│       ├── logging.py
│       ├── path_utils.py
│       ├── prior_results_reading_utils.py
│       └── torch_utils.py
├── exploration/
│   ├── README.md
│   ├── 01-stable-diffusion-1-5-archtecture/
│   ├── 02-lucent/
│   ├── 03-entangled-deep-dream/
│   ├── 04-entangled-steering/
│   ├── 05-entangled-prior-deep-dream/
│   ├── 06-entangled-timestep-analysis/
│   └── 07-sae-deep-dream/
│       └── sae_deep_dream.py
├── notebooks/
│   └── hooked_model_wrapper_example.ipynb
├── scripts/
│   ├── inspector.py
│   ├── setup-plg.sh
│   └── start-interactive-session.sh
└── tests/
    ├── __init__.py
    ├── hooks/
    │   ├── __init__.py
    │   ├── test_capture_hook.py
    │   └── test_steering_hook.py
    └── mocks/
        ├── __init__.py
        └── mock_sae.py
```

### 1.2 Tooling and Build Configuration Observations
- **Build Backend**: `pyproject.toml:1-3` specifies `flit_core.buildapi` (`flit_core >=3.2,<4`).
- **Target Python Version**: `pyproject.toml:67` specifies `requires-python = "~=3.12.0"`.
- **Setuptools Package Declaration**: `pyproject.toml:69-77`:
  ```toml
  [tool.setuptools.packages.find]
  where = ["."]
  include = ["diffusion_deep_dream_research", "submodules"]

  [tool.setuptools.package-dir]
  "diffusion_deep_dream_research" = "diffusion_deep_dream_research"
  "submodules" = "submodules"
  ```
- **Git Submodules**: `.gitmodules:1-3`:
  ```ini
  [submodule "submodules/SAeUron"]
      path = submodules/SAeUron
      url = https://github.com/cywinski/SAeUron.git
  ```
  Direct observation: The directory `submodules/` does not physically exist in this worktree (`ls: submodules/: No such file or directory`), indicating git submodules were not initialized or cloned into the worktree checkout.

### 1.3 Pipeline Flow and Stage Dispatch (`main.py` and `stages/`)
The pipeline is orchestrated from `main.py` using Hydra (`@hydra.main(version_base=None, config_path="conf", config_name="config")`). Stages are mapped via an Enum (`Stage`):
- `Stage.provision`: `run_provision` (`stages/s00_provision.py`)
- `Stage.capture`: `run_capture` (`stages/s01_capture.py`)
- `Stage.timestep_analysis`: `run_timestep_analysis` (`stages/s02_timestep_analysis.py`)
- `Stage.plots`: `run_plots` (`stages/s03_plots.py`)
- `Stage.prior`: `run_prior` (`stages/s04_prior.py`)
- `Stage.deep_dream`: `run_deep_dream` (`stages/s05_deep_dream.py`)
- `Stage.representation`: `run_representation` (`stages/s06_representation.py`)

Execution details per stage:
1. **s00_provision (`stages/s00_provision.py`)**:
   - Iterates through `(config.models | config.datasets).values()`.
   - Downloads assets into `${assets_dir}/${asset.name}`:
     - Google Drive (`AssetSourceType.gdrive`) via `gdown.download_folder` or `gdown.download`.
     - Hugging Face (`AssetSourceType.huggingface`) via `snapshot_download`.
2. **s01_capture (`stages/s01_capture.py`)**:
   - Launches PyTorch Lightning Fabric (`strategy="ddp"`, `accelerator=config.fabric.accelerator`).
   - Loads model: `StableDiffusionPipeline.from_pretrained(config.model_to_analyse.path, torch_dtype=dtype)`.
   - Loads SAE if `config.use_sae`: `Sae.load_from_disk(path=f"{config.sae.path}/unet.{config.target_layer_name}", device=fabric.device, decoder=True)`.
   - Wraps model in `HookedModelWrapper.from_sae(...)` or `HookedModelWrapper.from_layer(...)`.
   - Processes `UniquePromptDataset` batches (`DataLoader(..., batch_size=batch_size, num_workers=num_workers)`).
   - Captures layer activations using `HookedModelWrapper.forward_with_capture(...)`. Ignored spatial tokens via spatial mean: `torch.mean(activations, dim=1)` (`CaptureHook.process_activations:62`).
   - Saves per batch: `prompts.json`, `generated_images/image_{idx:04d}.png`, `timestep_{t:04d}/capture_{raw,encoded}.safetensors`, and a `.done` marker.
3. **s02_timestep_analysis (`stages/s02_timestep_analysis.py`)**:
   - Reads capture artifacts via `get_batches(capture_results_abs_path)`.
   - Computes top-k activation frequency (`count_in_top_k_activations / total_size`) across all generations.
   - Computes max activation across generations per channel and timestep: `max_activation`.
   - Collects triggering prompts and generated image paths into `dataset_examples`.
   - Interpolates activation curves across timesteps 0..1000 via `scipy.interpolate.interp1d`.
   - Extracts active timesteps (`y_full > 0`) and activity peaks using `scipy.signal.find_peaks` (`peak_threshold=0`, `peak_separation=100`, `top_peak_count=3`).
   - Saves outputs: `active_timesteps{_sae}.json`, `activity_peaks{_sae}.json`, `dataset_examples{_sae}.json`, and `frequency_in_top_k_sorted_timesteps_max_activation{_sae}.pkl`.
4. **s03_plots (`stages/s03_plots.py`)**:
   - Loads analysis data from stage s02.
   - For every channel with non-zero activity, generates multi-panel figures:
     - Top: activity profile with peak markers.
     - Bottom: max activation profile.
     - Right: sample triggering image with wrapped prompt caption.
   - Writes multi-frame animated GIFs (`imageio.mimsave(..., loop=0)`) or PNGs to `plots{_sae}/channel_{channel_idx:04d}.gif` and outputs `active_channels{_sae}.json`.
5. **s04_prior (`stages/s04_prior.py`)**:
   - Distributed via Fabric (`IndexDataset(start_channel, end_channel + 1)` across ranks).
   - Generates steered unconditional priors (`prompt=""`, `guidance_scale=1.0`) by exciting channels at their active timesteps.
   - Steering strength per timestep: `max_activation[channel] * steer_strength` (`steer_strength_scale=50` for raw, `steer_strength_scale_sae=500` for SAE).
   - Calls `model_wrapper.steer(...)` which applies `VectorSteeringHook` (for SAE, projecting onto decoder vector $W_{\text{dec}}[\text{channel}]$) or `ChannelSteeringHook` (for raw channel).
   - Decodes latents with VAE, saving `prior_image_{j:04d}.png` and `prior_latent_{j:04d}.safetensors` under `fabric_rank_{rank}/priors{_sae}/channel_{channel:04d}/` with a `.done` resumption marker.
6. **s05_deep_dream (`stages/s05_deep_dream.py`)**:
   - Implements Latent Visualization by Optimization (LVO).
   - Latents initialized from stage s04 priors (`use_prior=True`) or random normal seeds (`use_prior=False`).
   - Optimizes `latents` with AdamW (`lr=0.05`, `num_steps=100`) with mixed precision `autocast` / `GradScaler`.
   - At each optimization step:
     - Robustness: `LatentAugmenter` applies random translation jitter (`roll`), affine rotation, and scaling.
     - Schedule noise: if `see_through_schedule_noise=True`, adds diffusion scheduler noise at target timestep: `scheduler.add_noise(z, noise, timestep)`.
     - Forward pass: `model_wrapper.activation(z=z, channel=channel, timestep=timestep)` (invokes UNet forward with empty-prompt embedding, hooking target layer with `early_exit=True`).
     - Objective: `loss = -activation + penalties`.
     - Penalties:
       - `TotalVariationPenalty` (weight 0.5 raw, 0 SAE)
       - `RangePenalty` (weight 0.5 raw/SAE, threshold 3.0)
       - `MomentPenalty` (weight 0.0 raw, 0.5 SAE)
     - Gradient preconditioning & smoothing:
       - `GradientPreconditioner`: scales gradients in 2D Fourier domain by $1 / (f + 1)$, re-normalizing by standard deviation ratio.
       - `GradientSmoother`: Gaussian blurs gradient with linear sigma decay (`sigma_start` to `sigma_end`).
     - Intermediate checkpoints: saves images and `stats.json` every `intermediate_opt_results_every_n_steps` (10 steps).
     - Saves final images (`deep_dream_image_{j:04d}.png`), latents (`deep_dream_latent_{j:04d}.safetensors`), and `stats.json`.
7. **s06_representation (`stages/s06_representation.py`)**:
   - Indexes and shards all results channel-by-channel:
     - `non-sae/channels/channel_{channel_id:05d}.pkl` and `sae/channels/channel_{channel_id:05d}.pkl` containing `ChannelData(id, meta, priors, timesteps)`.
     - `index_metadata.pkl` storing active channel lists and sorted timesteps.
8. **Results Inspector (`scripts/inspector.py`)**:
   - Streamlit application displaying interactive Altair activity charts, DeepDream variants, step-by-step optimization scrubbers, penalty breakdowns, dataset examples, and prior images.

### 1.4 SAE Integration Audit: All Call Sites and Interfaces
Across the entire repository, SAE loading, hooking, and inference are implemented as follows:
- **Import Statement**: `from submodules.SAeUron.SAE.sae import Sae`
  - Found in:
    - `diffusion_deep_dream_research/core/hooks/capture_hook.py:5`
    - `diffusion_deep_dream_research/core/hooks/steering_hook.py:4`
    - `diffusion_deep_dream_research/core/model/hooked_model_wrapper.py:7`
    - `diffusion_deep_dream_research/stages/s01_capture.py:11`
    - `diffusion_deep_dream_research/stages/s04_prior.py:14`
    - `diffusion_deep_dream_research/stages/s05_deep_dream.py:13`
    - `tests/mocks/mock_sae.py:1`
    - `notebooks/hooked_model_wrapper_example.ipynb:28`
- **Standalone Reference Implementation**:
  `exploration/07-sae-deep-dream/sae_deep_dream.py:46-149` contains a standalone implementation of `SaeConfig` and `Sae`:
  - `SaeConfig`: `expansion_factor` (32), `normalize_decoder` (True), `k` (32), `batch_topk` (False), `sample_topk` (False), `input_unit_norm` (False), `multi_topk` (False).
  - `Sae`:
    - `encoder = nn.Linear(d_in, num_latents)`
    - `W_dec = nn.Parameter(encoder.weight.data[:, :d_in].clone())`
    - `b_dec = nn.Parameter(torch.zeros(d_in))`
    - `pre_acts(x)`: computes `sae_in = x - self.b_dec`, followed by `F.relu(self.encoder(sae_in))`.
    - `load_from_disk(path, device, decoder)`: reads `cfg.json` and loads `sae.safetensors` via `load_model`.
- **Mock SAE in Tests**:
  `tests/mocks/mock_sae.py:5-22`:
  ```python
  class MockSae(Sae):
      def __init__(self, input_dim, hidden_dim):
          self.W_enc = torch.eye(input_dim, hidden_dim)
          self.W_dec = torch.eye(hidden_dim, input_dim)
          self.b_dec = torch.zeros(input_dim)
          self.input_dim = input_dim
          self.hidden_dim = hidden_dim

      def preprocess_input(self, x):
          return x, None, None

      def pre_acts(self, x):
          return x @ self.W_enc

      def select_topk(self, latents, k=None, batch_size=None):
          if k is None:
              k = self.hidden_dim
          return torch.topk(latents, k=k)
  ```
- **SAE Hook Usage in Hooks and Wrappers**:
  - `CaptureHookFactory` (`core/hooks/capture_hook.py:96-105`):
    `activation_encode = lambda x: sae.pre_acts(x)`
  - `SteeringHookFactory` (`core/hooks/steering_hook.py:84-105`):
    Extracts decoder vector: `vector = sae.W_dec[channel].detach().clone().to(device=target_device, dtype=target_dtype)`.
    Applies vector addition: `activations + (vector * strength[timestep])`.
  - `HookedModelWrapper.from_sae` (`core/model/hooked_model_wrapper.py:63-80`):
    Initializes factories with `sae`.
  - `resolve_sae_config` (`utils/config_utils.py:6-24`):
    Dynamically swaps any field ending in `_sae` (e.g. `total_variation_penalty_weight_sae: 0`, `moment_penalty_weight_sae: 0.5`, `steer_strength_scale_sae: 500`) into the base parameter name when optimizing SAE channels.

### 1.5 Infrastructure and Execution Observations
- **Hydra Configuration Hierarchies**:
  - Root: `conf/config.yaml` setting defaults: `base_config`, models (`saeuron`, `stable_diffusion_v_1_4`, `style50`), dataset (`unlearn_canvas`), stages (`provision`, `capture`, `timestep_analysis`, `plots`, `prior`, `deep_dream`, `representation`), infrastructure (`athena`).
  - Output directories: `${outputs_dir}/${experiment_name}/${stage}/${now:%Y-%m-%d}/${now:%H-%M-%S}`.
  - Multirun sweeps: `${outputs_dir}/${experiment_name}/${stage}/multirun/${now:%Y-%m-%d}/${now:%H-%M-%S}/${hydra.job.num}` with `chdir: true`.
- **Infrastructure Configurations**:
  - `conf/infrastructure/local.yaml`:
    - Launcher: `submitit_local`
    - `accelerator: "cpu"`
    - Minimal capture batch parameters (`batch_size: 1`, `num_workers: 1`, `num_images_per_prompt: 1`).
  - `conf/infrastructure/athena.yaml`:
    - Launcher: `submitit_slurm`
    - Slurm partition: `plgrid-gpu-a100`, account: `plgmusicxai01-gpu-a100`.
    - Resources: `nodes: 1`, `cpus_per_task: 16`, `mem_gb: 125`, `timeout_min: 30`.
    - Fault-tolerance: `signal: SIGUSR1@90`, `requeue: true`, `max_num_timeout: 3`.
    - Environment setup: `source ./scripts/setup-plg.sh`, `conda activate diffusion-deep-dream-research-env`.
    - Storage path: `data_root: "${oc.env:PLG_GROUPS_STORAGE}/plggailpwmm/aszokalski/${project_name}"`.

### 1.6 Verification and Test Execution Observations
- Running `pytest` from the workspace root:
  - Tool execution: `pytest`
  - Exit code: 2
  - Verbatim output:
    ```
    ============================= test session starts ==============================
    platform darwin -- Python 3.10.15, pytest-7.2.0, pluggy-1.0.0
    rootdir: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning
    plugins: jaxtyping-0.3.3
    collected 0 items / 2 errors

    ==================================== ERRORS ====================================
    ______________ ERROR collecting tests/hooks/test_capture_hook.py _______________
    ...
    diffusion_deep_dream_research/core/hooks/capture_hook.py:5: in <module>
        from submodules.SAeUron.SAE.sae import Sae
    E   ModuleNotFoundError: No module named 'submodules'
    ______________ ERROR collecting tests/hooks/test_steering_hook.py ______________
    ...
    diffusion_deep_dream_research/core/hooks/steering_hook.py:4: in <module>
        from submodules.SAeUron.SAE.sae import Sae
    E   ModuleNotFoundError: No module named 'submodules'
    =========================== short test summary info ============================
    ERROR tests/hooks/test_capture_hook.py
    ERROR tests/hooks/test_steering_hook.py
    !!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!
    ============================== 2 errors in 2.83s ===============================
    ```
  - Root cause: Both `test_capture_hook.py` and `test_steering_hook.py` (via `core/hooks/capture_hook.py`, `steering_hook.py`, and `tests/mocks/mock_sae.py`) import `from submodules.SAeUron.SAE.sae import Sae`. Because `submodules/SAeUron` is declared as a submodule in `.gitmodules` but not checked out into the worktree directory, Python raises `ModuleNotFoundError`.

---

## 2. Logic Chain

### 2.1 Trace from Directory Structure to Modular Separation
1. *Observation 1.1* shows clean structural decomposition:
   - `conf/`: declarative Hydra YAML specifications decoupled from code.
   - `diffusion_deep_dream_research/config/`: Pydantic/dataclass schema definitions (`config_schema.py`) validating all Hydra configurations at runtime.
   - `diffusion_deep_dream_research/core/`: backend domain logic separated into `data/` (data loaders), `hooks/` (PyTorch forward hook abstractions), `model/` (pipeline adapters and hooked wrappers), and `regularisation/` (penalties, transforms, and augmentations).
   - `diffusion_deep_dream_research/stages/`: independent stage scripts (s00 through s06) accepting `ExperimentConfig` and saving isolated artifacts.
   - `diffusion_deep_dream_research/utils/`: serialization, reading, logging, and PyTorch helper utilities.
   - `scripts/`: interactive tools (`inspector.py`) and cluster initialization scripts.
   - `tests/`: hook unit tests and mock implementations.
2. *Inference*: The architecture adheres strictly to separation of concerns. Stages do not import each other; they communicate exclusively through persistent disk artifacts referenced in Hydra configs.

### 2.2 Trace of Pipeline Flow and Artifact Lineage
1. *Observation 1.3 (s00)* pulls models and datasets to `assets/`.
2. *Observation 1.3 (s01)* uses `UniquePromptDataset` to run diffusion passes with `CaptureHook`, saving `capture_raw.safetensors` and `capture_encoded.safetensors` under `fabric_rank_{r}/batch_{b}/timestep_{t}/`.
3. *Observation 1.3 (s02)* consumes stage s01 outputs via `capture_results_dir`, computes the top-k activation frequency matrix and peak timesteps per channel, saving `active_timesteps.json`, `activity_peaks.json`, and `frequency_in_top_k_sorted_timesteps_max_activation.pkl`.
4. *Observation 1.3 (s03)* reads stage s02 pickle and JSON files to generate multi-panel diagnostic GIFs for every active channel.
5. *Observation 1.3 (s04)* consumes stage s02 outputs via `timestep_analysis_results_dir`, steers unconditional generations (`prompt=""`) at active timesteps with strength proportional to `max_activation`, and saves steered latents (`prior_latent_{j:04d}.safetensors`) and images.
6. *Observation 1.3 (s05)* takes both `timestep_analysis_results_dir` (s02) and `prior_results_dir` (s04). It optimizes prior latents using AdamW against channel activations with regularisation penalties (`TotalVariation`, `Range`, `Moment`) and gradient transforms (`GradientPreconditioner`, `GradientSmoother`), outputting `deep_dream_image_{j:04d}.png` and `deep_dream_latent_{j:04d}.safetensors`.
7. *Observation 1.3 (s06)* aggregates s02, s04, and s05 outputs into channel shards `channel_{channel_id:05d}.pkl` and `index_metadata.pkl` for the Streamlit `inspector.py` UI.
8. *Inference*: The pipeline establishes an explicit acyclic dependency graph:
   $$\text{s00 (Provision)} \longrightarrow \text{s01 (Capture)} \longrightarrow \text{s02 (Timestep Analysis)} \longrightarrow \begin{cases} \text{s03 (Plots)} \\ \text{s04 (Prior)} \longrightarrow \text{s05 (Deep Dream)} \end{cases} \longrightarrow \text{s06 (Representation)} \longrightarrow \text{UI}$$

### 2.3 Analysis of UNet Coupling and FLUX.2 Adaptation Requirements
1. *Observation 1.3 (core/model/modified_diffusion_pipeline_adapter.py:17-36)* verifies `hasattr(pipe, "unet")`, patches `pipe.unet.forward` to record `pipe.unet.current_timestep`, sets `pipe.scheduler.set_timesteps(50)`, and sets `pipe.safety_checker = None`.
2. *Observation 1.3 (core/hooks/capture_hook.py:37)* retrieves timestep via `t = self.pipe_adapter.pipe.unet.current_timestep`.
3. *Observation 1.3 (core/hooks/steering_hook.py:26)* also retrieves `t = self.pipe_adapter.pipe.unet.current_timestep`.
4. *Observation 1.3 (core/model/hooked_model_wrapper.py:46, 68)* checks `pipe.unet.named_modules()` to find `target_layer_name`.
5. *Observation 1.3 (utils/torch_utils.py:11-19)* implements `reshape_to_batch_spatial_channels`:
   - Checks `isinstance(module, Attention)` $\rightarrow$ returns `(B, S, C)`.
   - Checks `isinstance(module, (Transformer2DModel, nn.Conv2d))` $\rightarrow$ permutes `(B, C, H, W)` to `(B, H*W, C)`.
   - Raises `ValueError` for any unsupported module type.
6. *Inference*: The current codebase contains hardcoded assumptions tied to Stable Diffusion's UNet (`pipe.unet`, `pipe.unet.current_timestep`, and UNet layer names such as `up_blocks.1.attentions.1`). For FLUX.2-klein-base-4B (a DiT model with `transformer` rather than `unet`, Rectified Flow matching scheduler, and 25 double/single-stream blocks), the model wrapper and pipeline adapter must be generalized to support transformer backbones (`pipe.transformer`) and continuous/discrete rectified flow timesteps without breaking backward compatibility.

### 2.4 Analysis of SAE Integration and Submodule Decoupling
1. *Observation 1.4* reveals that 8 distinct files across `core/hooks/`, `core/model/`, `stages/`, and `tests/` directly import `from submodules.SAeUron.SAE.sae import Sae`.
2. *Observation 1.2 & 1.6* show that `submodules/SAeUron` is not checked out in the workspace, causing `ModuleNotFoundError` during test discovery.
3. *Observation 1.4 (`exploration/07-sae-deep-dream/sae_deep_dream.py:46-149`)* shows that the entire SAE interface used by the pipeline is minimal:
   - Config: `d_in`, `num_latents`, `expansion_factor`, `k`.
   - Weights: `encoder` (linear), `W_dec` (parameter tensor of shape `(num_latents, d_in)`), `b_dec` (bias tensor).
   - Methods: `load_from_disk(path, device, decoder)`, `pre_acts(x)` ($f(x) = \text{ReLU}((x - b_{\text{dec}}) W_{\text{enc}} + b_{\text{enc}})$).
4. *Observation 1.3 (stages/s01_capture.py:67, stages/s04_prior.py:50)* contains explicit code comments:
   `#NOTE: SAE config is very SAeUron specific at the moment. Could be made more general`
5. *Inference*: The tight dependency on `submodules.SAeUron` introduces unnecessary fragility (missing submodule checkouts break imports). A standalone, first-party PyTorch SAE module inside `diffusion_deep_dream_research/core/sae/` (or isolating the import with a fallback/adapter) would eliminate submodule checkout failures while supporting both original SAeUron checkpoints and future FLUX.2 DiT SAEs.

---

## 3. Caveats
1. **Submodule Absence on Disk**: The submodule folder `submodules/SAeUron` is missing from this git worktree checkout. All analyses of the SAeUron interface were conducted through direct inspection of import call sites in `diffusion_deep_dream_research/`, `tests/mocks/mock_sae.py`, `notebooks/hooked_model_wrapper_example.ipynb`, and the reference implementation in `exploration/07-sae-deep-dream/sae_deep_dream.py`.
2. **Read-Only Invariant**: In accordance with strict constraints, no codebase files were modified or created outside `.agents/teamwork/teamwork_explorer_survey_1/`. Specifically, `submodules` was not cloned, and `pyproject.toml` or tests were not altered.
3. **Execution Sandbox**: Shell commands accessing paths outside the workspace directory were rejected by sandbox permissions. All investigations were scoped to the repository worktree.

---

## 4. Conclusion
1. **Codebase Architecture**: The codebase at commit `b199b5a` is a modular, well-structured research framework built around Hydra configuration, PyTorch Lightning Fabric, and submitit Slurm execution.
2. **Pipeline State**: The pipeline flow s00 $\rightarrow$ s01 $\rightarrow$ s02 $\rightarrow$ s03/s04 $\rightarrow$ s05 $\rightarrow$ s06 is fully implemented with robust checkpointing (`.done` markers), multi-GPU distribution, and a Streamlit visualization UI (`scripts/inspector.py`).
3. **Primary Generalization Bottlenecks for FLUX.2 Extension**:
   - **UNet Pipeline Coupling**: `ModifiedDiffusionPipelineAdapter` and `HookedModelWrapper` strictly require `pipe.unet` and UNet module structures.
   - **External Submodule Import Fragility**: `from submodules.SAeUron.SAE.sae import Sae` is imported directly across 8 core files; without the submodule present, tests and stages fail on import.
   - **Hardcoded Timestep Semantics**: Scheduler noise injection and timestep capture assume discrete diffusion schedules (50 steps / 1000 timesteps) rather than Rectified Flow Euler trajectories $[1.0 \rightarrow 0.0]$.
   - **Regularisation Tuning**: SAE-specific regularization parameters (`total_variation_penalty_weight_sae`, `moment_penalty_weight_sae`, `steer_strength_scale_sae`) are currently configured via manual Hydra yaml overrides (`conf/stages/deep_dream.yaml`) rather than an automated evolutionary optimizer.

---

## 5. Verification Method

### 5.1 Independent Codebase Verification Commands
To independently verify the observations and structural mappings recorded in this report:

1. **Verify Directory and File Catalog**:
   ```bash
   find conf diffusion_deep_dream_research exploration notebooks scripts tests -maxdepth 3 -type d | sort
   ```
2. **Verify SAE Call Sites**:
   ```bash
   grep -rn "submodules.SAeUron" diffusion_deep_dream_research tests exploration notebooks
   ```
3. **Verify Pipeline Stages Registration**:
   ```bash
   python -c "from diffusion_deep_dream_research.config.config_schema import Stage; print(list(Stage))"
   ```
4. **Reproduce Submodule Import Error in Test Suite**:
   ```bash
   pytest tests/hooks/test_capture_hook.py
   ```
   *Expected result*: `ModuleNotFoundError: No module named 'submodules'` originating from line 5 of `diffusion_deep_dream_research/core/hooks/capture_hook.py`.

### 5.2 Invalidation Conditions
This analysis would be invalidated if:
- Commit `b199b5a` has an alternative branch where `submodules/SAeUron` was vendored into `diffusion_deep_dream_research`.
- An undocumented pipeline runner exists outside `main.py` that bypasses Hydra and Fabric.
