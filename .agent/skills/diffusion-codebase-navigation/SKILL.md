---
name: diffusion-codebase-navigation
description: Navigating, understanding, and executing the modern DiT SAE pipeline tuning codebase, including Hydra configuration hierarchies, Fabric stages (s00-s06), and stream analysis tools.
---

# Diffusion Codebase Navigation & Operational Workflow

## 1. Overview
This skill guides an AI agent through navigating, inspecting, configuring, and executing the `diffusion-deep-dream-research` framework. The framework orchestrates multi-stage latent visualization by optimization (LVO), activation capture, and Sparse Autoencoder (SAE) feature steering across diffusion and flow-matching backbones.

---

## 2. Architecture & Stage Dependency Graph

Execution flows through seven sequential stages defined in `diffusion_deep_dream_research/stages/`:

```
s00_provision (assets)
       │
       ▼
s01_capture (activations)
       │
       ▼
s02_timestep_analysis (frequency & peak timesteps)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
s03_plots (animated GIFs)          s04_prior (steered latents)
                                         │
                                         ▼
                                   s05_deep_dream (LVO gradient ascent)
                                         │
                                         ▼
                                   s06_representation (pickled shards)
                                         │
                                         ▼
                                   scripts/inspector.py (Streamlit UI)
```

---

## 3. Step-by-Step Navigation & Execution Workflow

### Step 1: Inspect Repository Health & Active Worktree
Before running any code, verify environment state:
```bash
# Check Python environment
python --version  # Expect ~= 3.12

# Verify core package resolution
python -c "from diffusion_deep_dream_research.root import get_project_root; print('Root:', get_project_root())"

# Check schema registration
python -c "from diffusion_deep_dream_research.config.config_schema import register_configs, Stage; register_configs(); print('Registered stages:', list(Stage))"
```

### Step 2: Querying and Resolving Hydra Configurations
The configuration system uses Hydra with ConfigStore schema validation:
- Root config: `conf/config.yaml`
- Schemas: `diffusion_deep_dream_research/config/config_schema.py`

To preview resolved configurations without executing:
```bash
# Inspect default configuration
python main.py --cfg job

# Inspect a specific stage with local infrastructure
python main.py stage=capture infrastructure=local --cfg job

# Inspect stage s05 deep dream with SAE overrides
python main.py stage=deep_dream use_sae=true --cfg job
```

### Step 3: Executing Pipeline Stages in Local Mode
Always use `infrastructure=local` for local execution or offline testing:

```bash
# Stage s00: Provision assets (models & datasets)
python main.py stage=provision infrastructure=local

# Stage s01: Activation capture with limited dev samples
python main.py stage=capture infrastructure=local stages.capture.dev_n_prompts=2

# Stage s02: Timestep analysis
python main.py stage=timestep_analysis infrastructure=local \
  stages.timestep_analysis.capture_results_dir=outputs/default_experiment/capture/<timestamp>/0

# Stage s04: Prior generation
python main.py stage=prior infrastructure=local \
  stages.prior.timestep_analysis_results_dir=outputs/default_experiment/timestep_analysis/<timestamp>/0 \
  stages.prior.start_channel=0 stages.prior.end_channel=5

# Stage s05: DeepDream optimization
python main.py stage=deep_dream infrastructure=local \
  stages.deep_dream.timestep_analysis_results_dir=outputs/... \
  stages.deep_dream.prior_results_dir=outputs/... \
  stages.deep_dream.channels="[0, 1]" stages.deep_dream.num_steps=10
```

### Step 4: Launching the Streamlit Inspector
Once `s06_representation` has completed, launch the interactive explorer:
```bash
streamlit run scripts/inspector.py -- --base_dir outputs/default_experiment/representation/<timestamp>/0
```

---

## 4. Key Code Locations and Abstractions

| Domain | File Location | Key Class / Function |
| :--- | :--- | :--- |
| **Model Wrapper** | `diffusion_deep_dream_research/core/model/hooked_model_wrapper.py` | `HookedModelWrapper.from_layer`, `from_sae`, `activation()` |
| **Pipeline Adapter** | `diffusion_deep_dream_research/core/model/modified_diffusion_pipeline_adapter.py` | `ModifiedDiffusionPipelineAdapter` |
| **Hooks** | `diffusion_deep_dream_research/core/hooks/` | `CaptureHook`, `VectorSteeringHook`, `EarlyExit` |
| **Regularisation** | `diffusion_deep_dream_research/core/regularisation/` | `LatentAugmenter`, `GradientPreconditioner`, `TotalVariationPenalty` |
| **Stage Runners** | `diffusion_deep_dream_research/stages/s0*.py` | `run_<stage_name>(config: ExperimentConfig)` |
| **SAE Config Resolver** | `diffusion_deep_dream_research/utils/config_utils.py` | `resolve_sae_config` |

---

## 5. Troubleshooting & Common Pitfalls

1. **`ModuleNotFoundError: No module named 'submodules'`**:
   - Cause: `submodules/SAeUron` is declared in `.gitmodules` but not checked out.
   - Fix: Use `tests/mocks/mock_sae.py` for testing or consult `exploration/07-sae-deep-dream/sae_deep_dream.py` for the standalone `Sae` implementation.
2. **`AttributeError: 'Flux2Pipeline' object has no attribute 'unet'`**:
   - Cause: Code calls legacy `pipe.unet` on a FLUX DiT pipeline.
   - Fix: Wrap FLUX models with `Flux2TransformerPipelineAdapter` which binds `pipe.transformer`.
3. **Resumption and `.done` Markers**:
   - Stages write `.done` files upon completing each channel or batch. If a run crashes, it will skip completed items when re-run with the same output directory. To force recalculation, delete the respective subfolder or target a new experiment directory.
