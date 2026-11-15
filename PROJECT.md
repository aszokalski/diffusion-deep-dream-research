# Modern DiT SAE Pipeline Tuning: Project Governance and Architectural Blueprint

## 1. Executive Overview

This project extends the state-of-the-art diffusion visualization pipeline—originating from *"Deep Dreams Are Made of This: Visualizing Monosemantic Features in Diffusion Models"* (Szokalski & Modrzejewski, arXiv:2605.08218)—to modern Rectified Flow Diffusion Transformers (DiTs), specifically targeting **`black-forest-labs/FLUX.2-klein-base-4B`**.

The system addresses four primary frontiers in mechanistic interpretability of generative vision foundation models:
1. **Transformer Backbone Generalization**: Adapting Latent Visualization by Optimization (LVO) and feature steering from legacy convolutional UNets (Stable Diffusion 1.4/1.5) to multimodal Rectified Flow DiTs with joint sequence packing and continuous ODE schedules.
2. **First-Party Sparse Autoencoder (SAE) Training**: Developing an isolated, scalable SAE training pipeline adhering to SAeUron (Cywiński & Deja, arXiv:2501.18052) TopK and JumpReLU formulations, operating on a stratified multi-domain dataset (~70k prompts) with 20% empty-string caption dropout to eliminate text-echo latents and calibrate unconditional decoder bias.
3. **Cloud Infrastructure Parity (NVIDIA Brev)**: Providing declarative Hydra-steered dispatch to high-performance cloud GPUs (A100 SXM4 / H100 SXM5 / L40S) matching submitit/Slurm ergonomics, guarded by an automated dual-layer idle watchdog.
4. **Whole-Pipeline Evolutionary Parameter Tuning**: Replacing greedy, sequential stage-by-stage parameter sweeps with global multi-objective evolutionary optimization (NSGA-II) across the joint parameter space of feature steering (`s04_prior`) and DeepDream optimization (`s05_deep_dream`), guided by a tiered agentic interpretability evaluator.

---

## 2. Architecture

### 2.1 Module Boundaries and Responsibilities

The codebase enforces strict modular separation between declarative configurations, core mathematical primitives, execution stages, and presentation layers:

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             Hydra Configuration Layer                            │
│                   conf/ (datasets, models, stages, infrastructure)               │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ Instantiates & Validates
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                   Pydantic / Dataclass Schema Validation Layer                   │
│             diffusion_deep_dream_research/config/config_schema.py                │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ Dispatches via main.py
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             Pipeline Execution Stages                            │
│  s00_provision ──► s01_capture ──► s02_timestep_analysis ──► s03_plots          │
│                                                │                                 │
│                                                ├──────────► s04_prior            │
│                                                │               │                 │
│                                                ▼               ▼                 │
│                                          s06_representation ◄── s05_deep_dream   │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ Relies upon
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                               Core Domain Engine                                 │
│  ┌───────────────────────┐ ┌───────────────────────┐ ┌────────────────────────┐  │
│  │       core/model      │ │      core/hooks       │ │  core/regularisation   │  │
│  │ - HookedModelWrapper  │ │ - CaptureHook         │ │ - LatentAugmenter      │  │
│  │ - PipelineAdapter     │ │ - SteeringHook        │ │ - GradientTransforms   │  │
│  │ - TransformerAdapter  │ │ - EarlyExit           │ │ - Penalties (TV, Range)│  │
│  └───────────────────────┘ └───────────────────────┘ └────────────────────────┘  │
│  ┌───────────────────────┐ ┌───────────────────────┐ ┌────────────────────────┐  │
│  │       core/data       │ │       core/sae        │ │    core/evaluators     │  │
│  │ - UniquePromptDataset │ │ - TopK / JumpReLU SAE │ │ - Spectral Filter      │  │
│  │ - IndexDataset        │ │ - Fast Forward-Noiser │ │ - DINOv2 / Agentic VLM │  │
│  └───────────────────────┘ └───────────────────────┘ └────────────────────────┘  │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ Consumed by
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                        Presentation & Analysis Frontends                         │
│             scripts/inspector.py (Streamlit) & exploration/ notebooks            │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow and Artifact Lineage

Stages communicate exclusively through persistent disk artifacts referenced in Hydra configurations:
1. **`s00_provision`**: Fetches external model weights and dataset shards to `${assets_dir}/${asset.name}` via Hugging Face Hub snapshot or Google Drive.
2. **`s01_capture`**: Runs forward passes across prompts from `UniquePromptDataset`. Attaches `CaptureHook` to record spatial-mean activations across selected timesteps, outputting:
   - `fabric_rank_{r}/batch_{b}/timestep_{t}/capture_{raw,encoded}.safetensors`
   - `prompts.json` and generated sample images.
3. **`s02_timestep_analysis`**: Ingests raw/encoded activation tensors, calculates top-k activation frequency across prompts, computes maximum channel activation profiles, interpolates activation curves over $t \in [0, 1000]$, and extracts activity peaks via `scipy.signal.find_peaks`. Outputs:
   - `active_timesteps{_sae}.json`
   - `activity_peaks{_sae}.json`
   - `frequency_in_top_k_sorted_timesteps_max_activation{_sae}.pkl`
4. **`s03_plots`**: Visualizes per-channel activation profiles, peak markers, and representative dataset images into animated GIFs (`plots{_sae}/channel_{id:04d}.gif`).
5. **`s04_prior`**: Generates unconditioned steered prior latents ($c = \emptyset$) by applying `VectorSteeringHook` (for SAE directions $W_{\text{dec}}[\text{channel}]$) or `ChannelSteeringHook` with timestep-dependent magnitude proportional to `max_activation`. Outputs:
   - `priors{_sae}/channel_{channel:04d}/prior_latent_{j:04d}.safetensors`
   - Decoded preview images (`prior_image_{j:04d}.png`).
6. **`s05_deep_dream`**: Takes initial latents from `s04_prior` (or Gaussian noise), optimizes them via AdamW with mixed precision to maximize channel activation at target timesteps:
   $$\mathcal{L} = - \text{Activation}(z_t) + \lambda_{\text{TV}} \mathcal{L}_{\text{TV}} + \lambda_{\text{range}} \mathcal{L}_{\text{range}} + \lambda_{\text{moment}} \mathcal{L}_{\text{moment}}$$
   Applies spatial augmentations (`LatentAugmenter`), gradient preconditioning ($1/(f+1)$ Fourier scaling), and Gaussian gradient smoothing. Outputs:
   - `deep_dream_latent_{j:04d}.safetensors`
   - High-resolution monosemantic feature visualizations (`deep_dream_image_{j:04d}.png`).
7. **`s06_representation`**: Consolidates all stage artifacts into self-contained channel pickle files (`channel_{id:05d}.pkl`) and global index metadata (`index_metadata.pkl`) for interactive exploration in `scripts/inspector.py`.

---

## 3. Feature Inventory

| Requirement ID | Description | Primary Target Artifacts | Assigned Milestone | Status |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Non-Mutating Exploration & Operational Integrity | Worktree tracking, clean git state | M1 | Completed |
| **R2** | Repository Documentation & Agent Skill Guides | `PROJECT.md`, 23 `AGENTS.md`, 6 `.agent/skills/` | M1 | In Progress |
| **R3.1** | Target Model Architectural Analysis (FLUX.2 4B) | `research/flux2_architectural_analysis.md` | M1 / M5 | Completed |
| **R3.2** | 25-Block Layer Discovery Protocol Formulation | `research/flux2_layer_discovery_protocol.md` | M1 / M5 | Completed |
| **R3.3** | Style50 LoRA Closed-Set Parity Specification | `conf/models/flux2_style50_lora.yaml` | M1 / M5 | Completed |
| **R4.1** | DiT TopK & JumpReLU SAE Architecture Design | `diffusion_deep_dream_research/core/sae/` | M4 | Planned |
| **R4.2** | Stratified ~70k Multi-Domain Dataset Curation | `conf/datasets/sae_multidomain.yaml` | M4 | Planned |
| **R4.3** | 20% Empty-String (`""`) Caption Dropout Mechanics | `research/sae_caption_dropout_rationale.md` | M1 / M4 | Completed |
| **R5.1** | NVIDIA Brev Infrastructure & Watchdog Daemon | `conf/infrastructure/brev.yaml`, `scripts/` | M2 / M3 | Planned |
| **R5.2** | Tiered Agentic Interpretability Metric Protocol | `diffusion_deep_dream_research/core/evaluators/`| M3 | Planned |
| **R5.3** | Whole-Pipeline Evolutionary Tuning Engine (NSGA-II) | `diffusion_deep_dream_research/evolution/` | M3 | Planned |
| **R6** | Phased Rollout Roadmap & Implementation Plan | `research/IMPLEMENTATION_PLAN.md` | M1 | Completed |

---

## 4. Milestones

```
   M1: Docs, Governance & Research (Complete)
                    │
                    ▼
   M2: Unmodified Baseline on Brev (SD 1.4 / SAeUron)
                    │
                    ▼
   M3: Evolutionary Tuning Engine & Metric Interface
                    │
                    ▼
   M4: Isolated SAeUron SAE Training Stage
                    │
                    ▼
   M5: FLUX.2 Compatibility & Layer Discovery
                    │
                    ▼
   M6: Full End-to-End FLUX.2 Visualization Campaign
```

### M1: Documentation, Governance & Foundation Research
- **Scope**: Author comprehensive `PROJECT.md`, 23 `AGENTS.md` operational guides across all non-hidden directories, 6 workspace skills, and deep research documents covering FLUX.2 architecture, layer discovery, SAE dataset design, Brev infrastructure, evolutionary tuning, and the 5-stage implementation roadmap.
- **Dependencies**: None.
- **Integrity Requirement**: Zero modifications to existing tracked codebase files.
- **Status**: Completed / Active.

### M2: Unmodified Baseline Reproducibility on NVIDIA Brev
- **Scope**: Validate the existing SD 1.4 / Style50 + SAeUron pipeline on NVIDIA Brev cloud infrastructure (`conf/infrastructure/brev.yaml`) using A100 SXM4 instances and verify idle watchdog daemon operation.
- **Dependencies**: M1.
- **Deliverables**: Verified execution of stages s00 through s06 on legacy models in the cloud; confirmation of exact replication of paper figures.
- **Status**: Planned.

### M3: Standalone & Whole-Pipeline Evolutionary Tuning Engine
- **Scope**: Implement whole-pipeline parameter genome optimization (`conf/stages/evolutionary_tuning.yaml`) coupling `s04_prior` and `s05_deep_dream`. Implement Tier 1 (Spectral FFT) and Tier 2 (DINOv2) evaluators alongside mock and agentic VLM interfaces. Benchmark evolutionary tuning vs stage-by-stage sweeps on SD 1.4.
- **Dependencies**: M2.
- **Deliverables**: Working NSGA-II tuner yielding Pareto frontier of interpretability vs compute cost.
- **Status**: Planned.

### M4: Isolated SAeUron SAE Training Stage & Verification
- **Scope**: Build first-party SAE training stage (`diffusion_deep_dream_research/stages/s07_train_sae.py`) supporting TopK ($k=32$, expansion $32\times$) and JumpReLU architectures. Implement fast closed-form forward-noising cache ($<21\text{ GB}$) and 20% empty-string caption dropout. Verify on SD 1.4 UNet layer.
- **Dependencies**: M2.
- **Deliverables**: Trained SAE checkpoint exhibiting $>85\%$ explained variance with dead-neuron auxiliary loss tracking.
- **Status**: Planned.

### M5: FLUX.2-klein-base-4B Compatibility & Layer Discovery
- **Scope**: Generalize `ModifiedDiffusionPipelineAdapter` and `HookedModelWrapper` to support `Flux2Transformer2DModel`, continuous Rectified Flow scheduling, RoPE coordinate systems, and dynamic tail-slicing for visual patch tokens ($z_{\text{img}} = z[:, -S_{\text{img}}:, :]$ where $S_{\text{img}} = (H/32) \times (W/32)$ image patch tokens under $2\times 2$ patch packing at $16\times$ downsampling). Slicing from the tail dynamically preserves spatial patch topology across variable-length prompt tokens, dynamic padding, and empty prompts ($c = \text{""}$) without asserting or mutilating the 2D grid. Execute quantitative layer discovery across all 25 blocks (5 double + 20 single) to identify optimal SAE and DeepDream hookpoints.
- **Dependencies**: M1, M4.
- **Deliverables**: Verified capture and steering on FLUX.2 candidate blocks (`transformer_blocks.4`, `single_transformer_blocks.7`, `single_transformer_blocks.11`).
- **Status**: Planned.

### M6: Full End-to-End FLUX.2 Visualization Campaign
- **Scope**: Train full $32\times$ TopK SAE on the identified optimal FLUX.2 layer using the ~70k multi-domain dataset. Execute end-to-end visualization campaign comparing:
  1. Base FLUX.2 raw neurons vs SAE monosemantic latents.
  2. Evolutionary whole-pipeline tuning vs greedy stage-by-stage sweeps.
  3. Base FLUX.2 open-domain features vs Style50 LoRA closed-set features.
- **Dependencies**: M3, M4, M5.
- **Deliverables**: High-resolution monosemantic feature atlas; complete Streamlit representation dashboard; final research report and cost breakdown.
- **Status**: Planned.

---

## 5. Interface Contracts

### 5.1 FLUX.2 Transformer Pipeline Adapter Contract

To eliminate UNet coupling without breaking legacy pipelines, pipeline adapters must satisfy the following contract:

```python
from typing import Protocol, runtime_checkable, Any
import torch
import torch.nn as nn

@runtime_checkable
class GenerativePipelineAdapter(Protocol):
    """Protocol for adapting generative diffusion & flow pipelines."""
    
    @property
    def pipe(self) -> Any:
        """Underlying Diffusers pipeline."""
        ...
        
    @property
    def backbone(self) -> nn.Module:
        """Generative backbone module (UNet2DConditionModel or Flux2Transformer2DModel)."""
        ...
        
    @property
    def current_timestep(self) -> float | int:
        """Current trajectory timestep (discrete int in [0, 1000] or continuous float in [0, 1])."""
        ...
        
    def set_inference_steps(self, num_steps: int) -> None:
        """Configures trajectory discretization."""
        ...

class Flux2TransformerPipelineAdapter:
    """Concrete adapter for Black Forest Labs FLUX.2 DiT models."""
    def __init__(self, pipe: Any):
        assert hasattr(pipe, "transformer"), "FLUX pipeline must possess .transformer backbone."
        assert hasattr(pipe, "scheduler"), "FLUX pipeline must possess .scheduler."
        self._pipe = pipe
        self._current_timestep: float = 0.0
        self._patch_transformer_forward()
        
    def _patch_transformer_forward(self) -> None:
        original_forward = self._pipe.transformer.forward
        def intercepted_forward(hidden_states, *args, timestep=None, **kwargs):
            if timestep is not None:
                self._current_timestep = timestep.item() if isinstance(timestep, torch.Tensor) else float(timestep)
            return original_forward(hidden_states, *args, timestep=timestep, **kwargs)
        self._pipe.transformer.forward = intercepted_forward
        
    @property
    def pipe(self) -> Any: return self._pipe
    @property
    def backbone(self) -> nn.Module: return self._pipe.transformer
    @property
    def current_timestep(self) -> float: return self._current_timestep
    def set_inference_steps(self, num_steps: int) -> None:
        self._pipe.scheduler.set_timesteps(num_steps)
        
    def extract_visual_tokens(self, act: torch.Tensor, height: int = 1024, width: int = 1024) -> torch.Tensor:
        """Extracts visual patch tokens via dynamic tail-slicing.
        
        FLUX.2 single-stream blocks concatenate text and packed image patch tokens:
        z_unified = [z_txt || z_img]. Since prompt tokenization length S_txt varies dynamically
        (e.g., 77 for short prompts, 2 for empty prompt c="", up to 512 with padding), static
        slicing (e.g. z[:, 512:, :]) either crashes on sequences shorter than 512 or discards valid
        image tokens, mutilating the 2D spatial grid (H/32 x W/32).
        Tail-slicing z[:, -S_img:, :] guarantees exact extraction of all S_img patch tokens.
        """
        img_seq_len = (height // 32) * (width // 32)
        if act.ndim == 3 and act.shape[1] >= img_seq_len:
            return act[:, -img_seq_len:, :]
        return act
```

### 5.2 Sparse Autoencoder (SAE) Contract

All SAE implementations—whether legacy SAeUron, first-party TopK, or JumpReLU—must expose:

```python
@runtime_checkable
class SparseAutoencoder(Protocol):
    """Universal interface for Sparse Autoencoders in diffusion models."""
    
    W_enc: torch.Tensor       # Shape: [d_in, num_latents] or nn.Linear
    W_dec: torch.Tensor       # Shape: [num_latents, d_in]
    b_dec: torch.Tensor       # Shape: [d_in]
    
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Computes sparse latent activations from centered input: f(x - b_dec)."""
        ...
        
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Reconstructs activation space: latents @ W_dec + b_dec."""
        ...
        
    @classmethod
    def load_from_disk(cls, path: str, device: torch.device, decoder: bool = True) -> "SparseAutoencoder":
        """Loads configuration and weights from directory containing cfg.json and sae.safetensors."""
        ...
```

### 5.3 NVIDIA Brev Infrastructure Contract

The Brev remote launcher adheres to Hydra launcher standards:

```yaml
# conf/infrastructure/brev.yaml
# @package _global_
defaults:
  - override /hydra/launcher: brev_remote
  - _self_

infrastructure_name: "brev"
data_root: "/home/ubuntu/workspace/data"
outputs_dir: "/home/ubuntu/workspace/outputs"

brev:
  gpu_name: "A100"          # "H100", "A100", "L40S", "RTX4090"
  num_gpus: 1
  min_disk_gb: 300
  stoppable: true
  auto_stop: true
  idle_timeout_min: 15      # Triggers brev-idle-watchdog.sh poweroff
  workspace_remote_path: "/home/ubuntu/workspace/diffusion-deep-dream-research"
```

### 5.4 Tiered Interpretability Evaluator Protocol

```python
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable, Sequence
from PIL import Image
import torch

@dataclass
class EvaluatorDiagnostics:
    spectral_score: float = 0.0
    tv_ratio: float = 0.0
    dinov2_coherence: float = 0.0
    vlm_clarity: float = 0.0
    vlm_recognizability: float = 0.0
    vlm_monosemantic_coherence: float = 0.0
    identified_concept: str = ""
    tier_reached: int = 1

@dataclass
class InterpretabilityResult:
    score: float  # Scalar in [0.0, 1.0]
    diagnostics: EvaluatorDiagnostics = field(default_factory=EvaluatorDiagnostics)

@runtime_checkable
class InterpretabilityEvaluator(Protocol):
    """Protocol for evaluating visualization batches across multiple seeds."""
    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: str | int | None = None,
    ) -> InterpretabilityResult:
        ...
```

---

## 6. Code Layout and Ownership Rules

```
diffusion-deep-dream-research/
├── conf/                                 # Declarative Hydra YAML configurations
│   ├── datasets/                         # Dataset configurations (UnlearnCanvas, SAE multi-domain)
│   ├── infrastructure/                   # Execution backends (local, athena, brev)
│   ├── models/                           # Foundation models, SAE checkpoints, LoRA adapters
│   ├── stages/                           # Per-stage parameter defaults (provision, capture, etc.)
│   └── transformation_robustness/        # Augmentation levels (level_0 to level_3)
├── diffusion_deep_dream_research/        # Core Python package
│   ├── config/                           # Pydantic schema validation (config_schema.py)
│   ├── core/                             # Backend engine
│   │   ├── data/                         # PyTorch datasets and prompt iterators
│   │   ├── hooks/                        # Forward hook abstractions (Capture, Steering)
│   │   ├── model/                        # Pipeline adapters and HookedModelWrapper
│   │   └── regularisation/               # Gradient transforms, spatial augmenters, penalties
│   ├── stages/                           # Standalone executable stages (s00 to s06)
│   └── utils/                            # Logging, file I/O, and tensor utilities
├── exploration/                          # Research notebooks and exploratory scripts
├── notebooks/                            # Interactive tutorial and inspection notebooks
├── scripts/                              # Inspector UI, interactive cluster scripts, watchdog daemons
├── tests/                                # Unit tests and mock implementations
├── research/                             # Architectural analyses, specs, and implementation plans
└── .agent/skills/                        # Reusable agent operational skills
```

### Ownership & Immutability Rules
1. **Existing Tracked Files**: Strictly immutable during planning and survey phases. All changes require an explicit milestone mandate.
2. **Research Directory (`research/`)**: Owned by research workers for technical specifications, layer discovery protocols, and rollout plans.
3. **Agent Operational Guides (`AGENTS.md`)**: Maintained in every non-hidden directory to provide directory-specific contracts, operational boundaries, and verification instructions.
4. **Agent Working States (`.agents/teamwork/`)**: Strictly private to individual agent instances. Agents must never write outside their designated state folder.
