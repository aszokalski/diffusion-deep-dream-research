# Project: Modern DiT SAE Pipeline Tuning & Visual Interpretability Architecture

## Architecture
The system extends the Latent Visualization by Optimization (LVO) framework (Szokalski & Modrzejewski, arXiv:2605.08218) from convolutional U-Net architectures (SD 1.5) to modern Diffusion Transformers (DiTs) equipped with Sparse Autoencoders (SAEs) (Cywiński & Deja, arXiv:2501.18052).

```
[Prompt / Text Embeddings (T5-XXL / CLIP)]
                  │
                  ▼
   [Modern DiT Backbone (PixArt-Sigma / DiT-XL/2 / FLUX)]
                  │
                  ▼ Forward hooks at intermediate blocks (e.g. Blocks 12-20)
       [Hooked Token Activations h_t] ── (stratified timesteps t in [0, 1000])
                  │
                  ▼ Buffering & Batching (Subsampled spatial tokens)
         [SAE Training Pipeline] (BatchTopK / JumpReLU + AuxK Loss)
                  │
                  ▼ Trained Feature Dictionary (W_dec, W_enc)
       [Timestep Activity Window & Feature Steering Prior Initialization]
                  │
                  ▼ Latent Visualization by Optimization (LVO) Loop
                  │   - Jitter / spatial transformations
                  │   - Schedule-matched noise injection
                  │   - SAE feature maximization: -f_i(h_t)
                  │   - Latent regularization: TV, L2, range
                  ▼
          [Decoded Images] ──► [Agentic Interpretability Metric]
                                        │
                                        ▼ Fitness Score
                    [Whole-Pipeline Evolutionary Optimizer]
                          (NSGA-II / CMA-ES / MAP-Elites)
```

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | AGENTS.md Directory Guides | Operational guides across all 11 repository directories detailing purpose, tools, commands, and rules | M1 | Survey 1 |
| 2 | Modern DiT Candidate Evaluation | Evaluation of PixArt-Sigma, DiT-XL/2, FLUX.1, SD3.5 across architecture, compute, open weights, and LVO suitability | M2 | Survey 2 |
| 3 | BatchTopK & JumpReLU SAE Architecture | Mathematical formulation of BatchTopK with AuxK loss and JumpReLU for diffusion activations | M2 | Survey 2 |
| 4 | Diffusion Trajectory Activation Collection | Multi-timestep activation collection, token subsampling, and memory-mapped caching | M2 | Survey 2 |
| 5 | Modular Hydra Configuration Schema | Dynamic configuration system where selecting `model` automatically configures dependencies and pipeline stages | M2 | Survey 1 & 2 |
| 6 | Nvidia Brev Execution Architecture | `BrevExecutor` and launcher templates providing submitit/Slurm parity (rsync, SSH, async lifecycle, watchdog) | M3 | Survey 3 |
| 7 | Agentic Interpretability Metric Placeholder | Tiered Gated Evaluator (Fourier spectral roll-off, DINOv2 self-similarity, VLM rubrics) returning [0.0, 1.0] | M3 | Survey 3 |
| 8 | Whole-Pipeline Evolutionary Tuning Architecture | Genome representation, population mechanics (NSGA-II/MAP-Elites), and fitness evaluation isolating SAE training | M4 | Survey 3 |
| 9 | Consolidated Implementation Plan (/plan) | Consolidated implementation plan synthesized in research/ ready for review | M4 | Surveys 1, 2, 3 |
| 10 | Verification & Forensic Audit | Verification of zero edits to existing codebase, clean git status, and complete deliverables | M5 | Integrity Policy |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Operational Guides (AGENTS.md) | Author AGENTS.md in all 11 directories | Survey complete | IN_PROGRESS |
| M2 | Modern DiT Selection & SAE Training | Research docs for DiT selection, SAE architecture (arXiv:2501.18052), and Hydra schema | Survey complete | IN_PROGRESS |
| M3 | Nvidia Brev & Interpretability Metric | Research docs for Brev execution scripting and tiered agentic interpretability metric | Survey complete | IN_PROGRESS |
| M4 | Evolutionary Tuning & Implementation Plan | Evolutionary pipeline tuning architecture and consolidated implementation plan | M2, M3 | PLANNED |
| M5 | Final Verification & Forensic Audit | Forensic integrity audit, test verification, zero-edit audit, final review | M1, M2, M3, M4 | PLANNED |

## Interface Contracts
### 1. Agentic Interpretability Metric Interface
```python
def evaluate_interpretability(
    images: list[Any],
    feature_metadata: dict[str, Any] | None = None,
) -> float:
    """
    Evaluates interpretability score for a batch of visualization images.
    Returns: float in [0.0, 1.0] (0 = noise/over-smoothed, 1 = crisp semantic concept).
    """
```

### 2. Brev Executor Interface (Submitit Parity)
```python
class BrevExecutor:
    def __init__(self, folder: Path | str, gpu_name: str = "L40S", min_disk_gb: int = 200, ...): ...
    def submit(self, fn: Callable, *args, **kwargs) -> BrevJob: ...
```

### 3. SAE Module Interface
```python
class DiffusionSAE(nn.Module):
    def encode(self, x: torch.Tensor) -> torch.Tensor: ...
    def decode(self, f: torch.Tensor) -> torch.Tensor: ...
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]: ...
```

## Code Layout
- `research/`: Markdown research documents, comparative traces, and design proposals.
  - `research/dit_selection.md`
  - `research/sae_architecture.md`
  - `research/hydra_configuration_schema.md`
  - `research/nvidia_brev_scripting.md`
  - `research/agentic_interpretability_metric.md`
  - `research/evolutionary_pipeline_tuning.md`
  - `research/IMPLEMENTATION_PLAN.md` (and symlink or alias for `/plan`)
- `AGENTS.md`: Operational guides at:
  - `/AGENTS.md`
  - `diffusion_deep_dream_research/AGENTS.md`
  - `diffusion_deep_dream_research/modeling/AGENTS.md`
  - `docs/AGENTS.md`
  - `models/AGENTS.md`
  - `notebooks/AGENTS.md`
  - `references/AGENTS.md`
  - `reports/AGENTS.md`
  - `reports/figures/AGENTS.md`
  - `tests/AGENTS.md`
  - `research/AGENTS.md`
- Existing codebase files: UNTOUCHED.
