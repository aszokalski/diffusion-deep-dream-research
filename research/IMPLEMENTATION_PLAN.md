# Modern DiT SAE Pipeline Tuning: Master Implementation Plan

## 1. Executive Summary & Strategic Roadmap Overview

This master implementation plan establishes the engineering and research roadmap for modernizing the mechanistic interpretability framework (`diffusion_deep_dream_research`) from its initial Stable Diffusion 1.4 foundation (arXiv:2605.08218) to modern Rectified Flow Diffusion Transformers, specifically **`black-forest-labs/FLUX.2-klein-base-4B`**.

The roadmap transitions the codebase from on-premise Slurm computing to **NVIDIA Brev cloud infrastructure**, replaces greedy stage-by-stage hyperparameter sweeps with **whole-pipeline multi-objective evolutionary tuning (NSGA-II)**, introduces a **Tiered Gated Agentic Interpretability Metric**, and specifies an **isolated Sparse Autoencoder (SAE) training stage** trained with a **20% empty-string caption dropout** protocol.

### The 5-Stage Minimal-Diff Philosophy
To eliminate regressions and ensure scientific rigor, we structure the rollout into five sequential, milestone-gated stages following the **minimal-diff principle**:
- Each stage must pass quantitative verification gates before proceeding.
- New capabilities are decoupled behind modular interfaces (`Protocol`, Hydra config groups).
- Existing tracked codebase files remain backward-compatible at all times.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   5-STAGE IMPLEMENTATION ROADMAP                                │
└────────────────────────────────┬────────────────────────────────────────────────────────────────┘
                                 │
  STAGE 1: Baseline Parity       │ • Unmodified SD 1.4 + Style50 + SAeUron on NVIDIA Brev
  [1.5 Person-Weeks | $45]       │ • Submitit/Brev launcher parity & idle watchdog validation
                                 ▼
  STAGE 2: Hydra & Evolution     │ • Standalone Hydra stage execution
  [2.0 Person-Weeks | $115]      │ • Tiered Agentic Interpretability Metric & 14D NSGA-II Tuning on SD 1.4
                                 ▼
  STAGE 3: Isolated SAE Training │ • Standalone TopK SAE training stage on SD 1.4 activations
  [1.5 Person-Weeks | $95]       │ • Dead neuron mitigation & reconstruction vs interpretability validation
                                 ▼
  STAGE 4: FLUX.2 & Dataset      │ • Generalized transformer adapter (`Flux2Transformer2DModel`)
  [2.5 Person-Weeks | $210]      │ • 25-block layer discovery protocol & 70k dataset with 20% caption dropout
                                 ▼
  STAGE 5: Full FLUX.2 Campaign  │ • Train 32x TopK SAE on optimal FLUX.2 block (d=3072, N=98,304)
  [2.5 Person-Weeks | $385]      │ • 2x2 Factorial Campaign: (SAE vs Raw) x (Evolutionary vs Stage-by-Stage)
                                 │ • Interactive Streamlit Inspector showcase
```

---

## 2. Stage Breakdown & Execution Specifications

---

### Stage 1: Baseline Parity on NVIDIA Brev (Unmodified SD 1.4 + Style50 + SAeUron)

#### 1.1 Objectives & Scope
Deploy and reproduce the author's original pipeline (arXiv:2605.08218) on NVIDIA Brev cloud infrastructure without mutating any core scientific logic. Validate Submitit/Brev launcher ergonomics and confirm that the dual-layer idle watchdog halts billing cleanly.

#### 1.2 Preconditions & Assets
- NVIDIA Brev account provisioned with managed SSH configuration (`~/.ssh/config`).
- Persistent disk volume (250GB) created and mounted.
- Target assets available: `CompVis/stable-diffusion-v1-4`, Style50 checkpoint (`conf/models/style50.yaml`), and `bcywinski/SAeUron` SAE weights.

#### 1.3 Concrete Tasks
1. **Infrastructure Configuration**:
   - Create `conf/infrastructure/brev.yaml` adhering to `conf/infrastructure/athena.yaml` parameter ergonomics.
   - Author remote execution entrypoints: `scripts/brev/setup-brev-env.sh` and `scripts/brev/brev-remote-runner.py`.
2. **Idle Watchdog Deployment**:
   - Install `/usr/local/bin/brev-idle-watchdog.sh` and `/etc/systemd/system/brev-idle-watchdog.service`.
   - Deploy `diffusion_deep_dream_research/utils/heartbeat.py` reporter.
3. **End-to-End Baseline Run**:
   - Execute Stage `s00_provision` to download SD 1.4 and Style50 assets to `/home/ubuntu/workspace/assets`.
   - Execute Stage `s01_capture` through `s06_representation` on a test cohort of 10 channels (5 raw Style50 channels, 5 SAeUron channels).
   - Launch `scripts/inspector.py` to visually verify reproduced DeepDream images against paper figures.

#### 1.4 Verification Gates
- [ ] Pipeline completes all stages (`s00` through `s06`) with exit code 0.
- [ ] Generated GIF visualizations in `outputs/` replicate visual features documented in arXiv:2605.08218.
- [ ] Watchdog dry-run confirms idle detection and poweroff command issuance after 15 minutes of inactivity.

#### 1.5 Resource Budget
- **Engineering Effort**: 1.5 Person-Weeks (7.5 Person-Days).
- **GPU Profile**: Profile Beta (NVIDIA A100 SXM4 80GB at $1.80/hr).
- **GPU Allocation**: 20 GPU Hours.
- **Estimated Compute Cost**: $36.00 + $12.00 storage = **$48.00**.

---

### Stage 2: Standalone Hydra Execution, Agentic Metric & Evolutionary Tuning (SD 1.4)

#### 2.1 Objectives & Scope
Decouple pipeline stages for individual execution via Hydra overrides, introduce the **Tiered Gated Agentic Interpretability Metric**, and validate whole-pipeline evolutionary parameter tuning (NSGA-II) on the original Stable Diffusion 1.4 model before tackling DiTs.

#### 2.2 Preconditions
- Successful completion of Stage 1 baseline reproduction.
- Open-weights DINOv2 (`dinov2_vitl14`) accessible on remote instance.
- VLM API keys (Anthropic Claude 3.5 Sonnet / OpenAI GPT-4o) configured in environment.

#### 2.3 Concrete Tasks
1. **Hydra Stage Decoupling**:
   - Verify and ensure each stage script (`s01` through `s06`) can be invoked independently from CLI with explicit artifact path overrides (e.g. `python main.py stage=deep_dream prior_results_dir=...`).
2. **Interpretability Metric Implementation**:
   - Author `diffusion_deep_dream_research/core/metrics/interpretability_metric.py` implementing `InterpretabilityEvaluator` protocol, `MockInterpretabilityEvaluator`, and `TieredGatedInterpretabilityEvaluator`.
   - Validate Tier 1 FFT spectral roll-off and Tier 2 DINOv2 cosine similarity on historical baseline images.
3. **Whole-Pipeline Evolutionary Optimizer**:
   - Author `diffusion_deep_dream_research/core/evolution/` containing:
     - `genome.py`: 14-dimensional `WholePipelineGenome`.
     - `nsga2.py`: Multi-objective genetic algorithm (Objectives: Interpretability, Steps $N$, Diversity).
     - `evolution_runner.py`: Hydra entrypoint orchestrating generational evaluation across Brev workers.
4. **Validation Campaign on SD 1.4**:
   - Run 15-generation NSGA-II optimization ($\mu=16$) on 8 test features.
   - Extract Pareto frontier and compare top-performing genome against paper defaults.

#### 2.4 Verification Gates
- [ ] Unit tests pass for `MockInterpretabilityEvaluator` and `TieredGatedInterpretabilityEvaluator`.
- [ ] NSGA-II successfully generates non-dominated Pareto front showing trade-off between optimization steps and interpretability score.
- [ ] Top evolutionary individual achieves equal or superior visual clarity with $\ge 30\%$ fewer gradient ascent steps than baseline.

#### 2.5 Resource Budget
- **Engineering Effort**: 2.0 Person-Weeks (10 Person-Days).
- **GPU Profile**: Profile Beta (NVIDIA A100 SXM4 80GB at $1.80/hr).
- **GPU Allocation**: 60 GPU Hours (includes 5-hr buffer for multi-objective exploration).
- **Estimated Compute Cost**: $108.00 + $22.00 storage/API = **$130.00**.

---

### Stage 3: Isolated SAeUron SAE Training Pipeline & Verification (SD 1.4)

#### 3.1 Objectives & Scope
Build a standalone, first-party SAE training stage (`s07_train_sae.py`) based on arXiv:2501.18052 and modern TopK/JumpReLU architectures. Decouple the codebase from the missing `submodules/SAeUron` dependency while ensuring complete checkpoint compatibility with existing hooks.

#### 3.2 Preconditions
- Stages 1 and 2 validated.
- Clean worktree without broken submodule imports.

#### 3.3 Concrete Tasks
1. **Standalone SAE Core Package**:
   - Author `diffusion_deep_dream_research/core/sae/` implementing:
     - `sae_model.py`: Native PyTorch implementation of `TopKSae`, `JumpReLUSae`, and `StandardSae` supporting centering bias $b_{dec}$ and unit-norm decoder constraints.
     - `trainer.py`: SAE training loop with AdamW, learning rate warmup, auxiliary reconstruction loss for dead neuron revival, and explained variance tracking.
2. **Hydra Training Stage Configuration**:
   - Create `conf/stages/train_sae.yaml` and schema dataclass `TrainSaeStageConfig`.
3. **Activation Streaming Dataset**:
   - Implement `ActivationBuffer` to stream cached forward activations without multi-terabyte disk I/O.
4. **Verification Training on SD 1.4 UNet**:
   - Train a TopK SAE ($k=32$, expansion $16\times$, $d=1280$) on `up_blocks.1.attentions.1` activations.
   - Evaluate against reference `bcywinski/SAeUron` checkpoint:
     - Reconstruction MSE.
     - Explained Variance ($\ge 85\%$).
     - Dead neuron percentage ($< 5\%$).
   - Run Stage `s04_prior` and `s05_deep_dream` with the newly trained SAE checkpoint to confirm visual parity.

#### 3.4 Verification Gates
- [ ] Standalone SAE passes test suite (`tests/sae/test_sae_training.py`).
- [ ] Trained SAE achieves $>85\%$ explained variance with $<5\%$ dead neurons at $L_0=32$.
- [ ] Steered prior generation (`s04_prior`) and DeepDream (`s05_deep_dream`) function identically when loading the trained checkpoint.

#### 3.5 Resource Budget
- **Engineering Effort**: 1.5 Person-Weeks (7.5 Person-Days).
- **GPU Profile**: Profile Alpha (NVIDIA H100 SXM5 80GB at $3.20/hr).
- **GPU Allocation**: 30 GPU Hours (includes 5-hr buffer for hyperparameter restarts).
- **Estimated Compute Cost**: $96.00 + $20.00 storage = **$116.00**.

---

### Stage 4: FLUX.2-klein-base-4B Generalization, Layer Discovery & SAE Dataset Curation

#### 4.1 Objectives & Scope
Generalize the model wrapper and pipeline adapter to support Rectified Flow Diffusion Transformers (`Flux2Transformer2DModel`), conduct the 25-block quantitative layer discovery protocol, and curate the 70,000 multi-domain SAE training dataset with **20% empty-string caption dropout**.

#### 4.2 Preconditions
- Diffusers updated/adapted to support `Flux2Transformer2DModel` and `AutoencoderKLFlux2`.
- Hugging Face access to `black-forest-labs/FLUX.2-klein-base-4B` and `Qwen/Qwen3-4B`.

#### 4.3 Concrete Tasks
1. **Transformer Pipeline Adapter Generalization**:
   - Generalize `ModifiedDiffusionPipelineAdapter` and `HookedModelWrapper` to dynamically detect `pipe.transformer` alongside `pipe.unet`.
   - Support continuous Euler flow-matching timesteps $t \in [1.0, 0.0]$.
   - Implement dynamic tail-slicing for visual patch tokens in `reshape_to_batch_spatial_channels`: slice image tokens from the sequence tail ($z[:, -S_{\text{img}}:, :]$ where $S_{\text{img}} = (H/32) \times (W/32)$) in single-stream blocks, ensuring robust invariance across variable-length prompts, dynamic padding, and empty prompts ($c = \text{""}$).
2. **Layer Discovery Probe Battery**:
   - Execute the 4-probe quantitative analysis across all 25 blocks:
     - Probe 1: Multi-concept linear probe separability (MS-COCO, Style50, DTD).
     - Probe 2: Cross-modal Centered Kernel Alignment (CKA) against Qwen3-4B embeddings.
     - Probe 3: Intrinsic dimensionality (Participation Ratio) and kurtosis.
     - Probe 4: Causal steering magnitude and Jacobian condition number.
   - Formally select the primary target layer for SAE training (Candidate: `single_transformer_blocks.7`).
3. **Dataset Curation with 20% Caption Dropout**:
   - Curate the 70,000 stratified dataset:
     - 25,000 MS-COCO with ShareGPT4V dense captions.
     - 20,000 WikiArt / Style50 / UnlearnCanvas style samples.
     - 5,000 PartiPrompts challenge prompts.
     - 10,000 Describable Textures Dataset (DTD) samples.
     - Enforce exact **20% empty-string (`""`) caption dropout** across all subsets.
   - Pre-compute and cache clean VAE latents $z_0$ and Qwen3-4B text embeddings $c$ to persistent NVMe ($< 21\text{ GB}$).

#### 4.4 Verification Gates
- [ ] `HookedModelWrapper` successfully intercepts and hooks `Flux2Transformer2DModel` layers.
- [ ] Layer discovery protocol produces comprehensive ranking report selecting primary block.
- [ ] Pre-computed cache ($< 21\text{ GB}$) is generated, verified, and checksummed on Brev persistent NVMe.
- [ ] Caption dropout audit confirms exactly 20.0% ($\pm 0.5\%$) of cached prompt embeddings represent null prompts (`""`).

#### 4.5 Resource Budget
- **Engineering Effort**: 3.5 Person-Weeks (17.5 Person-Days, revised up from 2.5 wks to reflect FLUX.2 MMDiT adaptation and 25-block discovery complexity).
- **GPU Profile**: Profile Alpha (H100 SXM5 at $3.20/hr) + Profile Beta (A100 at $1.80/hr).
- **GPU Allocation**: 55 H100 Hours + 45 A100 Hours = 100 GPU Hours (includes 30-hr contingency buffer for layer discovery sweeps).
- **Estimated Compute Cost**: $176.00 (H100) + $81.00 (A100) + $48.00 storage/buffer = **$305.00**.

---

### Stage 5: Full End-to-End FLUX.2-klein-base-4B Campaign

#### 5.1 Objectives & Scope
Train the 32x overcomplete TopK SAE ($d=3072, N=98,304, k=32$) on the optimal FLUX.2 block, execute a full $2 \times 2$ factorial evaluation campaign (With vs. Without SAE $\times$ Evolutionary vs. Stage-by-Stage Tuning), and deploy the interactive Streamlit Inspector.

#### 5.2 Preconditions
- Stages 1 through 4 successfully passed.
- Pre-computed cache verified on Brev persistent disk.

#### 5.3 Concrete Tasks
1. **Large-Scale SAE Training**:
   - Train TopK SAE on `single_transformer_blocks.7` image activations using fast closed-form forward-noised streaming on NVIDIA H100 SXM5.
   - Target metrics: Explained Variance $\ge 88\%$, Dead Neurons $< 3\%$, $L_0 = 32$.
   - Save production checkpoint and export dictionary $W_{dec} \in \mathbb{R}^{98304 \times 3072}$.
2. **Factorial Research Campaign ($2 \times 2$ Matrix)**:
   - **Track 1A (Raw Neurons + Stage-by-Stage)**: Traditional sweeps on raw DiT channels.
   - **Track 1B (Raw Neurons + Whole-Pipeline NSGA-II)**: Evolutionary tuning on raw channels.
   - **Track 2A (SAE Features + Stage-by-Stage)**: Traditional sweeps on 32x TopK SAE features.
   - **Track 2B (SAE Features + Whole-Pipeline NSGA-II)**: Full evolutionary tuning on 32x TopK SAE features.
   - Evaluate across 100 benchmark features using Tiered Gated Agentic Interpretability Metric.
3. **Optional Style50 LoRA Control Track**:
   - Train lightweight LoRA ($r=16$, $<18\text{M}$ params) on Style50 benchmark to establish exact closed-set parity with arXiv:2605.08218.
4. **Interactive Showcase Deployment**:
   - Populate `s06_representation` channel shards and deploy Streamlit `scripts/inspector.py`.

#### 5.4 Verification Gates
- [ ] SAE training converges with $>88\%$ explained variance and zero gradient instability.
- [ ] Full $2 \times 2$ factorial matrix completes across all 100 benchmark features.
- [ ] Statistical analysis confirms Track 2B (SAE + Evolution) achieves highest composite interpretability score and lowest artifact ratio ($p < 0.001$).
- [ ] Streamlit inspector displays interactive 3D activity curves, DeepDream optimization steps, and VLM diagnostic reports.

#### 5.5 Resource Budget
- **Engineering Effort**: 2.5 Person-Weeks (12.5 Person-Days).
- **GPU Profile**: Profile Alpha (H100 SXM5 at $3.20/hr) + Profile Beta (A100 at $1.80/hr).
- **GPU Allocation**: 80 H100 Hours + 110 A100 Hours = 190 GPU Hours (includes 55-hr buffer for spot preemption re-runs and convergence validations).
- **Estimated Compute Cost**: $256.00 (H100) + $198.00 (A100) + $97.00 storage/VLM/buffer = **$551.00**.

---

## 3. Comprehensive Project Budget & Resource Allocation Matrix

### 3.1 Overall Budget Breakdown Table

| Rollout Stage | Focus & Deliverable | Engineering Effort | Primary GPU Profile | GPU Hours | Compute Cost (USD) | Storage, API & Buffer (USD) | Total Stage Cost (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** | Baseline Parity on Brev (SD 1.4 + Style50) | 1.5 wks (7.5 d) | A100 SXM4 | 20 hrs | $36.00 | $12.00 | **$48.00** |
| **Stage 2** | Hydra Decoupling, Metric & Evolution (SD 1.4) | 2.0 wks (10 d) | A100 SXM4 | 60 hrs | $108.00 | $22.00 | **$130.00** |
| **Stage 3** | Isolated SAeUron SAE Training & Verification | 1.5 wks (7.5 d) | H100 SXM5 | 30 hrs | $96.00 | $20.00 | **$116.00** |
| **Stage 4** | FLUX.2 Adaptation, Discovery & 70k Dataset | 3.5 wks (17.5 d)| H100 + A100 | 100 hrs | $257.00 | $48.00 | **$305.00** |
| **Stage 5** | Full End-to-End FLUX.2 Factorial Campaign | 2.5 wks (12.5 d)| H100 + A100 | 190 hrs | $454.00 | $97.00 | **$551.00** |
| **TOTALS** | **End-to-End Campaign Delivery (with ~28% Contingency)** | **11.0 wks (55 d)**| **H100 + A100** | **400 hrs** | **$951.00** | **$199.00** | **$1,150.00** |

*Pricing Assumptions & 25–30% Contingency Buffer Breakdown*:
- **NVIDIA H100 SXM5 80GB**: $3.20 / compute hour.
- **NVIDIA A100 SXM4 80GB**: $1.80 / compute hour.
- **Persistent NVMe Storage (250GB)**: $25.00 / month across an 11-week project lifecycle (2.75 months $\approx \$75.00$).
- **VLM API Calls**: Anthropic Claude 3.5 Sonnet / OpenAI GPT-4o for Tiered Gated evaluation ($\sim \$60.00$).
- **25–30% Contingency Buffer Integration**:
  - **GPU Compute Slack**: Baseline execution required 305 GPU-hours. The revised allocation provides **400 total GPU-hours** (+95 GPU-hours / +31.1% buffer, representing $\sim \$220$ in compute cushion) to absorb spot preemption restarts, failed runs, hyperparameter retries, and exploratory layer sweeps.
  - **Storage & Overhead Slack**: Persistent NVMe disk retention and API retry tokens budgeted at $\sim \$64$ buffer.
- **Total GPU Allocation**: **400 GPU Hours** (up from 305).
- **Total Engineering Effort**: **11.0 Person-Weeks (55 Person-Days)** (up from 10.0).
- **Total Project Campaign Budget**: **$1,150.00 USD** (up from $850.00).

---

## 4. Risk Assessment, Threat Mitigation & Rollback Protocol

| Identified Risk | Severity | Likelihood | Impact on Project | Concrete Mitigation Strategy |
| :--- | :---: | :---: | :--- | :--- |
| **Cloud Idle Cost Runaway** | High | Medium | Budget exhaustion if worker hangs unattended. | **Dual-Layer Idle Watchdog**: 15-minute hard shutdown triggered by zero GPU util + stale `.heartbeat`. Stoppable instances preserve state. |
| **SAE Training Activation OOM / I/O Stalls** | High | Low | Training halts or disk bills exceed $2,500. | **Fast Closed-Form Forward-Noising**: Cache only clean latents ($z_0$) and text embeddings ($c$) ($< 21\text{ GB}$). Generate noisy $z_t$ on GPU in closed form. |
| **VLM API Rate Limits & Cost Explosion** | Medium | Medium | Evolutionary algorithm stalls during generation scoring. | **Tiered Gated Evaluation**: Tier 1 (FFT) and Tier 2 (DINOv2) prune $>65\%$ of candidates before calling VLM. Local mock evaluator available for CI. |
| **FLUX.2 diffusers API Incompatibility** | Medium | Low | Hooking breaks on new diffusers versions. | Pin exact package versions in virtualenv; encapsulate hooking inside `HookedModelWrapper` protocol. |
| **Genetic Drift / Mode Collapse in NSGA-II** | Low | Medium | Evolutionary individuals produce identical static textures. | **Diversity Objective ($f_{\text{diversity}}$)**: Directly penalizes cross-seed DINOv2 cosine collapse. |

### Rollback Protocols:
- **Stage 2 Rollback**: If evolutionary tuning fails to converge, fall back to author's default stage-by-stage parameters via standard Hydra configs (`conf/stages/prior.yaml`, `conf/stages/deep_dream.yaml`).
- **Stage 4 Rollback**: If layer discovery reveals poor steerability in late single-stream blocks, immediately fallback to primary Candidate 1 (`transformer_blocks.4`, final double-stream block), which features partitioned image/text streams.
- **Stage 5 Rollback**: If FLUX.2 base model demonstrates excessive polysemanticity in zero-shot steering, activate the Style50 LoRA control track to constrain concept evaluation to the closed 50-class artistic domain.

---

## 5. Milestone Governance & Sign-Off Checklist

```
[ ] MILESTONE 1 (Day 8): Baseline Brev Parity
    - 10-channel SD 1.4 baseline verified.
    - Idle watchdog tested and active.

[ ] MILESTONE 2 (Day 18): Evolutionary Optimization Verified
    - Standalone Hydra execution functional.
    - 14D NSGA-II discovers Pareto frontier on SD 1.4.

[ ] MILESTONE 3 (Day 26): Standalone SAE Pipeline Operational
    - TopK SAE trained on SD 1.4 achieves >85% explained variance.
    - Decoupled from submodules/SAeUron checkout dependency.

[ ] MILESTONE 4 (Day 38): FLUX.2 Adaptation & Dataset Ready
    - Model adapter generalized for Flux2Transformer2DModel.
    - 70k dataset with 20% caption dropout pre-cached (<21 GB).

[ ] MILESTONE 5 (Day 50): Final Research Deliverable
    - 32x TopK SAE trained on FLUX.2 block.
    - 2x2 Factorial campaign complete across 100 features.
    - Inspector UI displaying publication-quality results.
```
