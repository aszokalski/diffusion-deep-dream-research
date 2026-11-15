# Research Directory Operational Guide (`research/`)

## 1. Directory Purpose
`research/` serves as the authoritative research and technical specification repository for extending the diffusion visualization framework to `black-forest-labs/FLUX.2-klein-base-4B`, Sparse Autoencoder (SAE) training, NVIDIA Brev infrastructure, and whole-pipeline evolutionary tuning.

## 2. Key Components and Files
- `01_FLUX2_ARCHITECTURAL_ANALYSIS.md`: Architectural specification of FLUX.2-klein-base-4B (4.1B parameters, 25 transformer blocks [5 double + 20 single], $d_{\text{model}} = 3072$, VAE latent resolution $32 \times (H/16) \times (W/16)$, $2\times 2$ patch packing to 128 input channels, Qwen3-4B text encoder with 3 concatenated layers at $d=7680$).
- `02_DISTILLATION_TRADEOFFS_AND_WEIGHTS.md`: Rationale for un-distilled base model over step-distilled variants (Schnell), continuous CFG sweeps ($w \in [1.0, 7.5]$), smooth Rectified Flow vector field continuity, and ecosystem audit of open-weights SAEs.
- `03_LAYER_DISCOVERY_PROTOCOL.md`: Protocol for layer discovery across all 25 blocks using 4 probes: Multi-Concept Linear Separability, Cross-Modal CKA, Intrinsic Dimension (Participation Ratio) & Kurtosis, and Causal Steering.
- `04_FINE_TUNING_AND_STYLE50_LORA.md`: Theoretical arguments rejecting full fine-tuning of base FLUX.2 and specifying the lightweight Style50 LoRA control track ($r=16$) for closed-set parity with arXiv:2605.08218.
- `05_SAE_TRAINING_METHODOLOGY.md`: Specification of TopK ($k=32$, expansion $32\times$) and JumpReLU SAE architectures, dead neuron mitigation via auxiliary loss, and fast forward-noising cache ($<21\text{ GB}$).
- `06_DATASET_AND_CAPTION_DROPOUT.md`: Design of the stratified ~70k multi-domain dataset (MS-COCO, WikiArt/Style50, PartiPrompts, DTD) and mathematical rationale for 20% empty-string caption dropout to prevent text-echo latents and calibrate $b_{\text{dec}}$.
- `07_BREV_INFRASTRUCTURE_DESIGN.md`: NVIDIA Brev cloud infrastructure architecture (`conf/infrastructure/brev.yaml`), Submitit/Slurm ergonomic parity, and GPU instance profiles (H100 SXM5, A100 SXM4, L40S).
- `08_IDLE_GPU_WATCHDOG_SPEC.md`: Dual-layer idle watchdog daemon specification (`brev-idle-watchdog.sh` and systemd unit) to automatically terminate idle cloud instances after 15 minutes.
- `09_WHOLE_PIPELINE_EVOLUTIONARY_TUNING.md`: Architecture for whole-pipeline evolutionary tuning (NSGA-II) across the joint parameter space of `s04_prior` and `s05_deep_dream`, contrasting with greedy stage-by-stage sweeps.
- `10_AGENTIC_INTERPRETABILITY_METRIC.md`: Tiered Gated Interpretability Evaluator interface (Tier 1 Spectral FFT $\rightarrow$ Tier 2 DINOv2 $\rightarrow$ Tier 3 Multi-Rubric VLM Judge).
- `IMPLEMENTATION_PLAN.md`: 5-stage gradual minimal-diff rollout roadmap with task breakdown, verification criteria, and engineering effort/GPU-hour/cost estimates.

## 3. Dependencies and Relationships
- Translates foundational requirements from arXiv:2605.08218 (Author's Base Paper) and arXiv:2501.18052 (SAeUron).
- Informs implementation milestones in `PROJECT.md` and provides concrete implementation guides for code under `diffusion_deep_dream_research/`.

## 4. Interfaces and Contracts
- Research specifications in this directory are peer-reviewed markdown documents.
- Any architectural change to models, training pipelines, or infrastructure must be grounded in these research specifications.

## 5. Operational Instructions for AI Agents
- **Strict Ownership**: Research specification documents in this directory are managed by research specialists. Do not modify or delete existing research specifications.
- **Reference Authority**: Always consult `IMPLEMENTATION_PLAN.md` before executing any phase of implementation or benchmarking.
- **Verification**: Ensure all markdown files maintain valid headers, citations, and mathematical notation.
