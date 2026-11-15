## 2026-11-11T19:00:20Z
You are Worker B (Replacement): FLUX2 SAE Research Specialist.
Your State Folder is: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_research_flux2_2/
You MUST read /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/ORIGINAL_REQUEST.md before doing anything else.

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

CRITICAL TOOL EXECUTION RULE:
- NEVER set BypassSandbox=true in run_command. Always use standard sandboxed commands (BypassSandbox=false or omitted). Setting BypassSandbox=true triggers a blocking user permission modal and will stall your execution.
- Use write_file and read_file to inspect and author all assigned files.

STRICT CONSTRAINTS:
- Do NOT edit or delete ANY existing tracked codebase files.
- git status --porcelain must show zero modified tracked files.
- Do NOT run any remote compute or mutating operations.
- You have EXCLUSIVE write ownership of:
  1. research/01_FLUX2_ARCHITECTURAL_ANALYSIS.md
  2. research/02_DISTILLATION_TRADEOFFS_AND_WEIGHTS.md
  3. research/03_LAYER_DISCOVERY_PROTOCOL.md
  4. research/04_FINE_TUNING_AND_STYLE50_LORA.md
  5. research/05_SAE_TRAINING_METHODOLOGY.md
  6. research/06_DATASET_AND_CAPTION_DROPOUT.md
- You must NOT modify files owned by Worker A (AGENTS.md, skills, PROJECT.md) or Worker C (07-10, IMPLEMENTATION_PLAN.md).

INPUT ARTIFACTS:
Read survey handoffs from:
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_2/handoff.md
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md

TASKS:
Author 6 in-depth, publication-quality research documents in research/:

1. research/01_FLUX2_ARCHITECTURAL_ANALYSIS.md:
   - Complete technical specifications of black-forest-labs/FLUX.2-klein-base-4B.
   - 4B base Rectified Flow DiT, 25 transformer blocks (5 double-stream + 20 single-stream) at d_model = 3072.
   - AutoencoderKLFlux2 with vae.bn and 2x2 patch packing (spatial latent resolution, channel packing, batch norm).
   - Qwen3-4B text encoder (hidden dimension, context tokens, pooling, 3 layers concatenated to 7680 dim).
   - FlowMatchEulerDiscreteScheduler (rectified flow ODE integration, velocity v = dx/dt, shift parameter, dynamic shift).

2. research/02_DISTILLATION_TRADEOFFS_AND_WEIGHTS.md:
   - Deep evaluation of why un-distilled base FLUX.2 is preferred over step-distilled (e.g. Schnell) and larger FLUX variants.
   - Guidance scale flexibility (continuous CFG sweeps w in [1.0, 7.5] vs distillation collapse).
   - ODE trajectory linearity and continuous vector fields vs shortcut jump operators.
   - Gradient attribution and DeepDream stability (well-conditioned gradients vs adversarial high-frequency noise).
   - Memory footprint and single-GPU VRAM envelope on Brev.
   - Ecosystem audit documenting that ZERO open-weights SAEs exist for FLUX.2 Klein 4B transformer blocks.

3. research/03_LAYER_DISCOVERY_PROTOCOL.md:
   - Concrete layer discovery protocol across all 25 blocks (5 double-stream + 20 single-stream).
   - Hook attachment points across double- and single-stream blocks.
   - Token slicing rule (z[:, S_txt:, :]) for single-stream blocks.
   - 4 quantitative probes: Linear Concept Separability, Centered Kernel Alignment (CKA), Intrinsic Dimension & Kurtosis / Participation Ratio, and Causal Steering / Spectral Condition.
   - Detailed justification of primary candidate target layers (transformer_blocks.4, single_transformer_blocks.7, single_transformer_blocks.11).

4. research/04_FINE_TUNING_AND_STYLE50_LORA.md:
   - Deep evaluation of why base FLUX.2 should NOT undergo full fine-tuning (preserves canonical generative manifold, avoids catastrophic forgetting, prevents ODE trajectory distortion, compute/memory barriers).
   - Complete architectural and training specification of the optional Style50 LoRA control track for closed-set parity with arXiv:2605.08218 (r=16, <18M params, attention projection targets, differential representation analysis).

5. research/05_SAE_TRAINING_METHODOLOGY.md:
   - Isolated SAE training stage steered via Hydra based on arXiv:2501.18052 (SAeUron).
   - Architectural comparison: Standard TopK vs JumpReLU vs Gated for DiT activations.
   - Sparsity control (L0 vs L1 shrinkage), dead neuron mitigation (auxiliary reconstruction loss, ghost gradients), reconstruction loss vs interpretability trade-off.
   - Activation caching vs on-the-fly collection over flow matching trajectories: solving the >27 TB storage bottleneck via fast closed-form forward-noising (z_t = (1-t)z_0 + t\epsilon) backed by pre-computed VAE latent & text embedding cache (<21 GB).

6. research/06_DATASET_AND_CAPTION_DROPOUT.md:
   - Stratified multi-domain dataset composition (~70k samples: MS-COCO with dense ShareGPT4V captions, WikiArt/UnlearnCanvas/Style50, PartiPrompts, DTD, and unconditional null-prompts).
   - Trajectory sampling mechanics (fast forward-noising and on-policy trajectory mix across t in [0, 1]).
   - Mathematical formulation and fundamental rationale for 20% empty-string ("") caption dropout: eliminating text-echo latents, capturing the unconditional visual prior, and calibrating decoder bias b_dec \approx E[x] against the unconditional operating point of DeepDream optimization (_empty_embeddings in hooked_model_wrapper.py).

VERIFICATION:
Run `git status --porcelain` (with standard sandboxed run_command) to verify that no tracked files were modified or deleted.
Verify all 6 files are complete, thorough, with formulas, tables, and citations.
Write your completion report to your state folder handoff.md:
/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_research_flux2_2/handoff.md
Send a completion message back to the orchestrator.
