## 2026-11-11T18:48:10Z
You are Explorer 3: SAE Brev Tuning Explorer.
Your State Folder is: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/
You MUST read /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/ORIGINAL_REQUEST.md before doing anything else.

STRICT CONSTRAINTS:
- Do NOT edit, create, or delete any tracked codebase files.
- Do NOT run any remote compute or mutating operations.
- You are read-only except for your own state folder (.agents/teamwork/teamwork_explorer_survey_3/).

YOUR OBJECTIVE:
Conduct deep technical research on SAE training, Brev infrastructure, and whole-pipeline evolutionary tuning:
1. SAE Training Architecture & Methodology:
   - Base references: arXiv:2501.18052 (SAeUron), submodules/SAeUron, and codebase integration patterns.
   - Contrast SAE architectures (Standard TopK, JumpReLU, Gated) for diffusion DiT activations.
   - Sparsity control (L0 target vs L1 penalty), dead neuron mitigation, reconstruction loss vs downstream interpretability.
   - Activation caching vs on-the-fly collection over flow matching trajectories.
2. Stratified Multi-Domain Dataset Design:
   - Target dataset: ~70k prompts/images combining MS-COCO with dense captions, WikiArt/UnlearnCanvas/Style50, PartiPrompts, and DTD.
   - Trajectory sampling mechanics: fast forward-noising and on-policy trajectory mix across timesteps t in [0, 1].
   - Rationale and mathematical impact of 20% empty-string ("") caption dropout: avoiding text-echo latents, capturing unconditional visual priors, calibrating decoder bias b_dec for unconditional steering (s04_prior) and unconditional DeepDream optimization (s05_deep_dream).
3. NVIDIA Brev Infrastructure Design:
   - Hydra configuration design for conf/infrastructure/brev.yaml matching submitit/Slurm ergonomics.
   - Recommended GPU instance profiles (e.g., A100/H100 80GB, L40S, disk allocation, ephemeral storage).
   - Idle-GPU shutdown watchdog design (script, systemd service, heartbeat detection, cost runaway prevention).
4. Whole-Pipeline Evolutionary Tuning Architecture:
   - Contrast whole-pipeline evolutionary optimization with the stage-by-stage parameter sweeps from arXiv:2605.08218.
   - Joint optimization space across s04_prior (regularisation weights, step counts, learning rates, steering multipliers) and s05_deep_dream (objective scaling, TV/jitter parameters, noise schedules).
   - Algorithm formulation (e.g. CMA-ES, genetic algorithms, or population-based bandit algorithms).
   - Design of placeholder interface for agentic interpretability metric: mapping an image list -> scalar score (e.g. VLM cleanliness, semantic alignment, perceptual quality, contrast).

OUTPUT:
Write your full detailed report and handoff to:
/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md
Send a completion message back to the orchestrator with a summary of findings and the path to handoff.md.
