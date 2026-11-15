## 2026-11-11T13:34:09Z
[Message] timestamp=2026-11-11T13:34:09Z sender=3e19049e-9e1a-4a50-bf9f-160565c9d29b priority=MESSAGE_PRIORITY_HIGH content=You are assigned to Milestone 4 (M4) of the Modern DiT SAE Pipeline Tuning & Visual Interpretability project.

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Context & Inputs
- Read the original request: `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/ORIGINAL_REQUEST.md`
- Read the global project scope: `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/orchestrator_gen2/PROJECT.md`
- Read predecessor survey and research deliverables:
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/dit_selection.md`
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/sae_architecture.md`
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/hydra_configuration_schema.md`
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/nvidia_brev_scripting.md`
  - `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/agentic_interpretability_metric.md`

## Your Task (Exclusive File Ownership)
You exclusively own and must author the following markdown deliverables:
1. `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/evolutionary_pipeline_tuning.md`
2. `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/research/IMPLEMENTATION_PLAN.md`
3. Also create a symbolic link or copy at `/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/plan` pointing to or mirroring `research/IMPLEMENTATION_PLAN.md` (and `research/plan.md`) to satisfy the acceptance criterion "Comprehensive implementation plan (/plan) consolidating all research and design proposals ready for review".

## Detailed Technical Requirements

### 1. `research/evolutionary_pipeline_tuning.md`:
- Deep contrast between Szokalski & Modrzejewski (arXiv:2605.08218) stage-by-stage heuristic approach vs whole-pipeline evolutionary tuning. Show why greedy stage-by-stage tuning fails to discover parameter epistasis and co-adaptation across jitter, learning rate, regularizers, and diffusion timesteps.
- Strict isolation architecture: SAE training optimization isolated to its own stage and metrics (FVU, dead latents, L0, AuxK loss), while visualization parameters across the rest of the pipeline are tuned end-to-end against the agentic interpretability metric.
- Formal genome representation across 5 functional sub-genomes:
  1. Optimization sub-genome (learning rate, optimizer, Adam betas, weight decay, steps)
  2. Transformation & jitter sub-genome (jitter bounds, rotation, scale, Gaussian blur sigma, step intervals)
  3. Regularization sub-genome (TV weight, latent L2 norm, high-frequency penalty, decay rate)
  4. Diffusion dynamics & conditioning sub-genome (timestep window [t_start, t_end], noise injection scale, noise schedule, CFG scale, prior steering weight, prompt mode)
  5. SAE target & steering sub-genome (feature activation multiplier, collateral feature suppression weight)
- Population mechanics & algorithms:
  - Multi-objective NSGA-II (Pareto frontier of interpretability vs compute speed vs diversity)
  - MAP-Elites (illumination of behavior space: DiT layer depth vs spatial frequency bias)
  - CMA-ES / DE adaptations
- Genetic operators (Simulated Binary Crossover SBX, Polynomial Mutation, categorical uniform mutation, boundary clamping)
- Multi-seed fitness evaluation mechanics integrating the Tiered Gated Evaluator from `research/agentic_interpretability_metric.md`
- Complete production-grade Python code blueprint for the evolutionary engine, genome schemas, fitness evaluator, and Hydra integration
- Logging, checkpointing, and Pareto archive tracking in `reports/logs/`.

### 2. `research/IMPLEMENTATION_PLAN.md` (and `/plan`):
- Consolidate all research, architectural decisions, and design proposals from M1, M2, M3, M4 ready for human review
- Executive summary and research context (extending LVO from SD 1.5 to Modern DiTs with SAEs, Brev execution, whole-pipeline evolutionary tuning)
- Architecture & System Topology (DiT backbone PixArt-Sigma + DiT-XL/2, BatchTopK + AuxK SAE, BrevExecutor, 3-Tier Gated Evaluator, NSGA-II Evolutionary Tuning)
- Detailed Phase-by-Phase Roadmap:
  - Phase 1: Environment, Dependencies & Tooling (`pyproject.toml`, `uv`, Hydra setup)
  - Phase 2: Modern DiT Integration & Activation Hooking (PixArt-Sigma, DiT-XL/2, residual stream hooks)
  - Phase 3: SAE Training Pipeline (Activation caching, BatchTopK + AuxK loss, training CLI)
  - Phase 4: Nvidia Brev & Slurm Infrastructure (`BrevExecutor`, `hydra-brev-launcher`, watchdog)
  - Phase 5: Agentic Interpretability Metric (Tier 1 FFT spectral, Tier 2 DINOv2, Tier 3 VLM rubric, Mock fallback)
  - Phase 6: Whole-Pipeline Evolutionary Tuning Engine (Genome, NSGA-II, MAP-Elites, CLI)
  - Phase 7: Verification, Benchmarks & Forensic Auditing (E2E test suite, zero-edit audit, regression guards)
- File additions, dependencies to be added to `pyproject.toml`, exact CLI commands, risk management, test strategy, and timeline/milestones.

## Constraints
- ZERO modifications to any existing repository files (LICENSE, Makefile, README.md, pyproject.toml, diffusion_deep_dream_research/*.py, tests/*.py, docs/*).
- All research notes and design proposals must be saved in `research/`.
- No remote compute jobs or external mutating operations.
- Save your state and handoff report in `.agents/teamwork/teamwork_worker_m4/handoff.md`. Include Observation, Logic Chain, Caveats, Conclusion, and Verification Method.
- Notify me via send_message when complete.
