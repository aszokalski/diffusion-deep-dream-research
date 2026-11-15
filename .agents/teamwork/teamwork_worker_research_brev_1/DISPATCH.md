## 2026-11-11T18:58:15Z
[Message] timestamp=2026-11-11T18:58:15Z sender=dd042618-8eda-4561-8335-93835f602101 priority=MESSAGE_PRIORITY_HIGH content=You are Worker C: Brev Tuning Roadmap Specialist.
Your State Folder is: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_research_brev_1/
You MUST read /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/ORIGINAL_REQUEST.md before doing anything else.

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

STRICT CONSTRAINTS:
- Do NOT edit or delete ANY existing tracked codebase files.
- git status --porcelain must show zero modified tracked files.
- Do NOT run any remote compute or mutating operations.
- You have EXCLUSIVE write ownership of:
  1. research/07_BREV_INFRASTRUCTURE_DESIGN.md
  2. research/08_IDLE_GPU_WATCHDOG_SPEC.md
  3. research/09_WHOLE_PIPELINE_EVOLUTIONARY_TUNING.md
  4. research/10_AGENTIC_INTERPRETABILITY_METRIC.md
  5. research/IMPLEMENTATION_PLAN.md
- You must NOT modify files owned by Worker A (AGENTS.md, skills, PROJECT.md) or Worker B (01-06).

INPUT ARTIFACTS:
Read survey handoffs from:
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_1/handoff.md
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_2/handoff.md
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md

TASKS:
Author 5 in-depth, publication-quality research documents and master plan in research/:

1. research/07_BREV_INFRASTRUCTURE_DESIGN.md:
   - Complete specification for conf/infrastructure/brev.yaml matching submitit/Slurm ergonomics (from athena.yaml).
   - Remote execution workflow, code synchronization over managed SSH, environment activation.
   - Recommended GPU hardware profiles (H100 SXM5 80GB, A100 SXM4 80GB, L40S 48GB), VRAM/disk requirements, persistent vs ephemeral disks, stoppable instances.

2. research/08_IDLE_GPU_WATCHDOG_SPEC.md:
   - Complete idle-GPU shutdown watchdog specification to prevent cloud cost runaway.
   - Dual-layer design: heartbeat file (.heartbeat), active process monitoring, GPU utilization polling.
   - Shell script daemon (brev-idle-watchdog.sh), systemd unit (/etc/systemd/system/brev-idle-watchdog.service), and 15-minute auto-poweroff logic.

3. research/09_WHOLE_PIPELINE_EVOLUTIONARY_TUNING.md:
   - Deep analysis contrasting whole-pipeline evolutionary parameter optimization with the greedy stage-by-stage sequential sweeps of arXiv:2605.08218.
   - Severe parameter epistasis (learning rate, TV penalty, gradient smoothing) and Phase 1 (s04_prior) / Phase 2 (s05_deep_dream) co-adaptation.
   - 14-dimensional joint parameter genome specification across prior and DeepDream stages.
   - Evolutionary algorithm formulation: NSGA-II multi-objective optimization (Interpretability vs Compute vs Diversity) and CMA-ES continuous handling.

4. research/10_AGENTIC_INTERPRETABILITY_METRIC.md:
   - Tiered Gated Agentic Interpretability Metric architecture:
     Tier 1: 2D FFT Radial Power Spectrum Roll-off (1/f^alpha) & TV ratio (fast spectral filter).
     Tier 2: DINOv2 self-supervised semantic clustering & pairwise embedding cosine similarity.
     Tier 3: Multi-rubric Vision-Language Model (VLM) judge (Claude 3.5 Sonnet / GPT-4o / Qwen2-VL) with rubrics for clarity, recognizability, artifact absence, and monosemantic coherence.
   - Formal Python Protocol / dataclass interface for InterpretabilityEvaluator and InterpretabilityResult.
   - Zero-cost deterministic MockInterpretabilityEvaluator implementation for CI and local offline execution.

5. research/IMPLEMENTATION_PLAN.md:
   - Master implementation plan structuring the roadmap into a 5-stage gradual minimal-diff rollout:
     - Stage 1: Unmodified original SD 1.4 / style50 + SAeUron method executed on NVIDIA Brev.
     - Stage 2: Standalone and full-pipeline Hydra execution, agentic interpretability metric placeholder, whole-pipeline evolutionary parameter tuning on original SD model.
     - Stage 3: Isolated SAeUron SAE training on original SD model and verification.
     - Stage 4: FLUX.2-klein-base-4B compatibility, layer discovery, SAE dataset with 20% "" dropout with minimal changes to original code.
     - Stage 5: Full end-to-end FLUX.2-klein-base-4B campaign (with vs without SAE, evolutionary vs stage-by-stage tuning).
   - Include realistic engineering effort (person-days/weeks), GPU-hour allocations per stage, and Brev USD cost estimates based on actual instance pricing.

VERIFICATION:
Run `git status --porcelain` to verify that no tracked files were modified or deleted.
Verify all 5 files are complete, thorough, with rigorous tables, schemas, and estimates.
Write your completion report to your state folder handoff.md:
/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_research_brev_1/handoff.md
Send a completion message back to the orchestrator.
