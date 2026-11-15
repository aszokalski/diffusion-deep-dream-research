## 2026-11-11T13:09:44Z
Mission: Author deep research and architectural specifications for Nvidia Brev Experimentation Scripting and the Agentic Interpretability Metric Design in research/.

Inputs:
- Working directory: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning
- ORIGINAL_REQUEST.md: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/ORIGINAL_REQUEST.md
- Survey 3 handoff report: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md
- Survey 1 handoff report: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_1/handoff.md
- State folder: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_m3

File write ownership:
You exclusively own and will create:
1. research/nvidia_brev_scripting.md
2. research/agentic_interpretability_metric.md

Detailed Requirements:
1. research/nvidia_brev_scripting.md:
   - Architectural specification and concrete script templates for running experiments on Nvidia Brev matching submitit/Slurm ergonomics.
   - BrevExecutor architecture: remote workspace synchronization via rsync over managed SSH (~/.ssh/config), automated instance provisioning and lifecycle (brev create --stoppable, brev start, brev stop), closure serialization, remote execution launcher, log streaming, and idle watchdog cost-protection script.
   - Ergonomic comparison matrix: submitit vs BrevExecutor (CLI flags, Hydra multirun sweeps, asynchronous job status, artifact retrieval).
   - Hydra launcher plugin design (hydra-brev-launcher) integrating seamlessly alongside hydra-submitit-launcher.

2. research/agentic_interpretability_metric.md:
   - Comprehensive architectural specification and code design for the agentic interpretability metric placeholder.
   - Minimal python function signature: def evaluate_interpretability(images: list[Any], feature_metadata: dict[str, Any] | None = None) -> float: returning scalar score in [0.0, 1.0].
   - Tiered Gated Evaluator architecture:
     * Tier 1: 2D FFT spectral roll-off analysis (1/f^alpha power law) and Total Variation ratio to immediately weed out high-frequency noise and solid blank images (<1ms per image).
     * Tier 2: DINOv2 self-similarity and cross-seed feature cosine consistency (checks if multiple random seed visualizations converge to the same semantic concept).
     * Tier 3: Multimodal Vision-Language Model (VLM) rubric scoring (prompt rubrics, rubric dimensions: semantic recognizability, feature sharpness, monosemanticity vs polysemantic clutter, absence of artifacting).
   - Cost, latency, and gating optimization (Tier 1 & Tier 2 filter out bad visualizations before calling VLM, cutting evaluation costs by >90%).
   - Pluggable evaluator backend protocol and mock implementation for zero-dependency testing.

MANDATORY INTEGRITY WARNING:
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

Strict constraint: DO NOT modify or delete any existing codebase files. Only write to research/.
