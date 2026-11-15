## 2026-11-11T19:00:06Z
You are Worker A (Replacement): Docs and Skills Specialist.
Your State Folder is: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_docs_2/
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
  1. PROJECT.md at the workspace root.
  2. All AGENTS.md operational guides across all non-hidden directories.
  3. Reusable workspace skills under .agent/skills/<skill-name>/SKILL.md.
- You must NOT modify any files in research/ (owned by other workers).

INPUT ARTIFACTS:
Read the survey handoffs from:
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_1/handoff.md
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_2/handoff.md
- /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_3/handoff.md

TASK 1: Author PROJECT.md at workspace root.
Follow the Project pattern decomposition format:
- Architecture: module boundaries, data flow, shared interfaces
- Feature Inventory: table mapping every requirement to milestones
- Milestones: M1 to M6 with dependencies and status
- Interface Contracts: FLUX2 transformer adapter, SAE interface, Brev infra, Evaluator protocol
- Code Layout: directory layout and ownership rules

TASK 2: Author AGENTS.md operational guides across ALL non-hidden repository directories:
1. ./AGENTS.md
2. conf/AGENTS.md
3. conf/datasets/AGENTS.md
4. conf/infrastructure/AGENTS.md
5. conf/models/AGENTS.md
6. conf/stages/AGENTS.md
7. conf/transformation_robustness/AGENTS.md
8. diffusion_deep_dream_research/AGENTS.md
9. diffusion_deep_dream_research/config/AGENTS.md
10. diffusion_deep_dream_research/core/AGENTS.md
11. diffusion_deep_dream_research/core/data/AGENTS.md
12. diffusion_deep_dream_research/core/hooks/AGENTS.md
13. diffusion_deep_dream_research/core/model/AGENTS.md
14. diffusion_deep_dream_research/core/regularisation/AGENTS.md
15. diffusion_deep_dream_research/core/regularisation/gradient_transforms/AGENTS.md
16. diffusion_deep_dream_research/core/regularisation/penalties/AGENTS.md
17. diffusion_deep_dream_research/stages/AGENTS.md
18. diffusion_deep_dream_research/utils/AGENTS.md
19. exploration/AGENTS.md
20. notebooks/AGENTS.md
21. scripts/AGENTS.md
22. tests/AGENTS.md
23. research/AGENTS.md
Each AGENTS.md must detail:
- Directory purpose
- Key components and files
- Dependencies and relationships
- Interfaces and contracts
- Operational instructions for AI agents working in this directory

TASK 3: Author reusable workspace skills under .agent/skills/<skill-name>/SKILL.md:
Each skill MUST have valid YAML frontmatter with `name` and `description`, followed by clear, actionable workflows:
1. .agent/skills/diffusion-codebase-navigation/SKILL.md
2. .agent/skills/flux2-layer-discovery/SKILL.md
3. .agent/skills/sae-training-pipeline/SKILL.md
4. .agent/skills/brev-infrastructure-dispatch/SKILL.md
5. .agent/skills/evolutionary-pipeline-tuning/SKILL.md
6. .agent/skills/diffusion-deep-dream-audit/SKILL.md

VERIFICATION:
Run `git status --porcelain` (with standard sandboxed run_command) to verify that no tracked files were modified or deleted.
Verify all AGENTS.md and SKILL.md files are created and valid.
Write your completion report to your state folder handoff.md:
/Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_worker_docs_2/handoff.md
Send a completion message back to the orchestrator.
