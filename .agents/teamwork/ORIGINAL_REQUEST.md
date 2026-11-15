# Original User Request

## Initial Request — 2026-11-11T18:44:43Z

Conduct deep architectural research, comprehensive codebase exploration, and phased implementation planning for extending the diffusion visualization pipeline to FLUX.2-klein-base-4B with SAE training, Brev infrastructure, and whole-pipeline evolutionary parameter tuning. Strictly do not edit or delete any existing tracked codebase files and do not run any remote compute or mutating operations.

Integrity mode: demo

Reference material:
- SAE Training Reference: arXiv:2501.18052 (SAeUron, submodules/SAeUron)
- Author's Base Paper: arXiv:2605.08218 (Feature visualization and stage-by-stage parameter tuning in this codebase)
- Target Model: black-forest-labs/FLUX.2-klein-base-4B

## Requirements

### R1. Non-Mutating Exploration and Operational Integrity
Perform thorough architectural and code exploration of the origin/main codebase (commit b199b5a) without modifying or deleting any existing tracked codebase files, and without running any remote compute or mutating operations. Record all findings, analysis, traces, and proposals as new files in research/, AGENTS.md files across directories, and workspace skills under .agent/skills/.

### R2. Repository Documentation and Agent Skill Specifications
Author AGENTS.md operational guides across all non-hidden repository directories (./, conf/ and subdirectories, diffusion_deep_dream_research/ and subpackages config/, core/, core/data/, core/hooks/, core/model/, core/regularisation/, stages/, utils/, exploration/, notebooks/, scripts/, tests/, and research/, skipping pure image-result folders such as local-results/) detailing directory purpose, key components, dependencies, interfaces, and operational instructions. Author reusable workspace skills formatted as .agent/skills/<skill-name>/SKILL.md (with YAML frontmatter name and description) providing clear workflows for future agents to operate and extend the codebase.

### R3. Target Model Analysis and Layer Discovery Research
Conduct deep architectural analysis strictly targeting black-forest-labs/FLUX.2-klein-base-4B (4B base Rectified Flow DiT, 25 transformer blocks [5 double-stream + 20 single-stream] at d_model = 3072, AutoencoderKLFlux2 with vae.bn and 2x2 patch packing, Qwen3-4B text encoder, and FlowMatchEulerDiscreteScheduler). Analyze why this un-distilled base model is preferred over step-distilled and larger FLUX variants, check and document whether open-weights SAEs exist for it, formulate a concrete layer discovery protocol across all 25 blocks, evaluate why base FLUX.2 should not be full-fine-tuned first, and assess an optional Style50 LoRA control track for closed-set parity with the author's paper.

### R4. SAE Training Design and Caption Dropout Specification
Design an isolated SAE training stage steered via Hydra based on arXiv:2501.18052 and established libraries (inspecting Sae call sites across diffusion_deep_dream_research/, tests/mocks/mock_sae.py, and submodules/SAeUron). Specify training on a stratified multi-domain dataset (~70k prompts/images combining MS-COCO with dense captions, WikiArt/UnlearnCanvas/Style50, PartiPrompts, and DTD using fast forward-noising and on-policy trajectory mix) with 20% empty-string ("") caption dropout to avoid text-echo latents, capture unconditional visual priors, and calibrate SAE bias b_dec for unconditional steering (s04_prior) and unconditional DeepDream optimization (s05_deep_dream).

### R5. Brev Infrastructure and Whole-Pipeline Evolutionary Tuning Architecture
Design execution scripting and Hydra configuration (conf/infrastructure/brev.yaml) for NVIDIA Brev to provide seamless dispatch matching submitit/Slurm ergonomics, including idle-GPU shutdown watchdog protection. Design a placeholder interface for an agentic interpretability metric (mapping an image list to a scalar score) and an evolutionary optimization pipeline to tune visualization parameters end-to-end across the whole pipeline (jointly tuning s04_prior and s05_deep_dream), contrasting with the paper's stage-by-stage sweeps while maintaining isolated SAE stage training.

### R6. Phased Rollout Roadmap and Implementation Plan
Synthesize all research and architectural designs into a comprehensive, ready-for-review implementation plan (research/IMPLEMENTATION_PLAN.md) structuring execution into a 5-stage gradual minimal-diff rollout:
1. Run the unmodified original SD 1.4 / style50 + SAeUron method on NVIDIA Brev.
2. Add standalone and full-pipeline Hydra execution, the agentic interpretability metric placeholder, and whole-pipeline evolutionary parameter tuning on the original SD model.
3. Add isolated SAeUron SAE training on the original SD model and verify it.
4. Introduce FLUX.2-klein-base-4B compatibility, layer discovery, and the SAE dataset with 20% "" dropout with minimal changes to original code.
5. Execute the full end-to-end FLUX.2-klein-base-4B campaign (evaluating with vs without SAE and evolutionary vs stage-by-stage tuning), accompanied by realistic engineering effort, GPU-hour, and Brev USD cost estimates.

## Acceptance Criteria

### Codebase Guidance and Operational Integrity
- [ ] AGENTS.md operational guides authored in all non-hidden repository directories (root ./, conf/ and subdirectories, diffusion_deep_dream_research/ and all subpackages, exploration/, notebooks/, scripts/, tests/, and research/).
- [ ] Reusable workspace skills authored in .agent/skills/<skill-name>/SKILL.md with valid YAML frontmatter (name, description) defining actionable operational workflows.
- [ ] Zero existing tracked files in the repository are modified or deleted (git status --porcelain shows no modified tracked files).
- [ ] Zero remote compute jobs, external training runs, or state-mutating operations are executed.

### Research and Analysis Deliverables
- [ ] Markdown documents in research/ detailing:
  - FLUX.2-klein-base-4B architectural specifications, distillation trade-offs, and open-weights SAE status.
  - 25-block layer discovery protocol and fine-tuning analysis (including Style50 LoRA evaluation).
  - SAE dataset curation, trajectory sampling mechanics, and rationale for 20% empty-string ("") caption dropout.
  - NVIDIA Brev infrastructure configuration design and idle-GPU watchdog specifications.
  - Whole-pipeline evolutionary parameter tuning architecture and agentic interpretability metric placeholder design.
- [ ] research/IMPLEMENTATION_PLAN.md authored detailing the 5-stage gradual rollout roadmap, task breakdown, verification criteria, and engineering effort, GPU-hour, and Brev USD cost estimates.
