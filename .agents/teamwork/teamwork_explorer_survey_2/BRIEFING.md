# BRIEFING — 2026-11-11T19:55:00Z

## Mission
Conduct deep architectural analysis strictly targeting black-forest-labs/FLUX.2-klein-base-4B for diffusion feature visualization, SAE training, hook attachment, and layer discovery.

## 🔒 My Identity
- Archetype: explorer
- Roles: Architectural Analyst, Interpretability Researcher
- Working directory: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning
- State folder: /Users/aszokalski/.gemini/antigravity/worktrees/diffusion-deep-dream-research/modern_dit_sae_pipeline_tuning/.agents/teamwork/teamwork_explorer_survey_2/
- Original parent: dd042618-8eda-4561-8335-93835f602101
- Milestone: FLUX2 Architectural Exploration & Layer Discovery Protocol

## 🔒 Key Constraints
- Read-only investigation — do NOT implement
- Strictly do NOT edit, create, or delete any tracked codebase files
- Strictly do NOT run any remote compute or mutating operations
- Write only to state folder: .agents/teamwork/teamwork_explorer_survey_2/

## Current Parent
- Conversation ID: dd042618-8eda-4561-8335-93835f602101
- Updated: 2026-11-11T19:55:00Z

## Investigation State
- **Explored paths**:
  - `diffusion_deep_dream_research/core/model/hooked_model_wrapper.py`, `modified_diffusion_pipeline_adapter.py`
  - `diffusion_deep_dream_research/core/hooks/capture_hook.py`, `steering_hook.py`, `base_hook.py`
  - `diffusion_deep_dream_research/utils/torch_utils.py`
  - `diffusion_deep_dream_research/stages/s04_prior.py`, `s05_deep_dream.py`
  - `exploration/07-sae-deep-dream/sae_deep_dream.py`
  - `conf/` hierarchy (`config.yaml`, `models/`, `stages/`)
  - Diffusers and Hugging Face specifications for `black-forest-labs/FLUX.2-klein-base-4B`
- **Key findings**:
  - FLUX.2-klein-base-4B has 25 transformer blocks (5 double-stream + 20 single-stream), $d_{\text{model}} = 3072$, VAE with $2 \times 2$ patch packing to 128 channels, Qwen3-4B text encoder ($d=7680$), and FlowMatchEulerDiscreteScheduler.
  - Undistilled base model is strictly required over distilled (Schnell) for CFG flexibility ($w \in [1.0, 7.5]$), smooth ODE vector fields, and stable gradient ascent (DeepDream).
  - ZERO open-weights SAEs exist for FLUX.2 Klein 4B; isolated SAE training stage using SAeUron TopK is mandatory.
  - Token slicing ($z[:, S_{\text{txt}}:, :]$) is required when attaching hooks to single-stream blocks.
  - Base FLUX.2 must not be full-fine-tuned (prevents manifold collapse and catastrophic forgetting); Style50 LoRA ($r=16$) provides exact closed-set parity with arXiv:2605.08218 without mutating base weights.
- **Unexplored areas**: None within the architectural scope.

## Key Decisions Made
- Confirmed target hook points: `transformer_blocks.4` (cross-modal), `single_transformer_blocks.7` (SAE candidate), `single_transformer_blocks.11` (DeepDream candidate).
- Confirmed 4-probe layer discovery battery (Linear separability, CKA, Intrinsic dimensionality / Kurtosis, Causal steering / Gradient condition).
- Established dual-track experimental matrix (Track A: Frozen Base + SAE; Track B: Frozen Base + Style50 LoRA + SAE).

## Artifact Index
- DISPATCH.md — Initial dispatch instructions and constraints
- BRIEFING.md — Working memory and status
- progress.md — Task checklist and timestamp heartbeat
- handoff.md — 5-component comprehensive architectural report
