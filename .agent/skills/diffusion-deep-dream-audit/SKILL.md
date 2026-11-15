---
name: diffusion-deep-dream-audit
description: Auditing codebase integrity, model compatibility, SAE dimensionality, gradient health, and non-mutating operational compliance across the diffusion visualization framework.
---

# Diffusion DeepDream & SAE Experimental Audit Skill

## 1. Overview
This skill provides forensic verification and auditing procedures to validate that implementations, experiments, and visualizations within the `diffusion-deep-dream-research` framework are genuine, non-trivial, statistically grounded, and strictly non-mutating with respect to tracked repository files.

---

## 2. Integrity Mandate & Red Lines

All audits must enforce the following zero-tolerance integrity rules:
1. **No Facade or Dummy Implementations**: Output images and latent vectors must result from genuine backpropagation and optimizer steps, never static caches, pre-baked assets, or mocked forward passes in production stages.
2. **Zero Modification to Tracked Files**: Survey and planning agents must not alter, stage, or delete existing tracked files. `git status --porcelain` must show zero modified tracked files.
3. **No Uncalibrated Mock SAEs in Production**: `MockSae` is permitted strictly within `tests/mocks/` for offline unit testing. Production stages (`s01`, `s04`, `s05`) must raise an error if an uncalibrated identity SAE is supplied.
4. **No Step-Distilled Models in Mechanistic Analysis**: Audits must verify that `black-forest-labs/FLUX.2-klein-base-4B` base model is used rather than step-distilled variants (`FLUX.1-schnell` or distilled Klein), ensuring smooth Rectified Flow vector fields for gradient ascent.

---

## 3. Four-Tier Audit Procedure

### Tier 1: Repository & Worktree Integrity Audit
Run from workspace root:
```bash
# 1. Confirm zero modified or deleted tracked files
git status --porcelain | grep -v "^??" || true
# Expected: Empty output (no 'M', 'D', 'R' flags)

# 2. Check for unauthorized changes in research/
git diff --name-only origin/main -- research/ || true

# 3. Check for unauthorized edits to root configs
git diff --name-only origin/main -- conf/ pyproject.toml Makefile main.py || true
```

### Tier 2: Model & Architectural Compliance Audit
Verify that model wrappers handle DiT specifics:
```python
# scripts/audit_flux2_architecture.py
import torch

def audit_flux2_compatibility(wrapper):
    # 1. Verify backbone is Flux2Transformer2DModel, NOT UNet
    assert hasattr(wrapper.pipe_adapter.pipe, "transformer"), "Missing .transformer backbone!"
    
    # 2. Verify model dimension is 3072
    d_model = wrapper.pipe_adapter.pipe.transformer.config.joint_attention_dim
    # For FLUX.2 Klein 4B, joint_attention_dim is 7680 (3 Qwen layers x 2560), model d_model is 3072
    inner_dim = wrapper.pipe_adapter.pipe.transformer.config.num_attention_heads * wrapper.pipe_adapter.pipe.transformer.config.attention_head_dim
    assert inner_dim == 3072, f"Expected d_model=3072, found {inner_dim}"
    
    # 3. Verify total block count is 25 (5 double + 20 single)
    num_double = wrapper.pipe_adapter.pipe.transformer.config.num_layers
    num_single = wrapper.pipe_adapter.pipe.transformer.config.num_single_layers
    assert num_double == 5, f"Expected 5 double blocks, got {num_double}"
    assert num_single == 20, f"Expected 20 single blocks, got {num_single}"
    print("Architectural audit passed: FLUX.2 Klein 4B confirmed.")

audit_flux2_compatibility(wrapper)
```

### Tier 3: SAE Dimensionality & Token Slicing Audit
Verify that SAE dictionaries match target layer dimensions and that token slicing is active:
```python
def audit_sae_dimensions(sae, target_layer_name):
    # 1. Check weight shape
    assert sae.W_dec.shape[1] == 3072, f"SAE input dimension mismatch: {sae.W_dec.shape[1]} != 3072"
    assert sae.W_dec.shape[0] == 98304, f"SAE expansion mismatch: {sae.W_dec.shape[0]} != 98304"
    
    # 2. Check decoder norm normalization
    norms = torch.norm(sae.W_dec, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3), "W_dec columns are not unit-normalized!"
    
    # 3. Check decoder bias
    assert sae.b_dec.shape[0] == 3072, "b_dec dimension mismatch!"
    print("SAE dimensionality audit passed.")

audit_sae_dimensions(sae, "single_transformer_blocks.7")
```

### Tier 4: Gradient Ascent & Optimization Health Audit
Verify that DeepDream optimization in `s05_deep_dream.py` is actively optimizing without pathological vanishing or exploding gradients:
```python
def audit_deep_dream_gradients(grad_history, loss_history):
    # 1. Non-zero gradients
    for step, grad in enumerate(grad_history):
        grad_norm = torch.norm(grad).item()
        assert not torch.isnan(grad).any(), f"NaN detected at step {step}"
        assert grad_norm > 1e-6, f"Vanishing gradient at step {step}: norm={grad_norm}"
        assert grad_norm < 1e3, f"Exploding gradient at step {step}: norm={grad_norm}"
        
    # 2. Monotonic activation trend
    assert loss_history[-1] < loss_history[0], "Optimization failed to reduce composite loss!"
    print("Gradient ascent health audit passed.")
```

---

## 5. Automated Audit Checklist

| Item | Requirement | Verification Method | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **A1** | Working Tree Purity | `git status --porcelain` | Zero modified tracked files |
| **A2** | Undistilled Foundation Model | Model config inspection | `black-forest-labs/FLUX.2-klein-base-4B` |
| **A3** | SAE Parameter Sizing | `sae.W_dec.shape` | `(98304, 3072)` |
| **A4** | Caption Dropout | Dataset loader configuration | `caption_dropout == 0.20` |
| **A5** | Token Slicing | Hook forward inspection | Visual tokens sliced `z[:, 512:, :]` |
| **A6** | Unconditional DeepDream | Wrapper forward inspection | Empty embeddings `prompt=""` |
| **A7** | Idle Watchdog | Service status on Brev | `brev-idle-watchdog.service` active |
| **A8** | Evaluator Protocol | Class inheritance | Conforms to `InterpretabilityEvaluator` |
