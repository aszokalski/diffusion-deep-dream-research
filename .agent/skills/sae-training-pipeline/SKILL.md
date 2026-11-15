---
name: sae-training-pipeline
description: Designing, configuring, and training a Sparse Autoencoder (SAE) on diffusion transformer activations using TopK/JumpReLU architectures, fast forward-noising streaming cache, and 20% empty-string caption dropout.
---

# SAE Training Pipeline & Methodology for Modern DiTs

## 1. Overview
This skill provides an end-to-end operational guide for training Sparse Autoencoders (SAEs) on diffusion model representations, specifically targeting `FLUX.2-klein-base-4B` ($d_{\text{in}} = 3072$). The pipeline follows the SAeUron methodology (arXiv:2501.18052), incorporating fast closed-form forward-noising, dead-neuron auxiliary loss, and **20% empty-string (`""`) caption dropout**.

---

## 2. Core Mathematical Architecture

### 2.1 TopK Sparse Autoencoder Formulation
For an activation vector $x \in \mathbb{R}^d$:
1. **Centering by Decoder Bias**:
   $$x_{\text{centered}} = x - b_{\text{dec}}$$
2. **Encoder Projection & TopK Selection**:
   $$z_{\text{pre}} = \text{ReLU}(W_{\text{enc}} x_{\text{centered}} + b_{\text{enc}})$$
   $$f(x) = \text{TopK}(z_{\text{pre}}, k)$$
3. **Reconstruction**:
   $$\hat{x} = W_{\text{dec}} f(x) + b_{\text{dec}}$$
4. **Decoder Unit-Norm Constraint**:
   After each optimizer step, columns of $W_{\text{dec}}$ are projected to unit norm:
   $$\|W_{\text{dec}, i}\|_2 = 1.0$$

### 2.2 Hyperparameter Standards for FLUX.2 Klein 4B
- Input dimension: $d_{\text{in}} = 3072$
- Expansion factor: $32\times \implies N = 98,304$ latents
- Target sparsity: $k = 32$ (deterministic $L_0 = 32$)
- Learning rate: $3 \times 10^{-4}$ with cosine decay
- Target Explained Variance: $\ge 85\%$

---

## 3. Fast Forward-Noising vs Offline Storage

| Strategy | Storage Footprint | I/O Bottlenecks | Flexibility |
| :--- | :--- | :--- | :--- |
| **Offline Activation Caching** | $> 27.5\text{ TB}$ (10 timesteps $\times$ 5 layers) | Severe NVMe disk saturation | Locked to fixed timesteps |
| **Compact Forward-Noising Cache** | **$< 21\text{ GB}$** (Clean VAE latents + text embeddings) | Zero disk bottleneck (fits in RAM) | Continuous $t \sim \mathcal{U}(0, 1)$ sampling |

### Compact Forward-Noising Implementation
In Rectified Flow ODEs, intermediate noisy states are computed in closed form:
$$z_t = (1 - t) z_0 + t \epsilon, \quad \epsilon \sim \mathcal{N}(0, I), \quad t \in [0, 1]$$

```python
def stream_rectified_flow_batch(z0_batch, text_embeds_batch, transformer_model, hook_layer):
    # Sample random continuous timesteps
    t = torch.rand(z0_batch.shape[0], device=z0_batch.device)
    noise = torch.randn_like(z0_batch)
    
    # Fast closed-form noising
    t_expanded = t.view(-1, 1, 1, 1)
    zt = (1.0 - t_expanded) * z0_batch + t_expanded * noise
    
    # Forward pass up to hook layer with torch.no_grad()
    with torch.no_grad():
        activations = forward_up_to_layer(transformer_model, zt, text_embeds_batch, t, hook_layer)
    return activations
```

---

## 4. Stratified Dataset Design & 20% Caption Dropout

### 4.1 Multi-Domain Composition (~70k Samples)
1. **MS-COCO 2017 (25k)**: Real-world complex multi-object composition.
2. **WikiArt / UnlearnCanvas / Style50 (20k)**: Artistic styles and textures for closed-set parity.
3. **PartiPrompts (5k)**: Linguistic challenge prompts (negation, counting, spatial relations).
4. **Describable Textures Dataset (10k)**: Low-level spatial and textural primitives.
5. **Null-Prompt Stratum (10k, ~20%)**: Empty captions across all domains.

### 4.2 Why 20% Empty Caption (`""`) Dropout is Mandatory
1. **Avoids Text-Echo Latents**: In DiTs with cross-attention or unified sequence streams, text tokens project into visual tokens. Without caption dropout, SAE features merely duplicate word embeddings rather than discovering visual primitives.
2. **Calibrates Decoder Bias $b_{\text{dec}}$ for DeepDream**:
   - DeepDream optimization (`s05_deep_dream.py`) runs **exclusively in unconditional mode** (`_empty_embeddings(batch_size)`).
   - If trained with 0% dropout, $b_{\text{dec}} \approx \mathbb{E}[x | c \ne \emptyset]$.
   - In unconditional mode, $x \approx \mathbb{E}[x | c = \emptyset]$. The systemic offset $\mathbf{\Delta} = \mathbb{E}[x | c = \emptyset] - \mathbb{E}[x | c \ne \emptyset]$ produces phantom feature activations that poison gradient ascent.
   - 20% caption dropout ensures $b_{\text{dec}}$ centers the exact mixture distribution encountered during test-time steering and DeepDream.

```python
def apply_caption_dropout(prompts: list[str], dropout_prob: float = 0.2) -> list[str]:
    """Replaces prompts with empty string at specified rate."""
    return ["" if random.random() < dropout_prob else p for p in prompts]
```

---

## 5. Step-by-Step SAE Training Execution

### Step 1: Pre-compute Compact Latent Cache
```bash
python scripts/cache_vae_and_text_embeddings.py \
  --dataset conf/datasets/sae_multidomain.yaml \
  --output_dir data/compact_cache \
  --batch_size 16
```

### Step 2: Launch SAE Training Stage
```bash
python main.py stage=train_sae infrastructure=brev \
  stages.train_sae.target_layer="single_transformer_blocks.7" \
  stages.train_sae.expansion_factor=32 \
  stages.train_sae.k=32 \
  stages.train_sae.caption_dropout=0.20 \
  stages.train_sae.epochs=5
```

### Step 3: Verify SAE Quality Metrics
Run verification on the saved checkpoint:
```python
def evaluate_sae_checkpoint(sae, val_activations):
    sae_in = val_activations - sae.b_dec
    acts = sae.pre_acts(val_activations)
    reconstruction = acts @ sae.W_dec + sae.b_dec
    
    # 1. Explained Variance
    residual_var = torch.var(val_activations - reconstruction)
    total_var = torch.var(val_activations)
    explained_var = 1.0 - (residual_var / total_var)
    
    # 2. L0 Sparsity
    l0 = (acts > 0).float().sum(dim=-1).mean()
    
    # 3. Dead Neurons (frequency < 1e-6)
    dead_fraction = (acts.sum(dim=0) == 0).float().mean()
    
    print(f"Explained Variance: {explained_var.item():.4f} (Target >= 0.85)")
    print(f"Mean L0: {l0.item():.1f} (Target ~ 32)")
    print(f"Dead Neuron Fraction: {dead_fraction.item():.4f} (Target <= 0.05)")
    assert explained_var >= 0.85, "Explained variance below threshold!"
```
