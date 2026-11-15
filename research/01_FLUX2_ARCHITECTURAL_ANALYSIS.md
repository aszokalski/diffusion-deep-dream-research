# Architectural Specification & Deep Analysis: FLUX.2-klein-base-4B

**Document ID:** `research/01_FLUX2_ARCHITECTURAL_ANALYSIS.md`  
**Target Foundation Model:** `black-forest-labs/FLUX.2-klein-base-4B`  
**Associated Frameworks:** Rectified Flow Transformers (DiT), Sparse Autoencoders (arXiv:2501.18052), Diffusion DeepDream (arXiv:2605.08218)  
**Distribution License:** Apache 2.0  

---

## 1. Executive Summary & Foundational Specifications

Modern generative diffusion has decisively shifted from convolutional U-Net architectures (e.g., Stable Diffusion 1.4/1.5/2.1, SDXL) toward Rectified Flow Diffusion Transformers (DiTs). `black-forest-labs/FLUX.2-klein-base-4B` represents the state-of-the-art open-weights foundation DiT designed for extreme representational density, high compositional fidelity, and efficient execution.

Containing ~4.1 billion parameters, FLUX.2 Klein Base 4B deploys a hybrid **25-block Multimodal Diffusion Transformer (MMDiT)** operating on Rectified Flow trajectories in a continuous velocity vector field. The model couples an expressive **Qwen3-4B** multi-layer text representation with a high-capacity 32-channel **AutoencoderKLFlux2** spatial latent representation, integrated via **$2 \times 2$ patch packing** into a 128-dimensional input channel sequence.

This document establishes the definitive architectural specification of `black-forest-labs/FLUX.2-klein-base-4B` for downstream mechanistic interpretability, hook insertion, Sparse Autoencoder (SAE) dictionary learning, and gradient-based latent visualization.

---

## 2. Comprehensive Model Component Specifications

### 2.1 Architectural Parameter Matrix

| Structural Dimension | Configuration Field | Exact Quantitative Value | Operational Meaning in DiT Pipeline |
| :--- | :--- | :--- | :--- |
| **Model Class** | `_class_name` | `Flux2Transformer2DModel` | Rectified Flow Multimodal DiT backbone |
| **Total Parameters** | Total Weights | ~4.12 Billion ($\sim 8.24\text{ GB}$ in BF16) | Foundation generative capacity |
| **Hidden Dimension ($d_{\text{model}}$)** | `hidden_size` | **3072** | Primary residual stream channel width |
| **Attention Heads** | `num_attention_heads` | **24** | Multi-head attention partitioning |
| **Head Dimension ($d_{\text{head}}$)** | `attention_head_dim` | **128** ($24 \times 128 = 3072$) | Query, Key, Value subspace dimension |
| **Double-Stream Blocks** | `num_layers` | **5** (`transformer_blocks.0`–`.4`) | Modality-specific parallel streams with cross-attention |
| **Single-Stream Blocks** | `num_single_layers` | **20** (`single_transformer_blocks.0`–`.19`) | Unified concatenated text-image sequence blocks |
| **Total Block Count** | Total Depth | **25 blocks** | Full forward pass transformer block depth |
| **MLP Expansion Ratio** | `mlp_ratio` | **3.0** | Feedforward hidden width = $3072 \times 3 = 9216$ |
| **Positional Embedding** | RoPE (`axes_dims_rope`) | `[32, 32, 32, 32]` ($\sum = 128 = d_{\text{head}}$) | 4D Rotary Positional Embedding (Time, Y, X, Modality) |
| **RoPE Base Theta** | `rope_theta` | **2000.0** | Frequency scaling parameter for RoPE coordinates |
| **Text Conditioning Dim** | `joint_attention_dim` | **7680** | Concatenated 3-layer output of Qwen3-4B ($2560 \times 3$) |
| **Pooled Projection Dim** | `pooled_projection_dim` | **3072** | Global pooled text embedding for AdaLN modulation |
| **Input Channels** | `in_channels` | **128** | Packed latent patches ($32 \text{ VAE channels} \times 2 \times 2$) |
| **Output Channels** | `out_channels` | **128** | Predicted latent velocity field $\hat{v} = \frac{dx}{dt}$ |
| **Guidance Conditioning** | `guidance_embeds` | Boolean (`True`) | Embedded scalar guidance factor for CFG synthesis |

---

## 3. Detailed Subsystem Architecture

### 3.1 The 25-Block Hybrid Transformer Backbone

```
                  ┌────────────────────────────────────────────────────────┐
                  │                 FLUX.2-klein-base-4B                   │
                  │             Overall Computation Dataflow               │
                  └────────────────────────────────────────────────────────┘

Image Latents z_0                     Text Tokens c_text
[B, 32, H/16, W/16]                   [B, S_txt, 7680]
       │                                     │
       ▼ (2x2 Patch Packing)                 ▼ (Context Embedder)
  [B, S_img, 128]                       [B, S_txt, 3072]
       │                                     │
       ▼ (Linear x_embedder)                 │
  [B, S_img, 3072]                           │
       │                                     │
       ├─────────────────────────────────────┘
       ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ DOUBLE-STREAM STAGE (5 Blocks: transformer_blocks.0 ... 4)              │
 │                                                                         │
 │  Visual Stream:  h_img  ──► AdaLN-Zero ──► Dual Attention ──► MLP ─────┐ │
 │                                                  ▲                      │ │
 │                                                  │ (Shared QKV Proj)    │ │
 │  Text Stream:    h_txt  ──► AdaLN-Zero ──► Dual Attention ──► MLP ─────┴─┤ │
 └─────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼ Concat Sequence along dim=1
                        h_joint = [h_txt ; h_img]  ──► [B, S_txt + S_img, 3072]
                                       │
 ┌─────────────────────────────────────▼───────────────────────────────────┐
 │ SINGLE-STREAM STAGE (20 Blocks: single_transformer_blocks.0 ... 19)     │
 │                                                                         │
 │  Unified Stream: h_joint ──► AdaLN-Zero-Single ──► Unified Self-Attn    │
 │                                                               │         │
 │                                                               ▼         │
 │                          h_joint + Residual   ◄── Linear Proj ◄─ MLP    │
 └─────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼ Dynamic Tail-Slice Visual Tokens [:, -S_img:, :]
                                 [B, S_img, 3072]
                                       │
                                       ▼ (norm_out + proj_out)
                             Velocity Field Output v_t
                                 [B, S_img, 128]
                                       │
                                       ▼ (2x2 Patch Unpacking)
                               [B, 32, H/16, W/16]
```

#### 3.1.1 Double-Stream Blocks (`transformer_blocks.0`–`.4`)
In the first 5 blocks, the image sequence $z_{\text{img}} \in \mathbb{R}^{B \times S_{\text{img}} \times 3072}$ and text sequence $z_{\text{txt}} \in \mathbb{R}^{B \times S_{\text{txt}} \times 3072}$ maintain separate feature representations and independent feedforward networks (MLPs), while interacting through unified multimodal multi-head attention:
1. **Modulation:** Conditioning vector $y = \text{MLP}(t_{\text{emb}} + g_{\text{emb}} + \text{pooled\_txt})$ computes six adaptive modulation vectors per stream: $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$ via `AdaLayerNormZero`:
   $$\hat{z}_{\text{img}} = (1 + \gamma_1) \odot \text{LayerNorm}(z_{\text{img}}) + \beta_1$$
2. **Attention Interaction:** Queries, Keys, and Values are projected independently for image and text tokens, concatenated along the sequence length, and subjected to joint scaled dot-product attention with 4D RoPE:
   $$Q = [Q_{\text{txt}}; Q_{\text{img}}], \quad K = [K_{\text{txt}}; K_{\text{img}}], \quad V = [V_{\text{txt}}; V_{\text{img}}]$$
   $$A = \text{Softmax}\left( \frac{Q K^T}{\sqrt{d_{\text{head}}}} + \mathcal{R}_{\text{RoPE}} \right) V$$
3. **Stream Separation & Feedforward:** The attention output is partitioned back into $[A_{\text{txt}}; A_{\text{img}}]$, scaled by $\alpha_1$, and added to the residual stream. A specialized modality MLP then processes each stream independently:
   $$z_{\text{img}}^{(l+1)} = z_{\text{img}}^{(l)} + \alpha_1 A_{\text{img}} + \alpha_2 \text{MLP}_{\text{img}}\left( (1 + \gamma_2) \odot \text{LayerNorm}(z_{\text{img}}') + \beta_2 \right)$$

#### 3.1.2 Single-Stream Blocks (`single_transformer_blocks.0`–`.19`)
After Block 4, FLUX.2 concatenates the visual tokens and text tokens into a single unified sequence of length $S_{\text{total}} = S_{\text{txt}} + S_{\text{img}}$:
$$z = [z_{\text{txt}}; z_{\text{img}}] \in \mathbb{R}^{B \times (S_{\text{txt}} + S_{\text{img}}) \times 3072}$$
In the subsequent 20 single-stream blocks:
1. A single shared linear projection produces query, key, value, and MLP pre-activations simultaneously.
2. Attention operates over the full combined sequence, enabling visual tokens to attend freely to text tokens and vice versa without distinct cross-attention projections.
3. Linear projection `proj_out` maps unified attention and MLP outputs back to the 3072-dimensional residual stream.
4. **Dynamic Token Tail-Slicing Invariance:** Because visual features and text features share the same sequence tensor ($Z = [z_{\text{txt}} \,\|\, z_{\text{img}}]$), extracting spatial visual features requires precise slicing. Crucially, prompt token length $S_{\text{txt}}$ is variable depending on tokenization, dynamic padding, and null prompts ($c = \text{""}$ where $S_{\text{txt}} = 2$). Any static offset assumption (e.g. slicing from index 512) either triggers fatal assertion crashes when $S_{\text{total}} \le 512$ or discards hundreds of valid visual tokens when $S_{\text{txt}} < 512$, irreversibly corrupting the 2D spatial grid topology. Consequently, visual patch extraction MUST be executed dynamically from the sequence tail:
   $$z_{\text{img}} = z[:, -S_{\text{img}}:, :]$$
   where $S_{\text{img}} = (H/32) \times (W/32)$ image patch tokens ($2\times 2$ patch packing at $16\times$ downsampling; e.g. $1024$ tokens for $1024 \times 1024$, or $256$ tokens for $512 \times 512$). Tail-slicing is mathematically invariant to prompt length $S_{\text{txt}}$ and guarantees exact spatial preservation across all conditioning regimes.

---

### 3.2 Variational Autoencoder (`AutoencoderKLFlux2`) & $2 \times 2$ Patch Packing

The autoencoder compresses high-resolution RGB pixel space into a compact continuous latent manifold:

```
RGB Input [B, 3, H, W]
       │
       ▼ VAE Encoder (f = 16x spatial downsampling)
Raw Latent [B, 32, H/16, W/16]
       │
       ▼ Batch Normalization (vae.bn: batch_norm_eps=1e-4, momentum=0.1)
Normalized Latent z [B, 32, H_lat, W_lat]
       │
       ▼ 2x2 Spatial Patch Packing
Packed Tokens [B, (H_lat/2)*(W_lat/2), 32 * 2 * 2]  ==  [B, S_img, 128]
```

#### 3.2.1 32-Channel VAE Representation with Batch Normalization (`vae.bn`)
Unlike SD 1.4 (which uses 4 latent channels and ad-hoc scaling factor $\approx 0.18215$) or SDXL (4 channels with scaling factor $\approx 0.13025$), FLUX.2 Klein deploys:
- **Latent Channel Depth:** $C_{\text{lat}} = 32$ continuous latent channels.
- **Spatial Compression Factor:** $f = 16$. An image of resolution $1024 \times 1024$ produces a spatial latent of dimension $32 \times 64 \times 64$. An image of $512 \times 512$ yields $32 \times 32 \times 32$.
- **Batch Normalization Module (`vae.bn`):** Latent channels are dynamically normalized through a calibrated batch normalization layer with:
  $$\text{batch\_norm\_eps} = 10^{-4}, \quad \text{batch\_norm\_momentum} = 0.1$$
  This ensures zero-mean, unit-variance standardized latent coordinates across arbitrary image distributions, eliminating the need for manual scalar latent renormalization multipliers.

#### 3.2.2 $2 \times 2$ Spatial Patch Packing
To optimize sequence length for self-attention, FLUX.2 unrolls non-overlapping $2 \times 2$ spatial neighborhoods of latent vectors into the channel dimension before entering the transformer:
1. Spatial dimensions undergo a $2\times$ reduction:
   $$H_{\text{seq}} = \frac{H_{\text{lat}}}{2} = \frac{H}{32}, \quad W_{\text{seq}} = \frac{W_{\text{lat}}}{2} = \frac{W}{32}$$
2. The channel count expands by $2 \times 2 = 4$:
   $$C_{\text{in}} = C_{\text{lat}} \times 2 \times 2 = 32 \times 4 = 128$$
3. Total visual sequence length:
   $$S_{\text{img}} = H_{\text{seq}} \times W_{\text{seq}} = \left(\frac{H}{32}\right) \times \left(\frac{W}{32}\right)$$
   - At $1024 \times 1024 \implies 32 \times 32 = \mathbf{1024}$ image tokens.
   - At $512 \times 512 \implies 16 \times 16 = \mathbf{256}$ image tokens.

---

### 3.3 Text Encoder: Multi-Layer Qwen3-4B Feature Concatenation

FLUX.2 Klein departs from T5-XXL / CLIP dual encoders by adopting **Qwen3-4B**, an advanced open-weights autoregressive decoder-only foundation LLM.

```
Input Prompt Tokens [B, S_txt <= 512]
                     │
                     ▼ Qwen3-4B LLM Backbone (Hidden Dim d_qwen = 2560)
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ Hidden State Extractions:                                               │
 │   Layer  9 Hidden State: h_9  in R^{B x S_txt x 2560}                   │
 │   Layer 18 Hidden State: h_18 in R^{B x S_txt x 2560}                   │
 │   Layer 27 Hidden State: h_27 in R^{B x S_txt x 2560}                   │
 └─────────────────────────────────────────────────────────────────────────┘
                     │
                     ▼ Feature Dimension Concatenation
  h_concat = [h_9 ; h_18 ; h_27]  in  R^{B x S_txt x (2560 * 3)}
                                  ==  R^{B x S_txt x 7680}
                     │
                     ▼ Linear Projection (context_embedder)
       Text Sequence Tokens c_text in R^{B x S_txt x 3072}
```

1. **Extraction Layers:** Three distinct depth strata are sampled from Qwen3-4B:
   - Layer 9 (Early-Mid): Syntax, lexical semantics, surface-level part-of-speech dependencies.
   - Layer 18 (Mid-Deep): Relational composition, semantic role binding, attribute-object associations.
   - Layer 27 (Deep): High-level contextual synthesis, global narrative intent, stylistic framing.
2. **Multi-Scale Concatenation:** Concatenating these three representations along the hidden axis yields:
   $$d_{\text{joint}} = 2560 \times 3 = \mathbf{7680}$$
   This multi-scale hierarchy delivers rich semantic grounding that prevents the loss of fine-grained spatial or syntactic attributes during generative synthesis.
3. **Context Length:** Padded or truncated up to $S_{\text{txt}} = 512$ tokens.
4. **Pooled Text Embedding:** In parallel with the sequence representation, global pooled text embeddings are extracted and projected to $\mathbb{R}^{3072}$ to provide global conditioning for the adaptive modulation layers (`AdaLayerNormZero`).

---

### 3.4 Continuous Rectified Flow ODE Dynamics & `FlowMatchEulerDiscreteScheduler`

FLUX.2 Klein is governed by **Rectified Flow** dynamics (Lipman et al., 2023; Liu et al., 2023; Albergo & Vanden-Eijnden, 2023), replacing stochastic SDEs (e.g., DDPM/DDIM) with straight-line ordinary differential equations.

#### 3.4.1 Trajectory Formulation and Velocity Field
The forward generative process defines a continuous linear interpolation between data distribution $x_0 \sim p_{\text{data}}$ and standard Gaussian noise $x_1 \sim \mathcal{N}(0, I)$ parameterized by continuous time $t \in [0, 1]$:
$$x_t = (1 - t) x_0 + t x_1$$
Differentiating with respect to $t$ yields the instantaneous velocity field:
$$\frac{dx_t}{dt} = x_1 - x_0 = v(x_t, t)$$
The neural network $v_\theta(x_t, t, c)$ is trained to directly regress this true velocity field under the flow-matching objective:
$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0, 1), x_0, x_1} \left[ \| v_\theta(x_t, t, c) - (x_1 - x_0) \|_2^2 \right]$$

#### 3.4.2 Euler Integration Step
Sampling from pure noise $x_1$ to clean latent $x_0$ integrates backward from $t = 1.0 \to t = 0.0$ via discrete Euler steps:
$$x_{t - \Delta t} = x_t - \Delta t \cdot v_\theta(x_t, t, c)$$
where $\Delta t = \frac{1}{N_{\text{steps}}}$ (typically $N_{\text{steps}} \in [20, 50]$ for foundation generation).

#### 3.4.3 Dynamic Resolution Shifting
Because higher pixel resolutions contain substantially greater high-frequency detail, the optimal noise schedule must allocate more integration steps to the noisy regime ($t \to 1.0$). FLUX.2 uses dynamic time shifting:
$$t_{\text{shifted}} = \frac{s \cdot t}{1 + (s - 1) \cdot t}$$
where the shift scale $s$ is dynamically computed from the spatial sequence length $S_{\text{img}}$:
$$s = s_{\text{base}} + (s_{\text{max}} - s_{\text{base}}) \cdot \frac{\sqrt{S_{\text{img}}} - \sqrt{S_{\text{min}}}}{\sqrt{S_{\text{max}}} - \sqrt{S_{\text{min}}}}$$
with defaults `shift = 3.0`, `use_dynamic_shifting = True`, `base_shift = 0.5`, `max_shift = 1.15`.

---

## 4. Architectural Comparison with Predecessor Models

The following table contrasts `FLUX.2-klein-base-4B` against relevant diffusion architectures:

| Architectural Property | Stable Diffusion 1.4 | SDXL 1.0 | FLUX.1-dev | FLUX.1-schnell | FLUX.2-klein-base-4B |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Generative Paradigm** | Discrete DDPM SDE | Discrete DDPM SDE | Rectified Flow ODE | Step-Distilled ODE | **Rectified Flow ODE** |
| **Backbone Type** | 2D Convolutional U-Net | 2D Convolutional U-Net | MMDiT (19 double + 38 single) | MMDiT (19 double + 38 single) | **MMDiT (5 double + 20 single)** |
| **Parameters** | 860M | 2.6B | 12.0B | 12.0B | **4.12B** |
| **Hidden Dimension ($d_{\text{model}}$)** | Variable (320–1280) | Variable (320–1280) | 3072 | 3072 | **3072** |
| **Text Encoder(s)** | CLIP ViT-L/14 (768) | CLIP ViT-L + OpenCLIP BigG (2048) | CLIP ViT-L + T5-XXL (4096) | CLIP ViT-L + T5-XXL (4096) | **Qwen3-4B (3 layers $\to$ 7680)** |
| **VAE Latent Channels** | 4 channels | 4 channels | 16 channels | 16 channels | **32 channels (`vae.bn`)** |
| **Patch Packing** | None ($1 \times 1$ conv) | None ($1 \times 1$ conv) | $2 \times 2$ packing (64 ch) | $2 \times 2$ packing (64 ch) | **$2 \times 2$ packing (128 ch)** |
| **CFG Flexibility** | Continuous ($w \in [1, 15]$) | Continuous ($w \in [1, 15]$) | Continuous ($w \in [1, 10]$) | Fixed ($w = 1.0$) | **Continuous ($w \in [1, 10]$)** |
| **Trajectory Steps** | 50 steps | 30–50 steps | 28–50 steps | 4 steps (fixed) | **20–50 steps** |
| **VRAM for Full Model** | $\sim 3.5\text{ GB}$ | $\sim 7.0\text{ GB}$ | $\sim 24.0\text{ GB}$ | $\sim 24.0\text{ GB}$ | **$\sim 8.2\text{ GB}$ (DiT) / 14 GB (Total)** |
| **Single-GPU Friendly** | Yes | Yes | No (requires A100/H100) | No (requires A100/H100) | **Yes (RTX 4090, L4, A100)** |

---

## 5. Formal Tensor Dimension Flow & Interceptor Interface Requirements

To interface `FLUX.2-klein-base-4B` with the existing codebase (`hooked_model_wrapper.py`), we establish the exact tensor shapes at every structural boundary:

```
1. Image Input:
   I_rgb: torch.Tensor [B, 3, H, W]

2. VAE Encoding & Normalization:
   z_raw = vae.encode(I_rgb).latent_dist.sample()      # [B, 32, H/16, W/16]
   z_norm = vae.bn(z_raw)                              # [B, 32, H/16, W/16]

3. 2x2 Spatial Packing:
   z_packed = pack_latents(z_norm)                     # [B, S_img, 128]
   where S_img = (H / 32) * (W / 32)

4. Text Token Extraction & Concatenation:
   tokens = tokenizer(prompt, max_length=512)          # [B, S_txt <= 512]
   h_9, h_18, h_27 = qwen3(tokens, output_hidden_states=True)
   c_txt = torch.cat([h_9, h_18, h_27], dim=-1)        # [B, S_txt, 7680]
   c_pooled = qwen3_pooler(c_txt)                      # [B, 3072]

5. DiT Input Embedding:
   h_img = x_embedder(z_packed)                        # [B, S_img, 3072]
   h_txt = context_embedder(c_txt)                     # [B, S_txt, 3072]

6. Double-Stream Blocks (0 to 4):
   h_img, h_txt = transformer_blocks[i](h_img, h_txt, temb)
   # Shapes remain strictly:
   # h_img: [B, S_img, 3072]
   # h_txt: [B, S_txt, 3072]

7. Single-Stream Concatenation:
   h_joint = torch.cat([h_txt, h_img], dim=1)          # [B, S_txt + S_img, 3072]

8. Single-Stream Blocks (0 to 19):
   h_joint = single_transformer_blocks[j](h_joint, temb) # [B, S_txt + S_img, 3072]

9. Visual Dynamic Tail-Slicing & Velocity Projection:
   h_img_out = h_joint[:, -S_img:, :]                  # [B, S_img, 3072]
   v_packed = proj_out(norm_out(h_img_out))            # [B, S_img, 128]

10. 2x2 Spatial Unpacking:
   v_spatial = unpack_latents(v_packed)                # [B, 32, H/16, W/16]
```

### 5.1 Critical Codebase Refactoring Requirements
1. **Property Generalization:** `HookedModelWrapper` must be refactored to query `pipe.transformer` when `hasattr(pipe, "transformer")` evaluates to `True`, deprecating the hard assertion `assert hasattr(pipe, "unet")`.
2. **Forward Signature Harmonization:** The intercepted forward pass in `modified_diffusion_pipeline_adapter.py` must support the MMDiT call signature:
   ```python
   pipe.transformer(
       hidden_states=z_packed,
       encoder_hidden_states=c_txt,
       pooled_projections=c_pooled,
       timestep=continuous_t,
       img_ids=img_ids,
       txt_ids=txt_ids,
       guidance=guidance_scale,
   )
   ```
3. **Continuous Timestep Registry:** Replace the discrete integer timestep assumption `pipe.scheduler.set_timesteps(50)` with continuous flow matching timesteps $t \in [0.0, 1.0]$.
4. **Dynamic Token Tail-Slicing Hook Guard:** For all hook registrations on `single_transformer_blocks.*`, implement the automated spatial slicing rule using tail-slicing:
   ```python
   def extract_visual_tokens(act: torch.Tensor, img_seq_len: int) -> torch.Tensor:
       """
       Slices exactly img_seq_len tokens from the tail of the unified sequence:
           z_img = act[:, -img_seq_len:, :]
       where img_seq_len = (H // 32) * (W // 32) for 2x2 patch packing.
       
       Robustly handles variable-length prompts (e.g. 77 tokens), dynamic padding,
       and empty prompts (c = "" where txt_len = 2) without crashing or mutilating
       the 2D spatial grid topology.
       """
       if act.ndim == 3 and act.shape[1] >= img_seq_len:
           return act[:, -img_seq_len:, :]
       return act
   ```

---

## 6. References

- **Albergo, M. S., & Vanden-Eijnden, E.** (2023). *Building Normalizing Flows with Stochastic Interpolants*. ICLR 2023.
- **Black Forest Labs.** (2024). *FLUX.1 Technical Report*. BFL Whitepaper.
- **Cywiński, B., & Deja, K.** (2025). *SAeUron: Interpretable Concept Unlearning in Diffusion Models with Sparse Autoencoders*. arXiv:2501.18052.
- **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nicklas, M., & Le, M.** (2023). *Flow Matching for Generative Modeling*. ICLR 2023.
- **Liu, X., Gong, C., & Liu, Q.** (2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023.
- **Peebles, W., & Xie, S.** (2023). *Scalable Diffusion Models with Transformers (DiT)*. ICCV 2023.
- **Qwen Team.** (2024). *Qwen2.5 Technical Report*. Alibaba Group.
- **Szokalski, A., & Modrzejewski, M.** (2026). *Deep Dreams Are Made of This: Visualizing Monosemantic Features in Diffusion Models*. arXiv:2605.08218.
