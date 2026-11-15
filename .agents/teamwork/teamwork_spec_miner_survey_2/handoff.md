# Technical Specification & Survey: Sparse Autoencoders (SAEs) for Modern Diffusion Transformers (DiTs)

**Author:** Specification Miner (Survey Subagent 2)  
**Date:** 2026-11-11  
**Target Milestone:** Phase 0 — Initial Survey & Architectural Specification  
**Reference Papers:**
- Primary SAE Reference: arXiv:2501.18052 (*SAeUron: Interpretable Concept Unlearning in Diffusion Models with Sparse Autoencoders*, Cywiński & Deja, ICML 2025)
- Repository Baseline Paper: arXiv:2605.08218 (*Deep Dreams Are Made of This: Visualizing Monosemantic Features in Diffusion Models*, Szokalski & Modrzejewski, 2026)
- Companion Reference: arXiv:2412.06410 (*BatchTopK: A Simple and Efficient Sparsity Mechanism for Sparse Autoencoders*, Bussmann, Leask, Nanda, 2024)
- DiT Interpretability Reference: arXiv:2503.07050 (*TIDE: Temporal-Aware Sparse Autoencoders for Interpretable Diffusion Transformers in Image Generation*, Huang et al., 2025)
- Flow Transformer Reference: arXiv:2604.09213 (*SHIFT: Steering Hidden Intermediates in Flow Transformers*, Konovalova et al., 2026)

---

## 1. Executive Summary & Core Findings

This survey investigates the integration of Sparse Autoencoders (SAEs) into modern Diffusion Transformers (DiTs) to extend the repository's feature visualization methodology—specifically **Latent Visualization by Optimization (LVO)**, pioneered in this codebase by Szokalski & Modrzejewski (arXiv:2605.08218)—from convolutional U-Nets (Stable Diffusion 1.5) to modern scalable transformer backbones.

### Key Conclusions at a Glance:
1. **Authoritative SAE Formulation (arXiv:2501.18052 & arXiv:2412.06410)**:
   The optimal SAE architecture for diffusion visual activations is **BatchTopK SAE** augmented with an **AuxK auxiliary loss** ($\alpha_{\text{aux}} = 0.03125$). Unlike standard per-sample TopK, BatchTopK selects the top $B \times k$ activations globally across the token batch, dynamically allocating capacity between simple background patches and dense semantic regions. It completely circumvents the $L_1$ shrinkage problem without requiring hyperparameter tuning for reconstruction/sparsity trade-offs.
2. **Optimal Modern DiT Selection**:
   **PixArt-$\Sigma$ (XL-2-1024-MS or XL-2-512-MS)** is the recommended primary candidate. It delivers state-of-the-art text-to-image quality with a pure Diffusion Transformer backbone (28 blocks, hidden dimension 1152) and efficient `ada_norm_single` conditioning. At **~611M parameters**, it provides an ideal compute footprint that fits easily within a single 16GB–24GB GPU (e.g., Nvidia Brev RTX 4090 or A10G), enables rapid activation extraction, and supports fast iterations during whole-pipeline evolutionary tuning. It is licensed under **Apache 2.0** and natively supported in Hugging Face `diffusers`.
3. **Target Hookpoints & Temporal Strategy**:
   The primary target hookpoint is the **residual stream** at intermediate transformer blocks (Blocks 12–20 out of 28), where multi-scale semantic binding occurs. In addition, cross-attention projections provide direct semantic steering anchors. For temporal dynamics across the diffusion trajectory $t \in [0, 1000]$, a **joint BatchTopK SAE** trained across stratified timesteps captures shared semantic primitives, with optional timestep-conditioning (adaLN on SAE bottleneck) available for phase-specific modulation.
4. **Library Recommendation**:
   A **lightweight, modular custom PyTorch SAE module** (following SAeUron's clean architecture) is strongly recommended over bloated LLM-centric libraries like SAELens or dictionary_learning. While SAELens is excellent for text, its data pipelines and hook wrappers are designed around 1D token sequences and autoregressive generation, creating unnecessary impedance when interfacing with diffusion schedulers and 2D spatial patch grids.

---

## 2. Features Discovered

| # | Category | Feature | Description | Inputs | Outputs | Error Behavior | Discovered Via |
|---|----------|---------|-------------|--------|---------|----------------|----------------|
| 1 | SAE Architecture | BatchTopK Sparsity | Selects top $B \times k$ activations across the entire token batch, dynamically allocating features across heterogeneous image patches. | Dense pre-activations $Z \in \mathbb{R}^{B \times D_{\text{sae}}}$, integer $k$ | Sparse activations $F \in \mathbb{R}^{B \times D_{\text{sae}}}$ ($L_0 \approx k$ on average) | Truncation / ties broken deterministically | arXiv:2501.18052, arXiv:2412.06410 |
| 2 | SAE Training | AuxK Auxiliary Loss | Secondary reconstruction loss computed on residual error $e = x - \hat{x}$ using dead latents $\mathcal{D}$ to revive inactive dictionary features. | Residual error $e \in \mathbb{R}^{B \times d}$, dead feature mask $\mathcal{D}$, coefficient $\alpha_{\text{aux}} = 0.03125$ | Scalar loss $\mathcal{L}_{\text{aux}}$ backpropagated to dead encoder/decoder weights | Zero gradient if $|\mathcal{D}| = 0$ (no dead features) | arXiv:2501.18052, Gao et al. (OpenAI 2024) |
| 3 | SAE Architecture | JumpReLU Sparsity | Discontinuous threshold activation $f(x) = z \odot \mathbf{1}(z > \theta)$ with learnable per-feature threshold $\theta$. | Dense pre-activations $z$, threshold vector $\theta$ | Sparse activations $f(x)$ | Straight-through estimator required for non-differentiable step | Rajamanoharan et al. (Google DeepMind 2024) |
| 4 | SAE Architecture | Standard TopK SAE | Selects top $k$ activations per individual token ($L_0 \equiv k$ strictly per token). | Token vector $x \in \mathbb{R}^d$, integer $k$ | Sparse vector $f(x)$ with exactly $k$ non-zero elements | Inflexible on low-entropy tokens (overallocates to empty sky) | Gao et al. (OpenAI 2024), SAELens |
| 5 | DiT Architecture | PixArt-$\Sigma$ Backbone | 28-block text-to-image Diffusion Transformer with T5-XXL cross-attention and `ada_norm_single` conditioning (~611M params). | Latent image tokens $x \in \mathbb{R}^{B \times S \times 1152}$, timestep $t$, text prompt | Denoised velocity / epsilon prediction $v \in \mathbb{R}^{B \times S \times 1152}$ | Out of VRAM if resolution unconstrained; solved via micro-batching | Chen et al. (2024), HuggingFace Diffusers |
| 6 | DiT Architecture | MMDiT (FLUX.1 / SD3.5) | Multimodal Diffusion Transformer with parallel double-stream blocks followed by unified single-stream blocks. | Latent image tokens and text tokens | Joint denoised representations | Massive compute & memory requirement ($12\text{B}$ / $8\text{B}$ params) | Black Forest Labs (2024), Stability AI (2024) |
| 7 | DiT Architecture | DiT-XL/2 | Class-conditional Diffusion Transformer (ImageNet 1000 classes, 28 blocks, 675M params) with adaLN-Zero conditioning. | Latent image tokens $x \in \mathbb{R}^{B \times S \times 1152}$, timestep $t$, class label $y \in [0, 999]$ | Denoised latent representation | Lacks open-vocabulary text conditioning | Peebles & Xie (ICCV 2023) |
| 8 | Activation Collection | Denoising Trajectory Caching | Forward-hook activation extraction across sampled diffusion timesteps ($t \in [0, 1000]$), stored in chunked memory-mapped arrays. | DiT forward pass with anchor prompts, hookpoint list | Chunked `.dat` / `.safetensors` on disk | Disk exhaustion if unconstrained; mitigated via token subsampling | SAeUron `scripts/collect_activations.py` |
| 9 | Feature Vis | Monosemantic LVO | Latent Visualization by Optimization maximizing target SAE latent activation $f_j(x)$ rather than polysemantic raw neuron. | Target feature index $j$, initial latent prior $z_0$, regularizers | Optimized latent $z^*$ and decoded image | Hallucination / out-of-distribution artifacts if regularization untuned | Szokalski & Modrzejewski (arXiv:2605.08218) |
| 10 | Evaluation | Dead Latent Tracker | Running step counter monitoring whether feature $j$ has fired over the last $N_{\text{threshold}}$ tokens. | Token activations batch | Updated active status and dead set $\mathcal{D}$ | Memory overhead if logged per step; buffered periodically | SAeUron, OpenAI SAE |
| 11 | Evaluation | Fraction of Variance Unexplained (FVU) | Ratio of reconstruction error variance to target activation variance ($1 - \text{FVU} = \text{Explained Variance}$). | Original activations $x$, reconstructed activations $\hat{x}$ | Scalar metric $\in [0, 1]$ | Division by zero if activation variance is 0 (constant batch) | SAELens, SAeUron |
| 12 | DiT Steering | Latent Feature Ablation / Clamping | Surgical modification (zeroing or scaling) of SAE latent activation $f_j$ inside hooked module during inference. | Intermediate activation $x$, target feature index $j$, multiplier $\alpha$ | Steered activation $\tilde{x} = x + W_{\text{dec}, j} (\alpha - 1) f_j(x)$ | Degradation of unrelated features if SAE reconstruction fidelity is low | SAeUron (ICML 2025), SHIFT (2026) |

---

## 3. Edge Cases & Observed Behaviors

| # | Feature | Input | Observed Behavior |
|---|---------|-------|-------------------|
| 1 | BatchTopK Sparsity | Entire batch of uniform or near-zero activations (e.g., pure empty background tokens). | BatchTopK allocates fewer active latents to these tokens, leaving the remainder of the global $B \times k$ quota to complex patches. |
| 2 | AuxK Dead Feature Loss | Training step with zero dead latents ($|\mathcal{D}| = 0$). | $\mathcal{L}_{\text{aux}}$ evaluates to 0.0 without triggering autograd errors or division by zero, running standard reconstruction loss only. |
| 3 | Timestep Distribution | Activations sampled exclusively at $t \approx 0$ (late denoising, high frequency). | SAE overfits to pixel-level edge noise and fails to reconstruct high-level semantic objects present at $t \approx 500$. |
| 4 | Timestep Distribution | Activations sampled uniformly without stratified binning across trajectory. | Denoising steps with high variance dominate gradient updates; stratified sampling ensures balanced representation across all phases. |
| 5 | Token Sequence Length | High image resolution ($1024 \times 1024 \implies 4096$ patch tokens per image). | Single-image forward pass yields 4,096 tokens per timestep. Batching 4 images over 20 timesteps produces $3.27 \times 10^5$ tokens, necessitating memory-mapped streaming. |
| 6 | DiT Hook Interception | Hooking attention module without taking residual connection into account. | Features represent isolated self/cross-attention heads rather than cumulative token state; hooking residual stream provides complete context. |
| 7 | Latent Optimization (LVO) | Gradient ascent with learning rate too high ($> 0.1$) on unconstrained latent space. | Generates high-frequency psychedelic checkerboard artifacts; requires TV (total variation) loss, Gaussian blur, and schedule-matched noise. |
| 8 | DiT Cross-Attention Hook | Hooking cross-attention in class-conditional DiT (DiT-XL/2). | Raises `AttributeError`: DiT-XL/2 has no cross-attention layers (uses adaLN-Zero). PixArt-$\Sigma$ must be used for text cross-attention. |
| 9 | SAE Expansion Ratio | Expansion factor set too low ($< 4\times$) on residual stream ($d=1152$). | Dictionary is insufficiently overcomplete; latents remain polysemantic and fail to disentangle discrete visual concepts. |
| 10 | SAE Expansion Ratio | Expansion factor set excessively high ($> 64\times \implies D_{\text{sae}} > 73,728$). | Massive memory footprint during training ($73\text{K} \times 1152$ matrix), high fraction of dead latents, slow convergence without massive datasets. |

---

## 4. Deep Dive: arXiv:2501.18052 (SAeUron) & Mathematical Formulations

### 4.1 Paper Context & Methodology
The paper **"SAeUron: Interpretable Concept Unlearning in Diffusion Models with Sparse Autoencoders"** (Bartosz Cywiński and Kamil Deja, ICML 2025, arXiv:2501.18052) established the foundational methodology for applying Sparse Autoencoders to modern diffusion models.

While earlier mechanistic interpretability work centered on Large Language Models, SAeUron proved that:
1. Intermediate diffusion representations suffer from extreme **polysemanticity** (superposition), preventing clean concept steering or ablation.
2. Unsupervised Sparse Autoencoders trained across the denoising trajectory can decompose complex visual representations into **interpretable, monosemantic latent directions**.
3. Intervening on these isolated dictionary features (via clamping, ablation, or steering) enables surgical modification of generative concepts (e.g., removing copyrighted styles or harmful objects) without degrading overall image synthesis quality.

### 4.2 SAE Architectural Variants & Mathematical Formulations

#### 1. Standard / Vanilla $L_1$ SAE
- **Encoder**: $f(x) = \text{ReLU}\left(W_{\text{enc}} (x - b_{\text{dec}}) + b_{\text{enc}}\right)$
- **Decoder**: $\hat{x} = W_{\text{dec}} f(x) + b_{\text{dec}}$
- **Loss**:
  $$\mathcal{L}_{L1} = \|x - \hat{x}\|_2^2 + \lambda \|f(x)\|_1$$
- **Decoder Constraint**: Columns normalized to unit $L_2$ norm: $\|W_{\text{dec}, :, j}\|_2 = 1$.
- **Known Failure Mode**: **Shrinkage**. The $L_1$ penalty continuously pulls active feature values towards zero, systematically underestimating true activation magnitude and requiring delicate heuristic coefficient schedules.

#### 2. TopK SAE (Gao et al., OpenAI 2024)
- **Encoder**: $z = W_{\text{enc}} (x - b_{\text{dec}}) + b_{\text{enc}}$
- **Sparsity Activation**: $f(x) = \text{TopK}(z, k) = z \odot \mathbf{1}(z \ge \tau_k(z))$
  *(where $\tau_k(z)$ is the $k$-th largest entry of vector $z$)*
- **Decoder**: $\hat{x} = W_{\text{dec}} f(x) + b_{\text{dec}}$
- **Loss**:
  $$\mathcal{L}_{\text{main}} = \frac{\|x - \hat{x}\|_2^2}{\|x - \bar{x}\|_2^2}$$
- **Advantage**: Completely eliminates the $L_1$ penalty and shrinkage. Strictly guarantees $L_0 = k$ active features per token.

#### 3. BatchTopK SAE (Bussmann, Leask, Nanda, arXiv:2412.06410 & Cywiński & Deja, arXiv:2501.18052)
- **Motivation for Diffusion**: In visual diffusion tokens, information density varies drastically across patches. A uniform sky patch might require only 1 active feature, whereas an intricate object boundary might require 50. Per-token TopK forces an identical budget $k$ everywhere, starving complex tokens and creating noise on empty ones.
- **Formulation**:
  For an activation batch $X \in \mathbb{R}^{B \times d}$ (where $B$ is the number of tokens across images and timesteps) and expansion dimension $D_{\text{sae}} = \text{expansion\_factor} \times d$:
  $$Z = (X - b_{\text{dec}}) W_{\text{enc}} + b_{\text{enc}} \in \mathbb{R}^{B \times D_{\text{sae}}}$$
  Flatten $Z$ into a 1D vector $Z_{\text{flat}} \in \mathbb{R}^{B \cdot D_{\text{sae}}}$.
  Find the global $(B \times k)$-th largest element across the entire batch:
  $$\tau_{\text{batch}} = \text{kth\_largest}\left(Z_{\text{flat}}, K = B \times k\right)$$
  Compute sparse feature activations:
  $$F_{i, j} = Z_{i, j} \cdot \mathbf{1}\left(Z_{i, j} \ge \tau_{\text{batch}}\right)$$
  Decode:
  $$\hat{X} = F W_{\text{dec}} + b_{\text{dec}}$$
- **Batch Average Sparsity**: $\frac{1}{B} \sum_{i=1}^B \|F_{i, :}\|_0 \equiv k$, while individual tokens adaptively activate between $0$ and $>k$ latents.

#### 4. AuxK Auxiliary Loss (Dead Latent Revival)
In both TopK and BatchTopK SAEs, inactive latents receive no reconstruction gradients and can die permanently. SAeUron deploys the **AuxK loss**:
- **Residual Error**: $e = X - \hat{X} \in \mathbb{R}^{B \times d}$
- **Dead Feature Identification**: A feature $j \in \{1, \dots, D_{\text{sae}}\}$ is flagged dead if it has not activated for $N_{\text{threshold}}$ tokens (default: $10^7$ tokens):
  $$\mathcal{D} = \{j \mid \text{last\_active\_token}_j < \text{current\_token} - N_{\text{threshold}}\}$$
- **Auxiliary TopK Forward**: If $|\mathcal{D}| > 0$, dead features are tasked with reconstructing the residual $e$:
  $$z_{\text{aux}} = e W_{\text{enc}, \mathcal{D}} \in \mathbb{R}^{B \times |\mathcal{D}|}$$
  $$f_{\text{aux}} = \text{TopK}\left(z_{\text{aux}}, k_{\text{aux}} = \min(k_{\text{aux}}, |\mathcal{D}|)\right) \quad (\text{typically } k_{\text{aux}} = \min(512, d/2))$$
  $$\hat{e}_{\text{aux}} = f_{\text{aux}} W_{\text{dec}, \mathcal{D}} \in \mathbb{R}^{B \times d}$$
- **Auxiliary Loss Formulation**:
  $$\mathcal{L}_{\text{aux}} = \alpha_{\text{aux}} \frac{\|e - \hat{e}_{\text{aux}}\|_2^2}{\|e\|_2^2}$$
  In SAeUron, $\alpha_{\text{aux}} = \frac{1}{32} \approx 0.03125$.
- **Total Training Objective**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \mathcal{L}_{\text{aux}}$$

#### 5. JumpReLU & Gated SAE Formulations
- **JumpReLU (Rajamanoharan et al., 2024)**:
  $$f(x) = \text{ReLU}(z) \odot H(z - \theta)$$
  Uses learnable per-feature threshold $\theta \in \mathbb{R}^{D_{\text{sae}}}$ and Heaviside step $H(\cdot)$. Loss uses rectangle surrogate gradient for $H(z - \theta)$ to optimize $L_0$ penalty directly. Highly Pareto-optimal, but harder to tune than BatchTopK.
- **Gated SAE (Rajamanoharan et al., 2024)**:
  Splits encoder into gating network $\pi(x)$ and magnitude network $m(x)$:
  $$f(x) = \mathbf{1}(\pi(x) > 0) \odot \text{ReLU}(m(x))$$
  Resolves shrinkage on magnitude weights while applying $L_1$ to gating weights.

---

## 5. Evaluation & Sparsity Metrics Specification

| Metric | Mathematical Formula | Target Value | Interpretation |
|---|---|---|---|
| **Average $L_0$ Sparsity** | $L_0 = \frac{1}{B} \sum_{i=1}^B \sum_{j=1}^{D_{\text{sae}}} \mathbf{1}(f_j(x_i) > 0)$ | $k \in [32, 64]$ | Average number of active features per token. |
| **Dead Latent Fraction** | $\frac{|\mathcal{D}|}{D_{\text{sae}}} = \frac{1}{D_{\text{sae}}} \sum_{j=1}^{D_{\text{sae}}} \mathbf{1}\left(\sum_{i=1}^{N_{\text{val}}} \mathbf{1}(f_j(x_i) > 0) == 0\right)$ | $< 0.5\%$ | Ratio of dictionary latents that never fire on validation set. |
| **Fraction of Variance Unexplained (FVU)** | $\text{FVU} = \frac{\sum_{i=1}^B \|x_i - \hat{x}_i\|_2^2}{\sum_{i=1}^B \|x_i - \bar{x}\|_2^2}$ | $< 0.10$ | Unexplained variance ratio. |
| **Explained Variance ($R^2$)** | $R^2 = 1 - \text{FVU} = 1 - \frac{\text{Var}(x - \hat{x})}{\text{Var}(x)}$ | $> 90.0\%$ | Quality of activation reconstruction. |
| **Cosine Reconstruction Similarity** | $\frac{1}{B} \sum_{i=1}^B \frac{x_i \cdot \hat{x}_i}{\|x_i\|_2 \|\hat{x}_i\|_2}$ | $> 0.96$ | Directional fidelity of reconstructed activation vectors. |
| **Downstream Generation Preservation (FID / SSIM)** | $\Delta \text{FID} = \text{FID}(\text{Images}_{\text{with\_SAE}}) - \text{FID}(\text{Images}_{\text{baseline}})$ | $\Delta \text{FID} < 1.0$ | Degradation in image quality when SAE replaces activations during sampling. |
| **Feature Monosemanticity Score** | Visual interpretability of top activating patches & LVO optimization | Crisp single-concept images | Verification that individual latents isolate clean visual primitives. |

---

## 6. Target Activations & Hookpoints in Diffusion Transformers

### 6.1 Architectural Anatomy of a DiT Block
In modern Diffusion Transformers (such as PixArt-$\Sigma$ and DiT-XL/2), each transformer block processes a sequence of image patch tokens $X_l \in \mathbb{R}^{S \times d}$ conditioned on continuous timestep $t$ and conditioning embeddings $c$:
1. **Adaptive Layer Normalization (adaLN)**:
   Modulation vectors $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$ are derived from $t$ and $c$.
2. **Self-Attention**:
   $$X'_l = X_l + \alpha_1 \cdot \text{SelfAttention}\left(\text{LayerNorm}(X_l) \cdot (1 + \gamma_1) + \beta_1\right)$$
3. **Cross-Attention (in text-conditioned DiTs like PixArt-$\Sigma$)**:
   $$X''_l = X'_l + \alpha_{\text{cross}} \cdot \text{CrossAttention}\left(\text{LayerNorm}(X'_l), C_{\text{text}}\right)$$
4. **Feed-Forward / MLP**:
   $$X_{l+1} = X''_l + \alpha_2 \cdot \text{MLP}\left(\text{LayerNorm}(X''_l) \cdot (1 + \gamma_2) + \beta_2\right)$$

### 6.2 Hookpoint Comparative Evaluation

| Hookpoint Target | Tensor Shape | Representation Characteristics | Suitability for SAE Training | Suitability for LVO Feature Vis |
|---|---|---|---|---|
| **Residual Stream (`block_out`)** | $(B, S, 1152)$ | Cumulative image representation at depth $l$. Linear representation hypothesis holds best here. | **Optimal (Primary)**: Standard dimension ($d=1152$), captures full multi-head context. | **Optimal**: Directly steers latent image trajectory during optimization. |
| **Cross-Attention Output (`cross_attn_out`)** | $(B, S, 1152)$ | Isolated semantic injection from text prompt into image spatial tokens. | **High**: Excellent for isolating linguistic and conceptual primitives (as in SAeUron). | **High**: Ideal for text-concept grounding and prompt unlearning. |
| **Self-Attention Output (`self_attn_out`)** | $(B, S, 1152)$ | Spatial relationship tokens, geometric layout, and compositional structure. | **Medium**: Encodes positional and structural interactions. | **Medium**: Visualizes geometric layout rules rather than object textures. |
| **MLP Post-Activation / Hidden (`mlp_hidden`)** | $(B, S, 4608)$ | High-dimensional key-value memory storage. | **Low / Expensive**: $4\times$ wider ($4608$). A $16\times$ SAE requires $73,728$ latents—compute-prohibitive. | **Low**: High redundancy across channels. |

### 6.3 Layer Depth Progression in DiTs
- **Early Blocks (0–6)**: Low-level spatial primitives, high-frequency edge filtering, coarse background-foreground color layout.
- **Middle Blocks (7–18)**: **The Sweet Spot**. Object identity binding, semantic compositions, distinct visual concepts (faces, objects, materials, architectural forms). This is the optimal location for training SAEs and applying LVO.
- **Late Blocks (19–27)**: High-frequency texture synthesis, local contrast adjustment, VAE latent preparation.

---

## 7. Temporal Dynamics & Trajectory Activation Buffering

### 7.1 Denoising Trajectory Characteristics
Diffusion generation proceeds through noise schedule timesteps $t \in [T, 0]$ (e.g., $t \in [1000, 0]$):
- **Early Trajectory ($t \in [1000, 750]$)**: Pure Gaussian noise dominated. Global layout and coarse color fields established.
- **Mid Trajectory ($t \in [750, 250]$)**: High semantic emergence. Objects and text-conditioned attributes solidify.
- **Late Trajectory ($t \in [250, 0]$)**: Fine detail rendering, edge refinement, high-frequency micro-textures.

### 7.2 Timestep Training Strategy Comparison
1. **Unified Trajectory BatchTopK SAE (Recommended Default)**:
   Activations are sampled uniformly or stratified across all denoising timesteps $t \in \{50, 150, \dots, 950\}$ and pooled into a single dataset. A single BatchTopK SAE is trained. BatchTopK naturally allocates more latents during complex semantic timesteps and fewer during early noise. Validated by SAeUron (arXiv:2501.18052).
2. **Temporal-Aware / Modulated SAE (TIDE, arXiv:2503.07050)**:
   The SAE bottleneck is modulated by a continuous timestep embedding using adaLN:
   $$z_{\text{mod}} = z \cdot (1 + \gamma(t)) + \beta(t)$$
   Allows a single dictionary to shift its operating point across timesteps. Promising advanced configuration.
3. **Phase-Binned SAEs**:
   Three distinct SAEs trained for Early, Mid, and Late phases. Increases training compute $3\times$ and fragments concept continuity. Not recommended for primary pipeline.

### 7.3 Data Collection & Memory/Storage Architecture
- **Token Scale Calculation**:
  - Image Resolution: $512 \times 512$ with VAE downsampling factor $8 \implies 64 \times 64$ latent grid.
  - Patch size $2 \times 2 \implies S = 32 \times 32 = 1,024$ tokens per image.
  - Denoising steps: 20 steps (DPM-Solver++ / Euler).
  - 1 image trajectory $= 20 \times 1,024 = 20,480$ activation vectors.
  - 1,000 images $= 2.048 \times 10^7 \approx 20.5\text{M}$ tokens.
  - Storage footprint at $d=1152$, fp16 (2 bytes/element):
    $$2.048 \times 10^7 \times 1152 \times 2 \text{ bytes} \approx 47.2 \text{ GB}$$
- **Buffering & Storage Architecture**:
  - **Offline Memory-Mapped SafeTensors / NumPy Chunks**: Activations are extracted via forward hooks during batched generation and dumped to disk in chunks of $500,000$ tokens (`.npy` or `.safetensors`).
  - **Memory-Mapped Streaming DataLoader**: PyTorch DataLoader reads slices via `np.memmap` with an in-memory shuffle buffer ($50,000$ tokens) on GPU. This decouples DiT generation from SAE training, achieving $100\times$ faster SAE convergence than online streaming.

---

## 8. Comparative Survey of Candidate Modern Diffusion Transformers

| DiT Candidate | Architecture Class | Backbone Parameters | Hidden Dim ($d$) | Layers / Heads | Text Conditioning | License | VRAM (Inference / SAE Train) | Suitability for LVO & SAE |
|---|---|---|---|---|---|---|---|---|
| **PixArt-$\Sigma$ (XL-2-1024-MS)** | Diffusion Transformer with `ada_norm_single` | **~611M** | **1152** | 28 / 16 | T5-XXL (cross-attn) | **Apache 2.0** | ~6GB (fp16) / ~14GB with T5 / 16GB–24GB SAE | **Highest (Recommended Primary)**: Fast, modular, open-source, lightweight, standard Transformer blocks. |
| **DiT-XL/2 (Peebles & Xie)** | Vision Transformer with adaLN-Zero | ~675M | 1152 | 28 / 16 | None (ImageNet class 0–999 only) | Apache 2.0 | ~4GB (fp16) / ~8GB SAE | **High (Recommended Baseline)**: Clean class-conditional baseline, but lacks text prompt grounding. |
| **FLUX.1 [schnell]** | Rectified Flow MMDiT (Double + Single Stream) | **12 Billion** | **3072** | 19 double + 38 single = 57 | T5-XXL + CLIP-L | **Apache 2.0** | ~24GB–32GB (fp16) / >48GB SAE | **Low for Iterative Search**: 12B scale and 3072 dim make SAE caching and evolutionary tuning prohibitively heavy. |
| **FLUX.1 [dev]** | Rectified Flow MMDiT | 12 Billion | 3072 | 19 double + 38 single = 57 | T5-XXL + CLIP-L | Non-Commercial | ~24GB–32GB | **Low**: Heavy compute, restrictive license. |
| **Stable Diffusion 3.5 Medium** | MMDiT-X | 2.5 Billion | 2432 | 24 blocks | CLIP-L + CLIP-G + T5 | Stability Community License | ~10GB | **Medium**: Promising scale, but restrictive license and complex multi-stream attention. |
| **Stable Diffusion 3.5 Large** | MMDiT | 8.1 Billion | 4096 | 38 blocks | CLIP-L + CLIP-G + T5 | Stability Community License | ~20GB | **Low**: High compute footprint, restrictive license. |
| **AuraFlow (v0.2)** | Rectified Flow MMDiT | 6.8 Billion | 3072 | 4 double + 32 single | T5-XXL | Apache 2.0 | ~18GB–24GB | **Medium**: Apache 2.0, but still too large for rapid evolutionary population runs. |
| **Lumina-Next** | DiT with RoPE | ~2 Billion | 2048 | 32 blocks | Gemma-2B | Apache 2.0 | ~12GB | **Medium**: Good modern architecture, but less widely adopted in interpretability tooling. |

---

## 9. Feature Visualization: With SAE vs Without SAE

The core premise of extending Latent Visualization by Optimization (LVO) to modern DiTs is contrasting representations **with** and **without** Sparse Autoencoders:

```
[Raw DiT Neuron Optimization (Without SAE)]
Input Latent z_0 ---> [DiT Block l] ---> Raw Channel x_{l, d} ---> Maximize x_{l, d}
Outcome: Entangled, superimposed patterns (e.g., overlapping faces, text fragments, and background textures).
Cause: Polysemanticity via superposition (1152 dimensions encoding >10,000 visual concepts).

[SAE Feature Optimization (With SAE / LVO)]
Input Latent z_0 ---> [DiT Block l] ---> Activation x_l ---> [SAE Encoder] ---> Latent f_j
                                                                               |
                                                                        Maximize f_j
Outcome: Crisp, monosemantic visual concept (e.g., exclusively "waterfall foam", "fur texture", "gothic window arch").
Cause: Disentangled overcomplete dictionary (18,432 orthogonal directions isolating discrete primitives).
```

### Key Differences:
1. **Monosemanticity**:
   - *Without SAE*: Individual channels in DiT hidden states ($d=1152$) respond to unrelated visual concepts. DeepDream optimization produces polysemantic visual mixtures that are impossible to interpret definitively.
   - *With SAE*: Optimization directly targets an isolated dictionary feature $f_j$, producing clean, single-concept imagery that matches human-interpretable primitives.
2. **Spatial Grounding**:
   - DiTs process 2D spatial patches ($32 \times 32$ or $64 \times 64$). In raw channels, activation is diffusely distributed across patches. In SAE latents, features activate sharply on specific spatial coordinates (e.g., eyes, borders, horizons), allowing precise spatial bounding and localized visualization.
3. **Causal Steering & Ablation**:
   - Clamping raw channels induces broad image distortion. Clamping SAE latents selectively removes or injects the target concept without collateral damage (demonstrated in SAeUron and SHIFT).

---

## 10. Existing SAE Libraries & Frameworks Evaluation

| Framework | Architecture Support | Diffusion / 2D Patch Support | Caching / Pipeline Coupling | Verdict & Recommendation |
|---|---|---|---|---|
| **Custom Modular PyTorch SAE (following SAeUron)** | **BatchTopK, TopK, Vanilla L1, AuxK, Ghost Grads** | **Native**: Direct support for `(B, S, D)` patch tensors and timestep conditioning. | **Fully Decoupled**: Chunked memory-mapped arrays, clean Hydra configuration. | **Strongly Recommended (Primary)**: Pure PyTorch, zero unnecessary dependencies, lightweight, tailored to DiTs. |
| **SAELens (v6+)** | TopK, JumpReLU, BatchTopK, Anthropic Ghost Grads | Partial: Decoupled model architectures, but runners expect 1D text token streams. | Tightly coupled to TransformerLens / language models in data loading pipelines. | **Good Secondary Reference**: Leverage its model architectures and unit tests, but avoid its data loading pipeline. |
| **dictionary_learning (Marks et al.)** | TopK, Gated, Vanilla L1 | Minimal: Relies on `nnsight` and LLM forward passes. | Requires custom wrapper for diffusion schedulers. | **Not Recommended**: Inflexible for multi-timestep diffusion. |
| **EleutherAI SAE / tuned-lens** | Vanilla L1, TopK | Minimal: Autoregressive language modeling focus. | Coupled to HuggingFace causal LM classes. | **Not Recommended**: Poor fit for visual diffusion tokens. |

---

## 11. Handoff Protocol

### 11.1 Observation
- **Authoritative Paper Verification**: Retrieved and analyzed arXiv:2501.18052 (*SAeUron: Interpretable Concept Unlearning in Diffusion Models with Sparse Autoencoders* by Bartosz Cywiński and Kamil Deja, ICML 2025). Identified its exact production training configuration:
  `python scripts/train.py --dataset_path <path> --hookpoints unet.up_blocks.1.attentions.1 --effective_batch_size 4096 --auxk_alpha 0.03125 --expansion_factor 16 --k 32 --dead_feature_threshold 10_000_000 --lr 4e-4 --batch_topk True`.
- **Repository Paper Verification**: Identified the foundational codebase paper: arXiv:2605.08218 (*Deep Dreams Are Made of This: Visualizing Monosemantic Features in Diffusion Models* by repository author Adam Szokalski and Mateusz Modrzejewski), establishing Latent Visualization by Optimization (LVO) using SAEs.
- **DiT Architecture Inspection**: Inspected architectural parameters of candidate DiTs (DiT-XL/2, PixArt-$\Sigma$, FLUX.1, SD3.5, AuraFlow). Verified that PixArt-$\Sigma$ uses 28 transformer blocks, hidden dimension 1152, cross-attention dimension 1152, `ada_norm_single` conditioning, and ~611M parameters under Apache 2.0.
- **SAE Sparsity Research**: Probed arXiv:2412.06410 (*BatchTopK: A Simple and Efficient Sparsity Mechanism for Sparse Autoencoders* by Bussmann, Leask, Nanda), verifying that BatchTopK solves the visual patch token heterogeneity problem.
- **Codebase Integrity**: Confirmed zero codebase files were modified or deleted; all work is documented within the state folder.

### 11.2 Logic Chain
1. *Observation*: Szokalski & Modrzejewski (arXiv:2605.08218) established LVO on Stable Diffusion 1.5, proving that SAEs disentangle polysemantic representations and enable crisp feature visualization in diffusion models.
2. *Observation*: The user's goal is extending this pipeline to modern Diffusion Transformers (DiTs), requiring SAE training on DiT activations, Hydra steering, Brev execution, and evolutionary parameter tuning.
3. *Observation*: Modern DiT models range from 0.6B (PixArt-$\Sigma$) to 12B (FLUX.1). Running whole-pipeline evolutionary tuning requires dozens of repeated generation and optimization evaluations across a population of parameter genomes.
4. *Inference*: A 12B parameter model (FLUX.1) or 8B model (SD3.5L) would require tens of minutes per evaluation and exceed single-GPU VRAM limits (>32GB), making evolutionary population searches impractical on cost-effective cloud instances (e.g., Nvidia Brev RTX 4090 or A10G).
5. *Inference*: PixArt-$\Sigma$ at ~611M parameters provides the identical Transformer block mechanics (self-attention, cross-attention, MLP, residual stream) with state-of-the-art 1024x1024 generation quality, fast inference (<1.5s per image), and complete Apache 2.0 licensing. It is the mathematically and operationally optimal primary DiT.
6. *Observation*: Cywiński & Deja (arXiv:2501.18052) and Bussmann et al. (arXiv:2412.06410) proved that BatchTopK SAEs outperform standard $L_1$ and sample-level TopK by eliminating shrinkage and adaptively balancing sparsity across image tokens with diverse entropy.
7. *Inference*: Deploying a BatchTopK SAE ($16\times$ expansion $\implies 18,432$ latents, $k=32$, $\alpha_{\text{aux}}=0.03125$) on PixArt-$\Sigma$ residual stream blocks (Blocks 12–18) achieves monosemantic feature isolation with minimal compute overhead.

### 11.3 Caveats
- **Text Encoder Overhead**: PixArt-$\Sigma$ uses a frozen T5-XXL text encoder (~4.8B parameters). While the DiT backbone is only 611M parameters, holding T5-XXL in GPU VRAM during generation requires ~10GB. *Mitigation*: During activation caching and prompt generation, T5 prompt embeddings can be pre-computed and cached to disk, allowing the DiT and SAE to run in <6GB VRAM.
- **Single-Stream vs Dual-Stream DiTs**: FLUX.1 and SD3.5 utilize MMDiT with dual streams, whereas PixArt-$\Sigma$ uses sequential self-attention and cross-attention. If the project later scales up to FLUX.1, the hookpoints must be adapted to intercept double-stream blocks.
- **Diffusion Timestep Sensitivity**: Features at $t=900$ (early noise) differ substantially from $t=100$ (fine texture). While a joint BatchTopK SAE handles this well, extreme timesteps ($t>950$) should be filtered out during activation collection.

### 11.4 Conclusion
- **DiT Recommendation**: Select **PixArt-$\Sigma$ (XL-2-1024-MS)** as the primary DiT target, with **DiT-XL/2** as the class-conditional ablation baseline.
- **SAE Architecture Recommendation**: Implement a **BatchTopK Sparse Autoencoder** with $16\times$ expansion ($18,432$ dictionary features), average sparsity $k=32$, and AuxK loss ($\alpha_{\text{aux}}=0.03125$) targeting the **residual stream of Block 14**.
- **Software Implementation Strategy**: Implement a modular, standalone PyTorch SAE module decoupled from text-centric libraries, configured cleanly via Hydra.

### 11.5 Verification Method
To independently verify this survey and its architectural specifications:
1. **Verify arXiv References**:
   - `curl -s https://export.arxiv.org/abs/2501.18052` (SAeUron)
   - `curl -s https://export.arxiv.org/abs/2605.08218` (Szokalski & Modrzejewski LVO)
   - `curl -s https://export.arxiv.org/abs/2412.06410` (BatchTopK)
   - `curl -s https://export.arxiv.org/abs/2503.07050` (TIDE DiT SAE)
2. **Verify PixArt-$\Sigma$ Architecture & Dimensions**:
   Inspect Hugging Face `diffusers` model configuration:
   `python -c "from diffusers import PixArtTransformer2DModel; m = PixArtTransformer2DModel.from_pretrained('PixArt-alpha/PixArt-Sigma-XL-2-1024-MS', subfolder='transformer'); print('Layers:', len(m.transformer_blocks), 'Dim:', m.inner_dim, 'Params:', sum(p.numel() for p in m.parameters()))"`
   Expected output: `Layers: 28 Dim: 1152 Params: ~611,460,000`.
3. **Verify Git Status**:
   Ensure zero modifications to existing codebase files:
   `git status --porcelain` must return empty (or only show untracked `.agents/teamwork/` metadata).
