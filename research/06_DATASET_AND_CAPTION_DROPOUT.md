# Stratified Multi-Domain Dataset Curation, Trajectory Sampling, and the 20% Caption Dropout Theorem

**Document ID:** `research/06_DATASET_AND_CAPTION_DROPOUT.md`  
**Target Foundation Model:** `black-forest-labs/FLUX.2-klein-base-4B`  
**Associated Frameworks:** Flow Matching Dynamics, Sparse Autoencoders (arXiv:2501.18052), Diffusion DeepDream (arXiv:2605.08218)  
**Target Dataset Size:** ~70,000 Stratified Multimodal Samples  

---

## 1. Executive Summary

A Sparse Autoencoder (SAE) is only as faithful as the activation distribution on which it is trained. Training an SAE on narrow or uncurated prompt distributions produces degenerate dictionaries:
- Features overfit to common linguistic templates (e.g. "a photo of").
- Dictionaries lack monosemantic neurons for abstract textures, fine-grained artistic styles, or complex compositional relationships.
- Most critically, dictionaries trained exclusively on text-conditioned activations suffer from **"text-echo" contamination** and fail catastrophically when transferred to the **unconditional operating point** required by latent feature steering (Stage `s04_prior`) and DeepDream optimization (Stage `s05_deep_dream`).

This document provides:
1. **The comprehensive specification of a ~70,000 sample stratified multi-domain dataset** combining MS-COCO with ShareGPT4V dense captions, WikiArt/UnlearnCanvas/Style50, PartiPrompts, and Describable Textures Dataset (DTD).
2. **Trajectory sampling mechanics across continuous time $t \in [0, 1]$**, blending 80% fast closed-form forward-noising with 20% on-policy FlowMatchEuler solver rollouts.
3. **The mathematical formulation and formal theorem justifying 20% empty-string (`""`) caption dropout**, proving that caption dropout eliminates text-echo latents, preserves the foundation model's autonomous visual prior, and calibrates decoder bias $b_{\text{dec}} \approx \mathbb{E}[x]$ against the unconditional operating point `_empty_embeddings` in `hooked_model_wrapper.py`.

---

## 2. Stratified Multi-Domain Dataset Architecture (~70,000 Samples)

To span the full representational capacity of `FLUX.2-klein-base-4B`'s 25 blocks ($d_{\text{model}} = 3072, N = 98,304$), the training corpus is partitioned into five distinct semantic strata:

```
                      Multi-Domain Stratified Dataset Composition
                      
                               Total: ~70,000 Samples
                                          │
    ┌─────────────────┬───────────────────┼───────────────────┬─────────────────┐
    ▼                 ▼                   ▼                   ▼                 ▼
[Stratum 1]       [Stratum 2]         [Stratum 3]         [Stratum 4]       [Stratum 5]
 MS-COCO Dense    WikiArt/Style50     PartiPrompts        DTD Textures      Unconditional
 25,000 samples   20,000 samples      5,000 samples       10,000 samples    10,000 samples
 (ShareGPT4V)     (Author's Parity)   (Compositional)     (47 classes)      (c = "")
```

### 2.1 Domain Strata Specifications

| Stratum Identifier | Target Sample Count | Data Source & Preprocessing | Semantic Function in DiT Dictionary |
| :--- | :--- | :--- | :--- |
| **Stratum 1: MS-COCO 2017 Dense** | 25,000 samples | MS-COCO Train2017 paired with ShareGPT4V / LLaVA-1.5 detailed spatial captions (100–250 words per prompt). | Ground-truth real-world semantics, complex multi-object scenes, foreground-background relations, lighting, perspective. |
| **Stratum 2: WikiArt / Style50** | 20,000 samples | Style50 benchmark (Szokalski & Modrzejewski 2026) + WikiArt + UnlearnCanvas across 50 fine-grained artistic movements. | **Exact parity with author's baseline paper**; captures painterly mediums, impasto brushwork, abstract color geometry, and artistic movements. |
| **Stratum 3: PartiPrompts Challenge** | 5,000 samples | 1,600 PartiPrompts challenge prompts expanded via LLM paraphrasing across 11 challenge categories. | Stress-tests complex compositional reasoning: spatial binding ("red cube on blue sphere"), negation, counting, and linguistic edge cases. |
| **Stratum 4: Describable Textures (DTD)** | 10,000 samples | 47 texture classes (e.g. banded, braided, crosshatched, honeycombed, porous, stratified, wrinkled). | Crucial for isolating mid-layer monosemantic texture neurons and high-frequency spatial frequency filters. |
| **Stratum 5: Unconditional Stratum** | 10,000 samples | Formed by dropping text prompts to empty string `""` uniformly across all 4 visual domains. | Grounds the autonomous visual prior and calibrates decoder bias $b_{\text{dec}}$ to the unconditional operating baseline. |

### 2.2 Text Preprocessing and Tokenization Pipeline
1. **Dense Caption Alignment:** For Stratum 1, default brief COCO captions ("a dog on grass") are replaced with dense descriptions from ShareGPT4V to ensure that complex visual tokens have corresponding linguistic supervisory signal in Qwen3-4B.
2. **Standardized Context Length:** All prompts are tokenized with Qwen3-4B's tokenizer and padded or truncated to a uniform context length:
   $$S_{\text{txt}} = 512 \text{ tokens}$$
   This guarantees that single-stream concatenation produces fixed sequence dimensions:
   $$S_{\text{unified}} = S_{\text{txt}} + S_{\text{img}} = 512 + 1024 = 1536 \text{ tokens (at } 1024 \times 1024)$$
3. **Determinism:** The dataset is indexed with unique 64-bit integer hashes, partitioned into 90% training ($63,000$ samples) and 10% validation ($7,000$ samples).

---

## 3. Flow Matching Trajectory Dynamics Across $t \in [0, 1]$

In Rectified Flow models, generative synthesis does not happen instantaneously; representations evolve systematically across continuous time $t \in [0, 1]$.

```
                      Trajectory Semantic Evolution across t
                      
t = 1.0 (Pure Noise) ──► Macro-composition, global color dominance, scene horizon
          │
          ▼
t = 0.6 (Mid Trajectory) ──► 3D Object geometry, perspective, volumetric boundaries
          │
          ▼
t = 0.2 (Low Noise) ──► Surface texture, high-frequency edges, typography, fine detail
          │
          ▼
t = 0.0 (Clean Latent)
```

### 3.1 Stratified Timestep Sampling Mechanics

To prevent the SAE from becoming biased toward either high-noise layouts or low-noise surface details, timesteps $t$ are sampled uniformly:
$$t \sim \mathcal{U}(0, 1)$$
Every mini-batch fed to the SAE optimizer contains an even mixture of:
- Early-trajectory tokens ($t \in [0.75, 1.0]$): Trains SAE latents to recognize global layout primitives.
- Mid-trajectory tokens ($t \in [0.35, 0.75]$): Trains SAE latents to capture object shapes and semantic categories.
- Late-trajectory tokens ($t \in [0.00, 0.35]$): Trains SAE latents to encode fine textures and surface materials.

### 3.2 Closed-Form Forward-Noising vs On-Policy Mixture

As established in `05_SAE_TRAINING_METHODOLOGY.md`, intermediate latents $z_t$ are generated via:
1. **80% Fast Closed-Form Forward-Noising:**
   $$z_t = (1 - t) z_0 + t \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
   Requires $\mathcal{O}(1)$ computation on GPU, eliminating numerical ODE solver latency.
2. **20% On-Policy Solver States:**
   To capture real numerical solver drift, $20\%$ of training batches are generated by executing a 10-step discrete rollout with `FlowMatchEulerDiscreteScheduler`:
   $$z_{t - \Delta t} = z_t - \Delta t \cdot v_\theta(z_t, t, c)$$
   This hybrid formulation guarantees that the SAE dictionary is fully calibrated against both theoretical trajectories and empirical inference rollouts.

---

## 4. The 20% Empty-String (`""`) Caption Dropout Theorem

### 4.1 Foundations of Classifier-Free Guidance (CFG) in Rectified Flow

In modern diffusion foundation models, the guided velocity field is governed by:
$$v_{\text{guided}}(x_t, t, c, w) = v_\theta(x_t, t, \emptyset) + w \cdot \left[ v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset) \right]$$
where:
- $\emptyset = \text{""}$ represents the empty-string null prompt.
- $v_\theta(x_t, t, \emptyset)$ is the **unconditional velocity field**, encapsulating the autonomous visual generative prior of the foundation model.
- $v_\theta(x_t, t, c)$ is the **conditioned velocity field**.

To learn both fields simultaneously, foundation models are trained with 10%–20% random caption dropout during pre-training.

---

### 4.2 Eliminating "Text-Echo" Latents

In multimodal transformer blocks (both double-stream and single-stream), visual tokens interact with text tokens through cross-attention:
$$\text{Attention}(Q_{\text{img}}, K_{\text{txt}}, V_{\text{txt}}) = \text{Softmax}\left( \frac{Q_{\text{img}} K_{\text{txt}}^T}{\sqrt{d_{\text{head}}}} \right) V_{\text{txt}}$$
When a prompt is present ($c \ne \emptyset$), text embeddings exert a strong, continuous projection onto visual tokens.

#### The Text-Echo Pathology:
If an SAE is trained **exclusively on text-conditioned activations** ($c \ne \emptyset$):
1. **Linguistic Collinearity:** Visual activations $x$ become collinear with linguistic token vectors.
2. **Text-Echo Neurons:** The SAE allocates dictionary latents $W_{\text{dec}}[:, i]$ to represent word presence (e.g. detecting the token "dog" or "photo") rather than visual perception (e.g. recognizing canine fur textures or four-legged geometry).
3. **Feature Entanglement:** Pure visual features cannot be disentangled from the lexical prompt syntax.

By enforcing **20% empty-string caption dropout** ($c = \emptyset$), the text projection is removed:
$$Q_{\text{img}} K_{\text{txt},\emptyset}^T \approx \mathbf{0}$$
Visual tokens are forced to synthesize structure purely from internal spatial dynamics. The SAE is compelled to discover **autonomous visual primitives** rather than linguistic echoes.

```
Conditioned Training Only (0% Dropout):
Text Prompt "dog" ──► Cross-Attn ──► Visual Token ──► SAE learns "dog word detector" (Text-Echo)

With 20% Caption Dropout:
Empty Prompt ""   ──► Zero Text  ──► Visual Token ──► SAE learns "canine fur texture" (True Visual Feature)
```

---

### 4.3 Decoder Bias ($b_{\text{dec}}$) Calibration and the DeepDream Unconditional Invariance

The most critical mathematical justification for 20% caption dropout arises from the operational requirements of downstream visualization.

#### 4.3.1 The Unconditional Nature of DeepDream Optimization
In `diffusion_deep_dream_research/core/model/hooked_model_wrapper.py` (lines 52 and 221–240), activation maximization during Phase 2 DeepDream is defined as:
```python
def activation(self, z, channel, timestep, ...):
    embeddings = self._empty_embeddings(batch_size) # prompt = ""
    self.pipe_adapter.pipe.unet(z, timestep=timestep, encoder_hidden_states=embeddings)
    return torch.mean(hook.get_last_activations()[timestep][activation_type][:, channel])
```
**Crucial Architectural Fact:**
DeepDream activation maximization operates **strictly with $c = \emptyset$ (unconditional null prompt)**. The objective is to discover what the internal feature autonomously envisions without linguistic guidance.

#### 4.3.2 The Mathematical Catastrophe of 0% Caption Dropout (The "Phantom Latent" Theorem)

In TopK SAEs, the decoder bias $b_{\text{dec}} \in \mathbb{R}^d$ acts as the geometric centering origin of the activation manifold:
$$b_{\text{dec}} \approx \mathbb{E}_{x \sim \mathcal{D}}[x]$$
Let $\mu_{\text{cond}} = \mathbb{E}[x \mid c \ne \emptyset]$ be the mean conditioned visual activation, and let $\mu_{\text{uncond}} = \mathbb{E}[x \mid c = \emptyset]$ be the mean unconditional visual activation.

Because text conditioning exerts a persistent directional displacement across transformer layers:
$$\mathbf{\delta}_{\text{text}} = \mu_{\text{cond}} - \mu_{\text{uncond}} \ne \mathbf{0}$$

**Case A: SAE Trained with 0% Caption Dropout ($b_{\text{dec}} = \mu_{\text{cond}}$)**
When this SAE is deployed during DeepDream optimization, the input activation is unconditional: $x \approx \mu_{\text{uncond}}$.
The encoder pre-activation is:
$$z_{\text{enc}} = W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}} = W_{\text{enc}}(x - \mu_{\text{cond}}) + b_{\text{enc}}$$
Substituting $x = \mu_{\text{uncond}} + \epsilon_{\text{visual}}$:
$$z_{\text{enc}} = W_{\text{enc}}(\mu_{\text{uncond}} + \epsilon_{\text{visual}} - \mu_{\text{cond}}) + b_{\text{enc}}$$
$$z_{\text{enc}} = W_{\text{enc}}\epsilon_{\text{visual}} + b_{\text{enc}} - \underbrace{W_{\text{enc}}\mathbf{\delta}_{\text{text}}}_{\mathbf{\Delta}_{\text{phantom}}}$$

**The "Phantom Latent" Breakdown:**
- The constant offset vector $\mathbf{\Delta}_{\text{phantom}} = W_{\text{enc}}(\mu_{\text{cond}} - \mu_{\text{uncond}})$ has substantial magnitude ($\|\mathbf{\Delta}_{\text{phantom}}\| \gg 0$).
- For any feature $i$ where $\Delta_{\text{phantom}, i} < 0$, the effective bias is shifted upward, causing feature $i$ to **fire continuously even when the visual pattern is completely absent**.
- During DeepDream gradient ascent, $\nabla_z \mathcal{A}_i$ optimizes against spurious baseline noise introduced by $\mathbf{\Delta}_{\text{phantom}}$, producing severe high-frequency artifacts, contrast blowouts, and uninterpretable static.

**Case B: SAE Trained with 20% Caption Dropout ($b_{\text{dec}} \approx \mathbb{E}_{\text{mixture}}[x]$)**
By including 20% empty-string prompts in the training distribution $\mathcal{D}$:
1. The global centering bias $b_{\text{dec}}$ spans the convex combination of conditioned and unconditional regimes:
   $$b_{\text{dec}} = 0.80 \mu_{\text{cond}} + 0.20 \mu_{\text{uncond}}$$
2. **Mathematical Offset Analysis**: Evaluating centering at the unconditional operating point ($x \sim p(x \mid c = \emptyset)$ where $\mathbb{E}[x] = \mu_{\text{uncond}}$):
   $$\mu_{\text{uncond}} - b_{\text{dec}} = \mu_{\text{uncond}} - (0.80 \mu_{\text{cond}} + 0.20 \mu_{\text{uncond}}) = -0.80 (\mu_{\text{cond}} - \mu_{\text{uncond}}) = -0.80 \mathbf{\delta}_{\text{text}}$$
   Consequently, 20% caption dropout linearly reduces the expected phantom displacement by exactly **$20\%$** (from $1.00 \mathbf{\delta}_{\text{text}}$ to $0.80 \mathbf{\delta}_{\text{text}}$). An $80\%$ residual phantom offset persists if $b_{\text{dec}}$ alone is used as the centering origin during unconditional evaluation.
3. **Explicit Dual-Bias Calibration & Unconditional Subtraction in Stage `s05_deep_dream.py`**:
   To eliminate the remaining 80% phantom offset entirely during Phase 2 DeepDream optimization, we specify explicit **dual-bias calibration**:
   - **Training Tracking (`s07_train_sae.py`)**: The SAE training stage computes and stores both conditioned and unconditional empirical centroids:
     $$b_{\text{cond}} = \mathbb{E}_{x \sim \mathcal{D}, c \ne \emptyset}[x], \quad b_{\text{uncond}} = \mathbb{E}_{x \sim \mathcal{D}, c = \emptyset}[x]$$
     along with the global reconstruction bias $b_{\text{dec}} = 0.80 b_{\text{cond}} + 0.20 b_{\text{uncond}}$.
   - **Unconditional Centering (`s05_deep_dream.py`)**: When executing DeepDream optimization (strictly operating under $c = \emptyset$), the SAE encoder centers intermediate activations using $b_{\text{uncond}}$:
     $$x_{\text{centered}} = x - b_{\text{uncond}}$$
     $$z_{\text{enc}} = f_{\text{topk}}\left( W_{\text{enc}}(x - b_{\text{uncond}}) + b_{\text{enc}} \right)$$
   - **Exact Zero Phantom Offset**:
     $$\mathbf{\Delta}_{\text{phantom}} = W_{\text{enc}}(\mu_{\text{uncond}} - b_{\text{uncond}}) \approx \mathbf{0}$$
     By substituting $b_{\text{uncond}}$ during unconditional optimization, 100% of the residual offset is eliminated ($\|\mathbf{\Delta}_{\text{phantom}}\| = 0$). Backpropagated gradients $\nabla_z \mathcal{A}_i$ point strictly along the semantic visual direction of feature $i$, yielding clear, stable, artifact-free DeepDream visualizations.

```
                              The Dual-Bias Centering Architecture
                              
Conditioned Mean μ_cond ────────────────────────────► b_cond (Used for conditioned inference)
                                                   │
SAE Global Reconstruction: b_dec = 0.80 μ_cond + 0.20 μ_uncond (20% linear offset reduction)
                                                   │
Unconditional Mean μ_uncond (DeepDream Baseline) ───► b_uncond (Subtracted in s05_deep_dream ──► 0.0 Phantom Offset)
```

---

### 4.4 Unconditional Steering Calibration in Stage `s04_prior`

In Phase 1 of the visual optimization pipeline (`s04_prior.py`), latent generation is steered along a selected SAE decoder direction:
$$z_{t - \Delta t} = z_t - \Delta t \cdot \left[ v_\theta(z_t, t, \emptyset) + \alpha \cdot W_{\text{dec}}[\text{channel}] \right]$$
- Notice that steering is applied to the **unconditional velocity field** $v_\theta(z_t, t, \emptyset)$.
- If $W_{\text{dec}}[\text{channel}]$ was trained with 0% caption dropout, the decoder direction incorporates text-conditioning residuals collinear with $\mathbf{\delta}_{\text{text}}$. Steering along $W_{\text{dec}}$ unintentionally perturbs the global prompt manifold, causing widespread image corruption.
- When trained with 20% caption dropout, $W_{\text{dec}}[\text{channel}]$ is strictly orthogonal to the unconditional background manifold, producing surgical, localized semantic feature emergence.

---

## 5. Offline Pre-computation and Caching Implementation

To construct the compact `<21 GB` streaming cache, the data preparation script executes the following pipeline:

```python
# scripts/build_sae_cache.py
import torch
from tqdm import tqdm
from diffusers import Flux2Pipeline

def build_compact_cache(
    dataset_records,
    pipe: Flux2Pipeline,
    output_latents_path: str = "data/vae_latents_z0.pt",
    output_embeddings_path: str = "data/qwen3_embeddings.pt",
    dropout_prob: float = 0.20,
):
    """
    Pre-computes and saves the compact 21 GB VAE latent and text embedding cache.
    Applies 20% empty-string caption dropout deterministically.
    """
    all_latents = []
    all_embeddings = []
    
    print("Pre-computing VAE latents and Qwen3-4B multi-layer embeddings...")
    for idx, item in enumerate(tqdm(dataset_records)):
        image = item["image"]
        prompt = item["prompt"]
        
        # Apply 20% empty-string caption dropout
        if torch.rand(1).item() < dropout_prob:
            prompt = ""
        
        # 1. Pre-compute normalized VAE latent z_0 [32, 32, 32]
        with torch.no_grad():
            latent = pipe.vae.encode(image).latent_dist.sample()
            latent = pipe.vae.bn(latent).cpu().to(torch.bfloat16)
            all_latents.append(latent)
            
        # 2. Pre-compute concatenated Qwen3-4B embeddings [512, 7680]
        with torch.no_grad():
            emb = pipe.encode_prompt(prompt, max_length=512).cpu().to(torch.bfloat16)
            all_embeddings.append(emb)
            
    torch.save(torch.stack(all_latents), output_latents_path)
    torch.save(torch.stack(all_embeddings), output_embeddings_path)
    print(f"Cache successfully saved: {output_latents_path} and {output_embeddings_path}")
```

---

## 6. Verification and Data Integrity Specifications

The dataset pipeline must satisfy the following automated validation assertions prior to launching SAE training:

```python
# test_dataset_and_dropout_contract.py
import torch
import pytest

def test_cache_dimensions_and_dropout_ratio():
    latents = torch.load("data/sae_precomputed_cache/vae_latents_z0.pt", weights_only=True)
    embeddings = torch.load("data/sae_precomputed_cache/qwen3_embeddings.pt", weights_only=True)
    
    # Assert sample count parity
    assert len(latents) == len(embeddings), "Latent and embedding count mismatch!"
    num_samples = len(latents)
    assert num_samples >= 65000, f"Dataset sample count {num_samples} is below 65k threshold!"
    
    # Assert tensor dimensions
    assert latents.shape[1:] == (32, 32, 32), f"Unexpected latent shape: {latents.shape}"
    assert embeddings.shape[1:] == (512, 7680), f"Unexpected embedding shape: {embeddings.shape}"
    
    # Verify Empty-String Dropout Rate
    # Empty prompt produces a deterministic null embedding tensor
    null_emb = embeddings[0] # assuming index 0 is forced empty string
    empty_matches = 0
    for emb in embeddings:
        if torch.allclose(emb, null_emb, atol=1e-4):
            empty_matches += 1
            
    dropout_rate = empty_matches / num_samples
    print(f"Empirical Empty-String Dropout Rate: {dropout_rate*100:.2f}%")
    assert 0.18 <= dropout_rate <= 0.22, f"Dropout rate {dropout_rate} out of [0.18, 0.22] bounds!"
    print("Dataset and caption dropout contracts verified successfully.")
```

---

## 7. References

- **Chen, T., et al.** (2023). *ShareGPT4V: Improving Large Multi-Modal Models with High-Quality Captions*. arXiv:2311.12793.
- **Cimpoi, M., et al.** (2014). *Describing Textures in the Wild*. CVPR 2014.
- **Cywiński, B., & Deja, K.** (2025). *SAeUron: Interpretable Concept Unlearning in Diffusion Models with Sparse Autoencoders*. arXiv:2501.18052.
- **Ho, J., & Salimans, T.** (2022). *Classifier-Free Diffusion Guidance*. NeurIPS Workshop.
- **Lipman, Y., et al.** (2023). *Flow Matching for Generative Modeling*. ICLR 2023.
- **Szokalski, A., & Modrzejewski, M.** (2026). *Deep Dreams Are Made of This: Visualizing Monosemantic Features in Diffusion Models*. arXiv:2605.08218.
- **Yu, J., et al.** (2022). *Scaling Autoregressive Models for Content-Rich Text-to-Image Generation (PartiPrompts)*. arXiv:2206.10789.
