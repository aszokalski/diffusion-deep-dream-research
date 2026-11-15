---
name: flux2-layer-discovery
description: Executing the 25-block layer discovery protocol on black-forest-labs/FLUX.2-klein-base-4B to identify semantically optimal hook attachment points for SAE training and DeepDream feature visualization.
---

# FLUX.2 Layer Discovery Protocol & Workflow

## 1. Overview
`black-forest-labs/FLUX.2-klein-base-4B` is a 4.1B parameter Rectified Flow Diffusion Transformer consisting of 25 transformer blocks:
- **Blocks 0 to 4 (5 Double-Stream Blocks)**: Partitioned text (`txt_attn`) and image (`img_attn`) streams with cross-modal attention.
- **Blocks 5 to 24 (20 Single-Stream Blocks)**: Concatenated multimodal sequence `[B, S_txt + S_img, 3072]` with unified attention and MLP feedforward.

This skill guides an agent through attaching hooks across candidate blocks, performing token slicing, executing quantitative probes, and selecting optimal layers for SAE training and DeepDream optimization.

---

## 2. Token Slicing and Hook Attachment Protocol

### 2.1 Hook Points
1. **Double-Stream Blocks (`transformer_blocks.{0..4}`)**:
   - `norm1` / Block Input: Pre-attention residual stream.
   - `attn`: Post-attention projection output before MLP mixing.
   - `img_attn`: Dedicated image attention branch (`(B, S_img, 3072)`).
2. **Single-Stream Blocks (`single_transformer_blocks.{0..19}`)**:
   - `proj_out`: Post-MLP projection before residual addition.
   - Block output: Full residual stream.

### 2.2 Mandatory Token Slicing Rule
In single-stream blocks, representations are unified along the sequence dimension:
$$z = [z_{\text{txt}}; z_{\text{img}}] \in \mathbb{R}^{B \times (S_{\text{txt}} + S_{\text{img}}) \times 3072}$$
When capturing visual representations for SAE training or DeepDream, you **MUST** slice out image tokens:
```python
def extract_visual_tokens(activations: torch.Tensor, txt_seq_len: int = 512) -> torch.Tensor:
    """
    Extracts image patch tokens from unified single-stream block activations.
    Args:
        activations: Tensor of shape (B, S_txt + S_img, D)
        txt_seq_len: Text context length (typically 512 for Qwen3-4B)
    Returns:
        Tensor of shape (B, S_img, D)
    """
    if activations.ndim == 3 and activations.shape[1] > txt_seq_len:
        return activations[:, txt_seq_len:, :]
    return activations
```
*Failure to slice will contaminate visual SAE dictionaries with text-encoder residue.*

---

## 3. Four-Pillar Quantitative Probe Battery

Execute the following four probes across candidate blocks to evaluate suitability:

### Probe 1: Multi-Concept Linear Separability Probe (Semantic Content)
- **Objective**: Measure linearly decodable semantic information.
- **Method**: Extract spatially averaged image activations across stratified classes (objects from MS-COCO, styles from Style50, textures from DTD). Fit a regularized logistic regression probe:
```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

def evaluate_linear_separability(features: np.ndarray, labels: np.ndarray) -> float:
    clf = LogisticRegression(max_iter=1000, C=1.0)
    scores = cross_val_score(clf, features, labels, cv=5, scoring='f1_macro')
    return float(np.mean(scores))
```

### Probe 2: Cross-Modal Centered Kernel Alignment (CKA) (Text Grounding)
- **Objective**: Identify where text conditioning binds most effectively into spatial tokens.
- **Method**: Compute linear CKA between pooled text tokens $H_{\text{text}}$ and image tokens $A_{\text{img}}$:
$$\text{CKA}(K, L) = \frac{\text{HSIC}(K, L)}{\sqrt{\text{HSIC}(K, K) \text{HSIC}(L, L)}}$$
- **Interpretation**: Double-stream blocks exhibit sharp CKA rise; middle single-stream blocks maintain peak alignment; late single-stream blocks exhibit declining CKA as the network focuses on pixel details.

### Probe 3: Intrinsic Dimension & Kurtosis (Dictionary Learnability)
- **Objective**: Ensure the activation manifold has sufficient capacity and super-exponential non-Gaussian tails for sparse dictionary learning.
- **Method**:
```python
def participation_ratio(activations: torch.Tensor) -> float:
    # activations: (N, D)
    cov = torch.cov(activations.T)
    trace_cov = torch.trace(cov)
    trace_cov_sq = torch.trace(cov @ cov)
    pr = (trace_cov ** 2) / (trace_cov_sq + 1e-8)
    return float(pr.item())

def excess_kurtosis(activations: torch.Tensor) -> float:
    mean = activations.mean(dim=0)
    var = activations.var(dim=0)
    fourth_moment = ((activations - mean) ** 4).mean(dim=0)
    kurt = (fourth_moment / (var ** 2 + 1e-8)) - 3.0
    return float(kurt.mean().item())
```

### Probe 4: Causal Steering & Gradient Condition Probe (Steerability)
- **Objective**: Test whether perturbing layer activations modifies generated output smoothly without numerical blowouts.
- **Method**: Inject perturbation $\Delta a = \alpha \cdot u$ at timestep $t = 0.5$. Measure output image LPIPS and CLIP displacement $\Delta \text{CLIP}(I_{\text{steered}}, I_{\text{base}})$.

---

## 4. Recommended Target Attachment Points

| Candidate Layer | Location | Primary Strengths | Recommended Role |
| :--- | :--- | :--- | :--- |
| `transformer_blocks.4` | Final Double Block (Block 5) | Maximum cross-attention text binding; clean image-text partition. | Best for text-to-concept steering and alignment analysis. |
| `single_transformer_blocks.7` | Mid Single Block (Block 12) | Peak linear separability; highest Participation Ratio and kurtosis. | **Primary target for SAE training.** |
| `single_transformer_blocks.11` | Late-Mid Single Block (Block 16) | Optimal balance of semantic abstraction and spatial coherence. | **Primary target for DeepDream optimization.** |

---

## 5. Step-by-Step Discovery Execution Script

```python
# scripts/run_flux2_layer_discovery.py
import torch
from diffusers import Flux2Pipeline
from diffusion_deep_dream_research.utils.torch_utils import extract_visual_tokens

def run_layer_discovery_probe(model_id="black-forest-labs/FLUX.2-klein-base-4B"):
    pipe = Flux2Pipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
    
    candidate_layers = [
        "transformer_blocks.4",
        "single_transformer_blocks.7",
        "single_transformer_blocks.11",
    ]
    
    results = {}
    for layer_name in candidate_layers:
        print(f"Probing layer: {layer_name}...")
        # 1. Attach capture hook
        # 2. Run test prompts with fixed seed
        # 3. Slice visual tokens if single-stream block
        # 4. Compute Participation Ratio, CKA, and Separability
    return results
```

---

## 6. Verification & Troubleshooting
- **VRAM Out of Memory**: If probing 25 blocks simultaneously causes OOM, evaluate blocks sequentially or in batches of 5 with `torch.cuda.empty_cache()`.
- **RoPE Offset Errors**: Do not alter positional ID tensors (`img_ids`, `txt_ids`) passed to the transformer; RoPE coordinates must remain aligned with sequence indices.
