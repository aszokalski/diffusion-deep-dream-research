---
name: evolutionary-pipeline-tuning
description: Setting up and running whole-pipeline evolutionary parameter tuning across prior steering and DeepDream optimization using NSGA-II and the Tiered Gated Agentic Interpretability Evaluator.
---

# Whole-Pipeline Evolutionary Tuning & Evaluator Workflow

## 1. Overview
In the foundational paper (arXiv:2605.08218), visualization parameters were tuned sequentially stage-by-stage (steering scale $\rightarrow$ lr $\rightarrow$ jitter $\rightarrow$ TV penalty). However, the parameters of Phase 1 (`s04_prior`) and Phase 2 (`s05_deep_dream`) exhibit severe **epistasis (non-linear coupling)**:
- High learning rate ($\text{lr} \approx 0.1$) causes grid artifacts unless paired with elevated Total Variation ($\lambda_{\text{TV}} \ge 1.0$) and wider gradient smoothing ($\sigma_{\text{start}} \ge 1.5$).
- Aggressive prior steering ($\alpha \approx 800$) yields fast semantic emergence, needing very few DeepDream steps ($N = 30$) and low lr ($0.01$). Subtle steering ($\alpha \approx 150$) requires $N = 250$ steps and high lr ($0.08$) to sculpt concepts from noise.

This skill guides an agent through setting up joint whole-pipeline evolutionary optimization using **NSGA-II** guided by the **Tiered Gated Agentic Evaluator**.

---

## 2. Whole-Pipeline Genome Specification

The evolutionary genome $\vec{\theta}$ spans both stages simultaneously:

```python
from dataclasses import dataclass
from typing import Literal

@dataclass
class WholePipelineGenome:
    # --- Phase 1: s04_prior Parameters ---
    steer_strength_scale_sae: float = 500.0   # [50.0, 2500.0] (log-uniform)
    steer_timesteps_mode: str = "active_timesteps" # ["active_timesteps", "peak_timesteps", "all_timesteps"]
    prior_guidance_scale: float = 7.5         # [1.0, 15.0]
    prior_num_inference_steps: int = 28       # [15, 50]

    # --- Phase 2: s05_deep_dream Optimization ---
    learning_rate: float = 0.05               # [1e-3, 0.5] (log-uniform)
    num_steps: int = 100                      # [25, 300]
    
    # --- Phase 2: Spatial Robustness Augmentation ---
    jitter_max: int = 2                       # [0, 8]
    rotate_max: float = 5.0                   # [0.0, 15.0]
    scale_max: float = 1.10                   # [1.00, 1.25]

    # --- Phase 2: Gradient Post-Processing ---
    use_gradient_spectral_filtering: bool = True
    gradient_smoothing_sigma_start: float = 0.5   # [0.0, 2.5]
    gradient_smoothing_sigma_end: float = 0.0     # [0.0, 0.5]
    gradient_smoothing_kernel_size: int = 9       # Fixed odd integer

    # --- Phase 2: Latent Regularisation Penalties ---
    total_variation_penalty_weight: float = 0.5   # [0.0, 2.5]
    range_penalty_weight: float = 0.5             # [0.0, 2.0]
    range_penalty_threshold: float = 2.5          # [1.5, 3.5]
    moment_penalty_weight: float = 0.5            # [0.0, 2.0]
```

---

## 3. Tiered Gated Agentic Interpretability Evaluator

Evaluating a candidate individual across multiple seeds $\{I_1, I_2, \dots, I_K\}$ requires balancing evaluation quality against compute and API latency:

```
                  Batch of K Images for Target Feature
                                   │
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │  TIER 1: Physical Spectral & Smoothness Filter      │
        │  - 2D FFT Radial Power Spectrum Roll-off (1/f^α)    │
        │  - High-Frequency Energy Ratio (R_HF)               │
        │  - Total Variation / L2 Ratio                       │
        └──────────────────────────┬──────────────────────────┘
                                   │
                  Passes Filter?   │
                  (R_HF < 0.25)    ├──────── NO ────────► Reject Candidate
                                   │                      s = s_spectral * 0.15 (3ms)
                                  YES
                                   │
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │  TIER 2: Self-Supervised Semantic Clustering        │
        │  - DINOv2 ViT-L/14 CLS & Patch Embedding Cosine     │
        │  - Mean Off-Diagonal Pairwise Cosine Matrix         │
        └──────────────────────────┬──────────────────────────┘
                                   │
                  Top 35% Candidates?
                  (S_DINO > 0.65)  ├──────── NO ────────► Score = 0.3*s_spec + 0.7*S_DINO
                                   │                      (25ms)
                                  YES
                                   │
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │  TIER 3: Multi-Rubric Agentic VLM Judge             │
        │  - VLM evaluates: Clarity, Recognizability,         │
        │    Artifact Absence, Monosemantic Coherence         │
        └──────────────────────────┬──────────────────────────┘
                                   │
                                   ▼
                      Final Composite Fitness Score
                      s = 0.15*s_spec + 0.25*S_DINO + 0.60*s_vlm
```

### Python Evaluator Protocol
```python
from dataclasses import dataclass
from typing import Sequence, Protocol
from PIL import Image
import torch

@dataclass
class InterpretabilityResult:
    score: float
    spectral_score: float = 0.0
    dinov2_score: float = 0.0
    vlm_score: float = 0.0
    identified_concept: str = ""

class InterpretabilityEvaluator(Protocol):
    def evaluate(self, images: Sequence[Image.Image] | torch.Tensor, feature_id: int | str) -> InterpretabilityResult:
        ...
```

---

## 4. Multi-Objective NSGA-II Optimization

Using `pymoo`, optimize three competing objectives simultaneously:
1. **$f_1$ (Maximize)**: Interpretability Score $\Phi(\mathcal{I}) \in [0.0, 1.0]$.
2. **$f_2$ (Minimize)**: Compute Cost / Number of Steps $N$.
3. **$f_3$ (Maximize)**: Cross-Seed Diversity (preventing collapse into identical patterns across different initial seeds).

```python
# scripts/run_evolutionary_tuning.py
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

class DeepDreamPipelineOptimizationProblem(ElementwiseProblem):
    def __init__(self, target_feature_id, evaluator):
        super().__init__(n_var=12, n_obj=3, n_constr=0, xl=..., xu=...)
        self.feature_id = target_feature_id
        self.evaluator = evaluator

    def _evaluate(self, x, out, *args, **kwargs):
        # 1. Decode genome vector x into WholePipelineGenome
        # 2. Run s04_prior and s05_deep_dream for target feature
        # 3. Evaluate generated images with Tiered Evaluator
        result = self.evaluator.evaluate(generated_images, self.feature_id)
        
        # NSGA-II minimizes all objectives by convention:
        out["F"] = [
            -result.score,                      # Maximize interpretability
            x[1],                               # Minimize num_steps
            -result.diagnostics.dinov2_coherence# Maximize semantic coherence
        ]

# Run NSGA-II with population 24 for 30 generations
algorithm = NSGA2(pop_size=24)
res = minimize(problem, algorithm, ('n_gen', 30), seed=42, verbose=True)
```

---

## 5. Step-by-Step Tuning Workflow

### Step 1: Benchmark Baseline Stage-by-Stage Configuration
```bash
python main.py stage=deep_dream infrastructure=local \
  stages.deep_dream.channels="[42]" stages.deep_dream.num_steps=100
```

### Step 2: Launch Evolutionary Multi-Objective Campaign
```bash
python main.py stage=evolutionary_tuning infrastructure=brev --multirun \
  stages.evolution.target_features="[42, 105, 312]" \
  stages.evolution.population_size=24 \
  stages.evolution.generations=30 \
  stages.evolution.evaluator_tier=3
```

### Step 3: Inspect the Pareto Frontier
Extract the non-dominated Pareto set of hyperparameter configurations:
```python
# Analyze Pareto optimal genomes
for individual in res.opt:
    print(f"Interpretability: {-individual.F[0]:.3f} | Steps: {individual.F[1]} | Genome: {individual.X}")
```
Select the "elbow" solution providing high interpretability ($\Phi > 0.80$) at minimal optimization steps ($N < 60$).
