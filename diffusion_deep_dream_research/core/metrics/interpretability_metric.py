"""Tiered Gated Agentic Interpretability Metric implementations.

Implements the 3-tier gated evaluation architecture specified in
``research/10_AGENTIC_INTERPRETABILITY_METRIC.md``:

- Tier 1: Fast physical spectral (2D FFT high-frequency energy ratio) & total variation filter.
- Tier 2: Self-supervised cross-seed semantic coherence via DINOv2 ViT-L/14 CLS embeddings.
- Tier 3: Multi-rubric Vision-Language Model (VLM) judge over a horizontal seed montage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import re
from typing import Any, Optional, Protocol, Self, runtime_checkable

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

__all__ = [
    "BaseInterpretabilityMetric",
    "EvaluatorDiagnostics",
    "InterpretabilityEvaluator",
    "InterpretabilityResult",
    "METRIC_REGISTRY",
    "MockInterpretabilityEvaluator",
    "SpectralInterpretabilityMetric",
    "TieredGatedInterpretabilityEvaluator",
    "build_interpretability_evaluator",
    "list_interpretability_metrics",
    "register_interpretability_metric",
]

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TIERED_ONLY_KWARGS = frozenset(
    {
        "vlm_client",
        "vlm_model",
        "device",
        "tier1_hf_threshold",
        "tier1_tv_threshold",
        "tier1_min_spectral_score",
        "tier2_coherence_threshold",
        "max_tier",
        "dinov2_loader",
        "vlm_judge_fn",
    }
)


def _clamp01(value: float) -> float:
    """Clamps a scalar float into ``[0.0, 1.0]``, replacing non-finite values with ``0.0``."""
    if not math.isfinite(value):
        return 0.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _normalize_images_to_tensor(
    images: Sequence[Image.Image] | torch.Tensor,
) -> torch.Tensor:
    """Normalizes PIL images or a tensor batch into float32 ``(K, 3, H, W)`` in ``[0.0, 1.0]``."""
    if isinstance(images, torch.Tensor):
        tensor = images.detach()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4:
            raise ValueError(
                "Expected image tensor of shape (K, C, H, W) or (C, H, W), "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.shape[0] == 0:
            raise ValueError("images tensor must contain at least one image (K >= 1).")

        channels = tensor.shape[1]
        if channels == 1:
            tensor = tensor.repeat(1, 3, 1, 1)
        elif channels == 4:
            tensor = tensor[:, :3, :, :]
        elif channels != 3:
            raise ValueError(
                f"Expected 1, 3, or 4 channels in image tensor, got {channels} channels."
            )

        is_uint8 = tensor.dtype == torch.uint8
        tensor = tensor.float()
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=0.0)

        if is_uint8:
            tensor = tensor / 255.0
        else:
            t_min = float(tensor.min().item())
            t_max = float(tensor.max().item())
            if t_max > 1.0 + 1e-3:
                if t_min >= 0.0 and t_max <= 255.0 + 1e-3:
                    tensor = tensor / 255.0
                else:
                    span = t_max - t_min
                    tensor = (tensor - t_min) / (span + 1e-8)
            elif t_min < -1e-3:
                if t_min >= -1.0 - 1e-3 and t_max <= 1.0 + 1e-3:
                    tensor = (tensor + 1.0) * 0.5
                else:
                    span = t_max - t_min
                    tensor = (tensor - t_min) / (span + 1e-8)

        return tensor.clamp(0.0, 1.0).contiguous()

    pil_list = list(images)
    if len(pil_list) == 0:
        raise ValueError("images sequence must contain at least one PIL Image.")

    rgb_images: list[Image.Image] = []
    target_size: Optional[tuple[int, int]] = None
    for img in pil_list:
        if not isinstance(img, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image elements, got {type(img).__name__}.")
        rgb = img.convert("RGB")
        if target_size is None:
            target_size = rgb.size
        elif rgb.size != target_size:
            rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
        rgb_images.append(rgb)

    tensors = [
        torch.from_numpy(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0
        for rgb in rgb_images
    ]
    return torch.stack(tensors, dim=0).clamp(0.0, 1.0).contiguous()


def _tensor_to_pil_images(tensor_batch: torch.Tensor) -> list[Image.Image]:
    """Converts a normalized ``(K, 3, H, W)`` float tensor in ``[0, 1]`` into RGB PIL Images."""
    uint8_nhwc = (
        tensor_batch.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(arr, mode="RGB") for arr in uint8_nhwc]


def _build_horizontal_montage(pil_images: Sequence[Image.Image]) -> Image.Image:
    """Concatenates a sequence of PIL Images horizontally into a single RGB montage."""
    rgb_images = [img.convert("RGB") for img in pil_images]
    widths, heights = zip(*(img.size for img in rgb_images))
    montage = Image.new("RGB", (sum(widths), max(heights)))
    x_offset = 0
    for img in rgb_images:
        montage.paste(img, (x_offset, 0))
        x_offset += img.size[0]
    return montage


def _parse_vlm_json_response(text: str) -> dict[str, Any]:
    """Parses a JSON object returned by a VLM, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from VLM judge, got {type(parsed).__name__}.")
    return parsed


@dataclass(frozen=True)
class EvaluatorDiagnostics:
    """Detailed telemetry and intermediate scores across all evaluation tiers."""

    tier_reached: int = 1
    passed_tier_1: bool = False
    passed_tier_2: bool = False
    spectral_score: float = 0.0
    high_freq_ratio: float = 0.0
    tv_ratio: float = 0.0
    dinov2_coherence: float = 0.0
    pairwise_cosine_min: float = 0.0
    vlm_clarity: float = 0.0
    vlm_recognizability: float = 0.0
    vlm_artifact_absence: float = 0.0
    vlm_monosemantic_coherence: float = 0.0
    identified_concept: str = ""
    vlm_reasoning: str = ""
    raw_response: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterpretabilityResult:
    """Canonical return object mapping candidate visualizations to a scalar score."""

    score: float
    diagnostics: EvaluatorDiagnostics = field(default_factory=EvaluatorDiagnostics)
    diversity_score: Optional[float] = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if math.isnan(self.score) or not (0.0 <= self.score <= 1.0):
            raise ValueError(
                f"Interpretability score must be in [0.0, 1.0], got {self.score}"
            )
        if self.diversity_score is not None and (
            math.isnan(self.diversity_score) or not (0.0 <= self.diversity_score <= 1.0)
        ):
            raise ValueError(
                f"diversity_score must be in [0.0, 1.0], got {self.diversity_score}"
            )

    def resolved_diversity_score(self) -> float:
        """Resolve cross-seed diversity in ``[0.0, 1.0]`` cleanly across metric backends."""
        if self.diversity_score is not None:
            return _clamp01(float(self.diversity_score))
        if self.diagnostics.passed_tier_1 and self.diagnostics.tier_reached >= 2:
            return _clamp01(1.0 - float(self.diagnostics.dinov2_coherence))
        return 0.0


@runtime_checkable
class InterpretabilityEvaluator(Protocol):
    """Structural protocol defining the contract for interpretability evaluator backends."""

    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        """Evaluates a batch of K seed images for a given feature."""
        ...


class BaseInterpretabilityMetric(ABC):
    """Abstract base class for pluggable interpretability metrics.

    Subclasses only need to implement ``evaluate(images, feature_id=None)`` returning an
    ``InterpretabilityResult``. Inheriting automatically satisfies ``InterpretabilityEvaluator``,
    supports direct calling (`metric(images)`), provides image normalization helpers, and offers a
    no-op ``to(device)`` hook for Hydra-instantiated configs.
    """

    @property
    def name(self) -> str:
        """Human-readable metric identifier (defaults to the subclass name)."""
        return self.__class__.__name__

    def __call__(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        return self.evaluate(images, feature_id=feature_id)

    def to(self, device: str | torch.device) -> Self:
        """Optionally move underlying models to ``device`` (no-op by default)."""
        del device
        return self

    @staticmethod
    def _normalize_images(images: Sequence[Image.Image] | torch.Tensor) -> torch.Tensor:
        """Normalize PIL images or tensors into float32 ``(K, 3, H, W)`` in ``[0.0, 1.0]``."""
        return _normalize_images_to_tensor(images)

    @staticmethod
    def _to_pil_images(images: Sequence[Image.Image] | torch.Tensor) -> list[Image.Image]:
        """Convert PIL sequences or tensors into RGB ``PIL.Image.Image`` instances."""
        if isinstance(images, torch.Tensor):
            return _tensor_to_pil_images(_normalize_images_to_tensor(images))
        return [img.convert("RGB") for img in images]

    @abstractmethod
    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        """Evaluates a batch of K seed images for a given feature."""


def _compute_spectral_and_tv(
    tensor_batch: torch.Tensor,
    *,
    hf_threshold: float,
    tv_threshold: float,
) -> tuple[float, float, float]:
    """Compute centered 2D FFT high-frequency energy ratio, TV ratio, and spectral score."""
    _, _, height, width = tensor_batch.shape
    device = tensor_batch.device

    gray = (
        0.299 * tensor_batch[:, 0]
        + 0.587 * tensor_batch[:, 1]
        + 0.114 * tensor_batch[:, 2]
    )
    # Center grayscale per image before FFT so DC energy does not mask high-frequency noise.
    gray = gray - gray.mean(dim=(-2, -1), keepdim=True)

    fft = torch.fft.fft2(gray)
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
    power = torch.abs(fft_shift) ** 2

    y_coords, x_coords = torch.meshgrid(
        torch.arange(height, device=device) - height // 2,
        torch.arange(width, device=device) - width // 2,
        indexing="ij",
    )
    radius = torch.sqrt(x_coords.float() ** 2 + y_coords.float() ** 2)
    max_r = max(min(height, width) / 2.0, 1.0)
    cutoff = 0.35 * max_r

    # Include all frequencies >= 0.35 * max_r across the full 2D spectrum (including corner
    # diagonal Nyquist frequencies at radius > max_r where 1-pixel checkerboard energy lives).
    high_mask = radius >= cutoff
    hf_energy = power[:, high_mask].sum(dim=1)
    total_energy = power.sum(dim=(-2, -1)) + 1e-8
    hf_ratio = float((hf_energy / total_energy).mean().item())

    if height > 1:
        diff_h = torch.abs(tensor_batch[:, :, 1:, :] - tensor_batch[:, :, :-1, :]).mean()
    else:
        diff_h = torch.tensor(0.0, device=device)

    if width > 1:
        diff_w = torch.abs(tensor_batch[:, :, :, 1:] - tensor_batch[:, :, :, :-1]).mean()
    else:
        diff_w = torch.tensor(0.0, device=device)

    tv_ratio = float((diff_h + diff_w).item())

    hf_component = max(0.0, 1.0 - hf_ratio / hf_threshold)
    tv_component = min(1.0, tv_threshold / (tv_ratio + 1e-5))
    spectral_score = _clamp01(hf_component * tv_component)

    return spectral_score, hf_ratio, tv_ratio


class MockInterpretabilityEvaluator(BaseInterpretabilityMetric):
    """Zero-cost, deterministic offline evaluator for unit tests and local CI.

    Produces repeatable scores based on canonical normalized image statistics and a SHA-256
    hash of ``feature_id`` and batch shape without network, API, or GPU requirements.
    """

    def __init__(self, fixed_score: Optional[float] = None, mock_tier: int = 3) -> None:
        if mock_tier not in (1, 2, 3):
            raise ValueError(f"mock_tier must be 1, 2, or 3, got {mock_tier}")
        self.fixed_score = fixed_score
        self.mock_tier = mock_tier

    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        tensor_batch = self._normalize_images(images)
        arr = tensor_batch.cpu().numpy()

        var_score = float(np.clip(np.var(arr) * 4.0, 0.05, 0.95))
        mean_val = float(np.mean(arr))

        hasher = hashlib.sha256(f"{feature_id}_{arr.shape}".encode("utf-8"))
        hash_factor = (int(hasher.hexdigest()[:8], 16) % 100) / 1000.0

        spec_score = float(np.clip(0.85 - abs(0.5 - mean_val) + hash_factor, 0.1, 0.95))
        coherence = float(np.clip(0.70 + var_score * 0.2 + hash_factor, 0.2, 0.98))
        pairwise_min = coherence if arr.shape[0] == 1 else max(0.0, coherence - 0.05)

        if self.fixed_score is not None:
            final_score = _clamp01(float(self.fixed_score))
        else:
            final_score = _clamp01(0.15 * spec_score + 0.25 * coherence + 0.60 * 0.82)

        diversity = _clamp01(1.0 - coherence) if self.mock_tier >= 2 else 0.0

        diagnostics = EvaluatorDiagnostics(
            tier_reached=self.mock_tier,
            passed_tier_1=True,
            passed_tier_2=self.mock_tier >= 2,
            spectral_score=spec_score,
            high_freq_ratio=0.08,
            tv_ratio=0.12,
            dinov2_coherence=coherence,
            pairwise_cosine_min=pairwise_min,
            vlm_clarity=8.5,
            vlm_recognizability=8.0,
            vlm_artifact_absence=9.0,
            vlm_monosemantic_coherence=8.5,
            identified_concept="mock_coherent_semantic_primitive",
            vlm_reasoning="Deterministic mock execution completed successfully.",
            raw_response={"mock": True, "feature_id": feature_id},
        )

        return InterpretabilityResult(
            score=final_score,
            diagnostics=diagnostics,
            diversity_score=diversity,
            metrics={
                "spectral_score": spec_score,
                "dinov2_coherence": coherence,
                "diversity_score": diversity,
            },
        )


class SpectralInterpretabilityMetric(BaseInterpretabilityMetric):
    """Non-tiered FFT spectral + TV metric with cross-seed pixel diversity.

    Demonstrates an alternative metric built on ``BaseInterpretabilityMetric`` without any
    external model downloads or VLM API calls.
    """

    def __init__(
        self,
        *,
        hf_threshold: float = 0.25,
        tv_threshold: float = 0.35,
        device: Optional[str] = None,
    ) -> None:
        if hf_threshold <= 0.0:
            raise ValueError(f"hf_threshold must be strictly positive, got {hf_threshold}")
        if tv_threshold <= 0.0:
            raise ValueError(f"tv_threshold must be strictly positive, got {tv_threshold}")
        self.hf_threshold = float(hf_threshold)
        self.tv_threshold = float(tv_threshold)
        self.device = (
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

    def to(self, device: str | torch.device) -> Self:
        self.device = str(device)
        return self

    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        del feature_id
        tensor_batch = self._normalize_images(images).to(self.device)
        spectral_score, hf_ratio, tv_ratio = _compute_spectral_and_tv(
            tensor_batch,
            hf_threshold=self.hf_threshold,
            tv_threshold=self.tv_threshold,
        )

        batch_size = tensor_batch.shape[0]
        if batch_size <= 1:
            pixel_diversity = 0.0
        else:
            flat = tensor_batch.reshape(batch_size, -1).float()
            dists = torch.cdist(flat, flat, p=2.0) / math.sqrt(max(flat.shape[1], 1))
            off_diag_mask = ~torch.eye(batch_size, dtype=torch.bool, device=dists.device)
            pixel_diversity = _clamp01(float(dists[off_diag_mask].mean().item()))

        diagnostics = EvaluatorDiagnostics(
            tier_reached=1,
            passed_tier_1=hf_ratio <= self.hf_threshold,
            passed_tier_2=False,
            spectral_score=spectral_score,
            high_freq_ratio=hf_ratio,
            tv_ratio=tv_ratio,
        )
        return InterpretabilityResult(
            score=spectral_score,
            diagnostics=diagnostics,
            diversity_score=pixel_diversity,
            metrics={
                "spectral_score": spectral_score,
                "high_freq_ratio": hf_ratio,
                "tv_ratio": tv_ratio,
                "pixel_diversity": pixel_diversity,
            },
        )


class TieredGatedInterpretabilityEvaluator(BaseInterpretabilityMetric):
    """Production 3-Tier Gated Interpretability Evaluator.

    - Tier 1: Centered 2D FFT high-frequency energy ratio + normalized total variation gate.
    - Tier 2: DINOv2 ViT-L/14 cross-seed CLS cosine coherence gate.
    - Tier 3: Multi-rubric VLM judge (custom callable, Anthropic-style client, or fallback).
    """

    def __init__(
        self,
        *,
        vlm_client: Any = None,
        vlm_model: str = "claude-3-5-sonnet-20241022",
        device: Optional[str] = None,
        tier1_hf_threshold: float = 0.25,
        tier1_tv_threshold: float = 0.35,
        tier1_min_spectral_score: float = 0.40,
        tier2_coherence_threshold: float = 0.65,
        max_tier: int = 3,
        dinov2_loader: Optional[Callable[[], torch.nn.Module]] = None,
        vlm_judge_fn: Optional[Callable[[Sequence[Image.Image], Any], dict[str, Any]]] = None,
    ) -> None:
        if max_tier not in (1, 2, 3):
            raise ValueError(f"max_tier must be 1, 2, or 3, got {max_tier}")
        if tier1_hf_threshold <= 0.0:
            raise ValueError(
                f"tier1_hf_threshold must be strictly positive, got {tier1_hf_threshold}"
            )
        if tier1_tv_threshold <= 0.0:
            raise ValueError(
                f"tier1_tv_threshold must be strictly positive, got {tier1_tv_threshold}"
            )

        self.vlm_client = vlm_client
        self.vlm_model = vlm_model
        self.device = (
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tier1_hf_threshold = float(tier1_hf_threshold)
        self.tier1_tv_threshold = float(tier1_tv_threshold)
        self.tier1_min_spectral_score = float(tier1_min_spectral_score)
        self.tier2_coherence_threshold = float(tier2_coherence_threshold)
        self.max_tier = int(max_tier)
        self._dinov2_loader = dinov2_loader
        self._vlm_judge_fn = vlm_judge_fn
        self._dinov2_model: Optional[torch.nn.Module] = None

    @property
    def client(self) -> Any:
        """Backwards-compatible alias for ``vlm_client``."""
        return self.vlm_client

    @client.setter
    def client(self, value: Any) -> None:
        self.vlm_client = value

    def to(self, device: str | torch.device) -> Self:
        """Update target device and move cached DINOv2 backbone if already loaded."""
        self.device = str(device)
        if self._dinov2_model is not None and hasattr(self._dinov2_model, "to"):
            self._dinov2_model = self._dinov2_model.to(self.device)
        return self

    def _get_dinov2(self) -> torch.nn.Module:
        """Lazily loads and caches the DINOv2 vision backbone."""
        if self._dinov2_model is None:
            if self._dinov2_loader is not None:
                model = self._dinov2_loader()
            else:
                model = torch.hub.load(
                    "facebookresearch/dinov2",
                    "dinov2_vitl14",
                    trust_repo=True,
                )
            if hasattr(model, "to"):
                model = model.to(self.device)
            if hasattr(model, "eval"):
                model.eval()
            self._dinov2_model = model
        return self._dinov2_model

    def _evaluate_tier1_spectral(self, tensor_batch: torch.Tensor) -> tuple[float, float, float]:
        """Computes Tier 1 centered 2D FFT high-frequency energy ratio and TV ratio.

        Args:
            tensor_batch: Float tensor of shape ``(K, 3, H, W)`` normalized to ``[0, 1]``.

        Returns:
            Tuple ``(spectral_score, hf_ratio, tv_ratio)``.
        """
        return _compute_spectral_and_tv(
            tensor_batch,
            hf_threshold=self.tier1_hf_threshold,
            tv_threshold=self.tier1_tv_threshold,
        )

    def _evaluate_tier2_dinov2(self, tensor_batch: torch.Tensor) -> tuple[float, float]:
        """Extracts DINOv2 CLS embeddings and computes inter-seed cosine coherence.

        Args:
            tensor_batch: Float tensor of shape ``(K, 3, H, W)`` normalized to ``[0, 1]``.

        Returns:
            Tuple ``(dinov2_coherence, pairwise_cosine_min)``. When ``K == 1``, returns
            ``(1.0, 1.0)`` cleanly without NaN.
        """
        model = self._get_dinov2()
        device = tensor_batch.device

        resized = F.interpolate(
            tensor_batch,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        mean = torch.tensor(_IMAGENET_MEAN, device=device, dtype=resized.dtype).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, device=device, dtype=resized.dtype).view(1, 3, 1, 1)
        norm_img = (resized - mean) / std

        with torch.no_grad():
            features = model(norm_img)

        if isinstance(features, dict) and "x_norm_clstoken" in features:
            features = features["x_norm_clstoken"]
        if features.ndim == 3:
            features = features[:, 0, :]
        elif features.ndim == 1:
            features = features.unsqueeze(0)

        features = F.normalize(features.float(), p=2, dim=1, eps=1e-8)

        batch_size = features.shape[0]
        if batch_size <= 1:
            return 1.0, 1.0

        sim_matrix = torch.matmul(features, features.T)
        off_diag_mask = ~torch.eye(batch_size, dtype=torch.bool, device=sim_matrix.device)
        off_diag = sim_matrix[off_diag_mask]

        coherence = float(torch.clamp(off_diag.mean(), -1.0, 1.0).item())
        pairwise_min = float(torch.clamp(off_diag.min(), -1.0, 1.0).item())
        return coherence, pairwise_min

    def _evaluate_tier3_vlm(
        self,
        pil_images: Sequence[Image.Image],
        feature_id: Any,
    ) -> dict[str, Any]:
        """Invokes the Tier 3 VLM judge (callable override, Anthropic client, or fallback)."""
        if self._vlm_judge_fn is not None:
            result = self._vlm_judge_fn(pil_images, feature_id)
            return dict(result)

        if self.vlm_client is None:
            return {
                "feature_clarity": 7.5,
                "semantic_recognizability": 7.0,
                "artifact_absence": 8.0,
                "monosemantic_coherence": 8.0,
                "identified_concept": "unspecified_semantic_form",
                "reasoning": "VLM client not provided; used deterministic fallback estimator.",
                "overall_score": 0.76,
            }

        montage = _build_horizontal_montage(pil_images)
        buffer = io.BytesIO()
        montage.save(buffer, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        prompt = (
            "You are an expert mechanistic interpretability researcher analyzing internal "
            "feature representations in Diffusion Transformers.\n"
            f"You are evaluating a horizontal montage of K={len(pil_images)} visualizations "
            f"generated from different random seeds for target feature '{feature_id}'.\n"
            "Score the batch across four dimensions (0.0 to 10.0): "
            "feature_clarity, semantic_recognizability, artifact_absence, "
            "monosemantic_coherence.\n"
            "Respond strictly in valid JSON with keys: "
            "feature_clarity, semantic_recognizability, artifact_absence, "
            "monosemantic_coherence, identified_concept, reasoning, overall_score."
        )

        response = self.vlm_client.messages.create(
            model=self.vlm_model,
            max_tokens=500,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        if isinstance(response, str):
            content_text = response
        else:
            content_blocks = getattr(response, "content", None)
            if not content_blocks:
                raise ValueError("VLM client response contained no content blocks.")
            content_text = ""
            for block in content_blocks:
                block_text = getattr(block, "text", None)
                if isinstance(block_text, str):
                    content_text = block_text
                    break
            if not content_text:
                raise ValueError("VLM client response contained no text content block.")

        return _parse_vlm_json_response(content_text)

    def evaluate(
        self,
        images: Sequence[Image.Image] | torch.Tensor,
        feature_id: Optional[str | int] = None,
    ) -> InterpretabilityResult:
        """Evaluates a batch of K seed images through up to ``self.max_tier`` gated tiers."""
        raw_pil: Optional[list[Image.Image]] = (
            None if isinstance(images, torch.Tensor) else list(images)
        )
        tensor_batch = _normalize_images_to_tensor(
            images if raw_pil is None else raw_pil
        ).to(self.device)

        # Tier 1: Fast physical spectral & total variation gate
        spec_score, hf_ratio, tv_ratio = self._evaluate_tier1_spectral(tensor_batch)
        passed_tier_1 = (
            hf_ratio <= self.tier1_hf_threshold
            and spec_score >= self.tier1_min_spectral_score
        )
        if not passed_tier_1:
            diagnostics = EvaluatorDiagnostics(
                tier_reached=1,
                passed_tier_1=False,
                passed_tier_2=False,
                spectral_score=spec_score,
                high_freq_ratio=hf_ratio,
                tv_ratio=tv_ratio,
            )
            return InterpretabilityResult(
                score=_clamp01(0.15 * spec_score),
                diagnostics=diagnostics,
                diversity_score=0.0,
            )

        if self.max_tier == 1:
            diagnostics = EvaluatorDiagnostics(
                tier_reached=1,
                passed_tier_1=True,
                passed_tier_2=False,
                spectral_score=spec_score,
                high_freq_ratio=hf_ratio,
                tv_ratio=tv_ratio,
            )
            return InterpretabilityResult(
                score=_clamp01(spec_score),
                diagnostics=diagnostics,
                diversity_score=0.0,
            )

        # Tier 2: DINOv2 cross-seed semantic coherence gate
        dinov2_coherence, pairwise_min = self._evaluate_tier2_dinov2(tensor_batch)
        coherence_for_score = _clamp01(dinov2_coherence)
        diversity_score = _clamp01(1.0 - dinov2_coherence)
        passed_tier_2 = dinov2_coherence >= self.tier2_coherence_threshold

        if self.max_tier == 2 or not passed_tier_2:
            diagnostics = EvaluatorDiagnostics(
                tier_reached=2,
                passed_tier_1=True,
                passed_tier_2=passed_tier_2,
                spectral_score=spec_score,
                high_freq_ratio=hf_ratio,
                tv_ratio=tv_ratio,
                dinov2_coherence=dinov2_coherence,
                pairwise_cosine_min=pairwise_min,
            )
            composite_score = _clamp01(0.30 * spec_score + 0.70 * coherence_for_score)
            return InterpretabilityResult(
                score=composite_score,
                diagnostics=diagnostics,
                diversity_score=diversity_score,
            )

        # Tier 3: Multi-rubric agentic VLM judge
        pil_images = (
            [img.convert("RGB") for img in raw_pil]
            if raw_pil is not None
            else _tensor_to_pil_images(tensor_batch)
        )
        vlm_res = self._evaluate_tier3_vlm(pil_images, feature_id)

        clarity = float(vlm_res.get("feature_clarity", 5.0))
        recognizability = float(vlm_res.get("semantic_recognizability", 5.0))
        artifact_absence = float(vlm_res.get("artifact_absence", 5.0))
        monosemantic_coherence = float(vlm_res.get("monosemantic_coherence", 5.0))

        vlm_score = _clamp01(
            (
                1.0 * clarity
                + 1.5 * recognizability
                + 1.0 * artifact_absence
                + 1.5 * monosemantic_coherence
            )
            / 50.0
        )
        final_composite = _clamp01(
            0.15 * spec_score + 0.25 * coherence_for_score + 0.60 * vlm_score
        )

        diagnostics = EvaluatorDiagnostics(
            tier_reached=3,
            passed_tier_1=True,
            passed_tier_2=True,
            spectral_score=spec_score,
            high_freq_ratio=hf_ratio,
            tv_ratio=tv_ratio,
            dinov2_coherence=dinov2_coherence,
            pairwise_cosine_min=pairwise_min,
            vlm_clarity=clarity,
            vlm_recognizability=recognizability,
            vlm_artifact_absence=artifact_absence,
            vlm_monosemantic_coherence=monosemantic_coherence,
            identified_concept=str(vlm_res.get("identified_concept", "")),
            vlm_reasoning=str(vlm_res.get("reasoning", "")),
            raw_response=dict(vlm_res),
        )
        return InterpretabilityResult(
            score=final_composite,
            diagnostics=diagnostics,
            diversity_score=diversity_score,
        )


METRIC_REGISTRY: dict[str, Callable[..., InterpretabilityEvaluator]] = {}


def register_interpretability_metric(
    name: str,
    factory: Optional[Callable[..., InterpretabilityEvaluator]] = None,
) -> Callable[..., Any]:
    """Register an interpretability metric class or factory under ``name``.

    Usable both as ``@register_interpretability_metric("my_metric")`` and as
    ``register_interpretability_metric("my_metric", MyMetricClass)``.
    """
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Interpretability metric name must be a non-empty string.")

    def _decorator(
        fn: Callable[..., InterpretabilityEvaluator],
    ) -> Callable[..., InterpretabilityEvaluator]:
        METRIC_REGISTRY[normalized] = fn
        return fn

    if factory is not None:
        return _decorator(factory)
    return _decorator


def list_interpretability_metrics() -> list[str]:
    """Return sorted registered metric backend names."""
    return sorted(METRIC_REGISTRY.keys())


def _build_mock_metric(**kwargs: Any) -> MockInterpretabilityEvaluator:
    mock_kwargs = {k: v for k, v in kwargs.items() if k not in _TIERED_ONLY_KWARGS}
    return MockInterpretabilityEvaluator(**mock_kwargs)


def _build_spectral_metric(**kwargs: Any) -> SpectralInterpretabilityMetric:
    filtered = {k: v for k, v in kwargs.items() if k not in (_TIERED_ONLY_KWARGS - {"device"})}
    return SpectralInterpretabilityMetric(**filtered)


def _build_tiered_t1_metric(**kwargs: Any) -> TieredGatedInterpretabilityEvaluator:
    tier_kwargs = dict(kwargs)
    tier_kwargs["max_tier"] = 1
    return TieredGatedInterpretabilityEvaluator(**tier_kwargs)


def _build_tiered_t2_metric(**kwargs: Any) -> TieredGatedInterpretabilityEvaluator:
    tier_kwargs = dict(kwargs)
    tier_kwargs["max_tier"] = 2
    return TieredGatedInterpretabilityEvaluator(**tier_kwargs)


def _build_tiered_t3_metric(**kwargs: Any) -> TieredGatedInterpretabilityEvaluator:
    tier_kwargs = dict(kwargs)
    tier_kwargs["max_tier"] = 3
    return TieredGatedInterpretabilityEvaluator(**tier_kwargs)


def _build_tiered_default_metric(**kwargs: Any) -> TieredGatedInterpretabilityEvaluator:
    tier_kwargs = dict(kwargs)
    tier_kwargs.setdefault("max_tier", 3)
    return TieredGatedInterpretabilityEvaluator(**tier_kwargs)


register_interpretability_metric("mock", _build_mock_metric)
register_interpretability_metric("spectral", _build_spectral_metric)
register_interpretability_metric("tiered_t1", _build_tiered_t1_metric)
register_interpretability_metric("tiered_t2", _build_tiered_t2_metric)
register_interpretability_metric("tiered_t3", _build_tiered_t3_metric)
register_interpretability_metric("tiered", _build_tiered_default_metric)


def _instantiate_from_mapping(
    cfg_mapping: Mapping[str, Any],
    **kwargs: Any,
) -> InterpretabilityEvaluator:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    if OmegaConf.is_config(cfg_mapping):
        raw_cfg = OmegaConf.to_container(cfg_mapping, resolve=True)
        cfg_dict = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {}
    else:
        cfg_dict = dict(cfg_mapping)

    if "_target_" in cfg_dict:
        instance = instantiate(cfg_dict)
        if not isinstance(instance, InterpretabilityEvaluator):
            raise TypeError(
                f"Instantiated object {type(instance).__name__} from `_target_` "
                f"{cfg_dict['_target_']!r} does not satisfy InterpretabilityEvaluator."
            )
        device = kwargs.get("device")
        if device is not None and cfg_dict.get("device") is None and hasattr(instance, "to"):
            moved = instance.to(device)
            if isinstance(moved, InterpretabilityEvaluator):
                instance = moved
        return instance

    backend_name = cfg_dict.pop("backend", None) or cfg_dict.pop("name", None)
    if backend_name is not None:
        merged_kwargs = {**cfg_dict, **kwargs}
        return build_interpretability_evaluator(str(backend_name), **merged_kwargs)

    raise ValueError(
        "Metric config mapping must define either `_target_` (for Hydra instantiation) "
        f"or `backend`/`name` (registered backends: {list_interpretability_metrics()})."
    )


def build_interpretability_evaluator(
    backend: str | Mapping[str, Any] | InterpretabilityEvaluator = "mock",
    **kwargs: Any,
) -> InterpretabilityEvaluator:
    """Instantiate an ``InterpretabilityEvaluator`` from a registry name, Hydra config, or object.

    Supported string backends include ``"mock"``, ``"spectral"``, ``"tiered_t1"``,
    ``"tiered_t2"``, ``"tiered_t3"``, ``"tiered"``, plus any metric registered via
    :func:`register_interpretability_metric`. When given a Hydra config mapping containing
    ``_target_``, instantiates it cleanly via ``hydra.utils.instantiate`` and calls
    ``.to(device)`` if available without forcing ``device`` into custom ``__init__`` signatures.
    """
    if isinstance(backend, InterpretabilityEvaluator):
        device = kwargs.get("device")
        if device is not None and hasattr(backend, "to"):
            moved = backend.to(device)
            if isinstance(moved, InterpretabilityEvaluator):
                return moved
        return backend

    if isinstance(backend, Mapping):
        return _instantiate_from_mapping(backend, **kwargs)

    normalized = backend.strip().lower()
    factory = METRIC_REGISTRY.get(normalized)
    if factory is not None:
        return factory(**kwargs)

    supported = ", ".join(repr(name) for name in list_interpretability_metrics())
    raise ValueError(
        f"Unknown interpretability evaluator backend: {backend!r}. "
        f"Supported backends: {supported}."
    )
