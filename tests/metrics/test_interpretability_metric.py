"""Unit tests for the Tiered Gated Agentic Interpretability Metric package."""

from __future__ import annotations

import base64
from dataclasses import FrozenInstanceError
import io
import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

import diffusion_deep_dream_research.core.metrics as metrics_pkg
from diffusion_deep_dream_research.core.metrics import (
    METRIC_REGISTRY,
    BaseInterpretabilityMetric,
    EvaluatorDiagnostics,
    InterpretabilityEvaluator,
    InterpretabilityResult,
    MockInterpretabilityEvaluator,
    SpectralInterpretabilityMetric,
    TieredGatedInterpretabilityEvaluator,
    build_interpretability_evaluator,
    list_interpretability_metrics,
    register_interpretability_metric,
)
from diffusion_deep_dream_research.core.metrics import interpretability_metric as metric_mod


def _make_smooth_gradient_tensor(
    batch_size: int = 3,
    height: int = 64,
    width: int = 64,
) -> torch.Tensor:
    """Creates a smooth low-frequency diagonal gradient batch of shape (K, 3, H, W) in [0, 1]."""
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height),
        torch.linspace(0.0, 1.0, width),
        indexing="ij",
    )
    base = 0.5 * (xx + yy)
    images = []
    for idx in range(batch_size):
        shift = 0.05 * idx
        r = (base * 0.8 + shift).clamp(0.0, 1.0)
        g = (base * 0.6 + 0.2 - shift).clamp(0.0, 1.0)
        b = ((1.0 - base) * 0.7 + 0.1).clamp(0.0, 1.0)
        images.append(torch.stack([r, g, b], dim=0))
    return torch.stack(images, dim=0)


def _make_gaussian_blob_tensor(
    batch_size: int = 3,
    height: int = 64,
    width: int = 64,
) -> torch.Tensor:
    """Creates smooth centered Gaussian blobs of shape (K, 3, H, W) in [0, 1]."""
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height),
        torch.linspace(0.0, 1.0, width),
        indexing="ij",
    )
    blob = torch.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.08)
    return blob.unsqueeze(0).unsqueeze(0).repeat(batch_size, 3, 1, 1)


def _make_checkerboard_tensor(
    batch_size: int = 3,
    height: int = 64,
    width: int = 64,
    block_size: int = 1,
) -> torch.Tensor:
    """Creates high-frequency checkerboard artifacts of shape (K, 3, H, W) in {0.0, 1.0}."""
    rows = torch.arange(height)[:, None] // block_size
    cols = torch.arange(width)[None, :] // block_size
    pattern = ((rows + cols) % 2).float()
    return pattern.unsqueeze(0).unsqueeze(0).repeat(batch_size, 3, 1, 1)


def _tensor_to_pil(batch: torch.Tensor) -> list[Image.Image]:
    """Converts a (K, 3, H, W) tensor in [0, 1] into RGB PIL Images."""
    arr = (batch.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)).permute(0, 2, 3, 1).numpy()
    return [Image.fromarray(img, mode="RGB") for img in arr]


class _DummyBackbone(nn.Module):
    """Deterministic lightweight DINOv2 substitute returning preconfigured embeddings."""

    def __init__(self, embeddings: torch.Tensor, output_format: str = "2d") -> None:
        super().__init__()
        self.embeddings = embeddings
        self.output_format = output_format
        self.last_input_shape: tuple[int, ...] | None = None
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        self.call_count += 1
        self.last_input_shape = tuple(x.shape)
        emb = self.embeddings[: x.shape[0]].to(x.device)
        if self.output_format == "3d":
            return emb.unsqueeze(1).repeat(1, 5, 1)
        if self.output_format == "dict":
            return {"x_norm_clstoken": emb}
        return emb


class _FakeMessagesAPI:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=self.response_text)])


class _FakeAnthropicClient:
    def __init__(self, response_text: str) -> None:
        self.messages = _FakeMessagesAPI(response_text)


class TestContractAndDataclasses:
    def test_public_exports_consistent(self) -> None:
        expected = {
            "EvaluatorDiagnostics",
            "InterpretabilityResult",
            "InterpretabilityEvaluator",
            "MockInterpretabilityEvaluator",
            "TieredGatedInterpretabilityEvaluator",
            "build_interpretability_evaluator",
        }
        assert expected.issubset(set(metrics_pkg.__all__))
        assert expected.issubset(set(metric_mod.__all__))
        for symbol in expected:
            assert getattr(metrics_pkg, symbol) is getattr(metric_mod, symbol)

    def test_protocol_conformance(self) -> None:
        assert isinstance(MockInterpretabilityEvaluator(), InterpretabilityEvaluator)
        assert isinstance(TieredGatedInterpretabilityEvaluator(), InterpretabilityEvaluator)

    def test_diagnostics_defaults_and_frozen(self) -> None:
        diag = EvaluatorDiagnostics()
        assert diag.tier_reached == 1
        assert diag.passed_tier_1 is False
        assert diag.passed_tier_2 is False
        assert diag.spectral_score == 0.0
        assert diag.high_freq_ratio == 0.0
        assert diag.tv_ratio == 0.0
        assert diag.dinov2_coherence == 0.0
        assert diag.pairwise_cosine_min == 0.0
        assert diag.vlm_clarity == 0.0
        assert diag.vlm_recognizability == 0.0
        assert diag.vlm_artifact_absence == 0.0
        assert diag.vlm_monosemantic_coherence == 0.0
        assert diag.identified_concept == ""
        assert diag.vlm_reasoning == ""
        assert diag.raw_response == {}
        with pytest.raises(FrozenInstanceError):
            diag.tier_reached = 2  # type: ignore[misc]

    def test_result_score_validation(self) -> None:
        diag = EvaluatorDiagnostics()
        assert InterpretabilityResult(score=0.0, diagnostics=diag).score == 0.0
        assert InterpretabilityResult(score=0.5, diagnostics=diag).score == 0.5
        assert InterpretabilityResult(score=1.0, diagnostics=diag).score == 1.0

        for invalid in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="Interpretability score"):
                InterpretabilityResult(score=invalid, diagnostics=diag)


class TestMockInterpretabilityEvaluator:
    def test_determinism_and_feature_id(self) -> None:
        evaluator = MockInterpretabilityEvaluator()
        imgs = _make_smooth_gradient_tensor(batch_size=3)

        res1 = evaluator.evaluate(imgs, feature_id=5081)
        res2 = evaluator.evaluate(imgs, feature_id=5081)
        res_other = evaluator.evaluate(imgs, feature_id="feature_other")

        assert res1 == res2
        assert 0.0 <= res1.score <= 1.0
        assert res1.diagnostics.tier_reached == 3
        assert res1.diagnostics.passed_tier_1 is True
        assert res1.diagnostics.passed_tier_2 is True
        assert res1.diagnostics.raw_response == {"mock": True, "feature_id": 5081}
        assert res_other.diagnostics.raw_response == {
            "mock": True,
            "feature_id": "feature_other",
        }

    def test_fixed_score_and_clamping(self) -> None:
        imgs = _make_smooth_gradient_tensor(batch_size=2)
        assert MockInterpretabilityEvaluator(fixed_score=0.77).evaluate(imgs).score == 0.77
        assert MockInterpretabilityEvaluator(fixed_score=1.5).evaluate(imgs).score == 1.0
        assert MockInterpretabilityEvaluator(fixed_score=-0.3).evaluate(imgs).score == 0.0

    def test_mock_tier_flags(self) -> None:
        imgs = _make_smooth_gradient_tensor(batch_size=2)
        r1 = MockInterpretabilityEvaluator(mock_tier=1).evaluate(imgs)
        r2 = MockInterpretabilityEvaluator(mock_tier=2).evaluate(imgs)
        r3 = MockInterpretabilityEvaluator(mock_tier=3).evaluate(imgs)

        assert (r1.diagnostics.tier_reached, r1.diagnostics.passed_tier_2) == (1, False)
        assert (r2.diagnostics.tier_reached, r2.diagnostics.passed_tier_2) == (2, True)
        assert (r3.diagnostics.tier_reached, r3.diagnostics.passed_tier_2) == (3, True)

        with pytest.raises(ValueError, match="mock_tier"):
            MockInterpretabilityEvaluator(mock_tier=4)

    def test_pil_vs_tensor_and_auto_normalization(self) -> None:
        evaluator = MockInterpretabilityEvaluator()
        pil_imgs = _tensor_to_pil(_make_smooth_gradient_tensor(batch_size=2))
        uint8_tensor = torch.stack(
            [
                torch.from_numpy(np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy())
                for im in pil_imgs
            ]
        )
        float_255_tensor = uint8_tensor.float()
        float_01_tensor = float_255_tensor / 255.0

        res_pil = evaluator.evaluate(pil_imgs, feature_id=42)
        res_u8 = evaluator.evaluate(uint8_tensor, feature_id=42)
        res_255 = evaluator.evaluate(float_255_tensor, feature_id=42)
        res_01 = evaluator.evaluate(float_01_tensor, feature_id=42)

        assert res_pil.score == pytest.approx(res_01.score, abs=1e-6)
        assert res_u8.score == pytest.approx(res_01.score, abs=1e-6)
        assert res_255.score == pytest.approx(res_01.score, abs=1e-6)

    def test_k1_and_3d_tensor_and_empty_error(self) -> None:
        evaluator = MockInterpretabilityEvaluator()
        single = _make_smooth_gradient_tensor(batch_size=1)

        res_4d = evaluator.evaluate(single, feature_id=1)
        res_3d = evaluator.evaluate(single[0], feature_id=1)
        res_pil = evaluator.evaluate(_tensor_to_pil(single), feature_id=1)

        assert not math.isnan(res_4d.score)
        assert not math.isnan(res_4d.diagnostics.pairwise_cosine_min)
        assert res_4d.score == pytest.approx(res_3d.score, abs=1e-6)
        assert res_4d.score == pytest.approx(res_pil.score, abs=1e-2)

        with pytest.raises(ValueError):
            evaluator.evaluate([])
        with pytest.raises(ValueError):
            evaluator.evaluate(torch.empty(0, 3, 32, 32))


class TestTier1SpectralFilter:
    def test_rejects_1px_checkerboard_and_skips_tier2(self) -> None:
        loader_called = False

        def fail_if_called() -> nn.Module:
            nonlocal loader_called
            loader_called = True
            return _DummyBackbone(torch.ones(3, 16))

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            dinov2_loader=fail_if_called,
        )
        checker = _make_checkerboard_tensor(batch_size=3, block_size=1)
        result = evaluator.evaluate(checker, feature_id="cb1")

        assert loader_called is False
        assert result.diagnostics.tier_reached == 1
        assert result.diagnostics.passed_tier_1 is False
        assert result.diagnostics.passed_tier_2 is False
        assert result.diagnostics.high_freq_ratio > 0.25
        assert result.score == pytest.approx(0.15 * result.diagnostics.spectral_score, abs=1e-6)
        assert result.score < 0.10

    def test_rejects_2px_checkerboard_mixed_checkerboard_and_white_noise(self) -> None:
        evaluator = TieredGatedInterpretabilityEvaluator(device="cpu", max_tier=1)

        checker2 = _make_checkerboard_tensor(batch_size=2, block_size=2)
        res_cb2 = evaluator.evaluate(checker2)
        assert res_cb2.diagnostics.passed_tier_1 is False
        assert res_cb2.diagnostics.high_freq_ratio > 0.25

        grad = _make_smooth_gradient_tensor(batch_size=2)
        mixed = 0.8 * _make_checkerboard_tensor(batch_size=2, block_size=1) + 0.2 * grad
        res_mix = evaluator.evaluate(mixed)
        assert res_mix.diagnostics.passed_tier_1 is False
        assert res_mix.diagnostics.high_freq_ratio > 0.25

        rng = torch.Generator().manual_seed(1234)
        noise = torch.rand(2, 3, 64, 64, generator=rng)
        res_noise = evaluator.evaluate(noise)
        assert res_noise.diagnostics.passed_tier_1 is False
        assert res_noise.diagnostics.high_freq_ratio > 0.25

    def test_passes_smooth_images_and_stops_at_max_tier_1(self) -> None:
        loader_called = False

        def fail_if_called() -> nn.Module:
            nonlocal loader_called
            loader_called = True
            return _DummyBackbone(torch.ones(3, 16))

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=1,
            dinov2_loader=fail_if_called,
        )

        for smooth in (_make_smooth_gradient_tensor(3), _make_gaussian_blob_tensor(3)):
            res = evaluator.evaluate(smooth)
            assert loader_called is False
            assert res.diagnostics.tier_reached == 1
            assert res.diagnostics.passed_tier_1 is True
            assert res.diagnostics.passed_tier_2 is False
            assert res.diagnostics.high_freq_ratio < 0.25
            assert res.diagnostics.spectral_score >= 0.40
            assert res.score == pytest.approx(res.diagnostics.spectral_score, abs=1e-6)

    def test_input_normalization_variants(self) -> None:
        evaluator = TieredGatedInterpretabilityEvaluator(device="cpu", max_tier=1)
        grad = _make_smooth_gradient_tensor(2)
        pil_imgs = _tensor_to_pil(grad)

        res_01 = evaluator.evaluate(grad)
        res_255 = evaluator.evaluate(grad * 255.0)
        res_neg1 = evaluator.evaluate(grad * 2.0 - 1.0)
        res_pil = evaluator.evaluate(pil_imgs)
        res_gray = evaluator.evaluate(grad[:, :1, :, :])
        res_rgba = evaluator.evaluate(torch.cat([grad, torch.ones_like(grad[:, :1])], dim=1))

        assert res_01.score == pytest.approx(res_255.score, abs=1e-5)
        assert res_01.score == pytest.approx(res_neg1.score, abs=1e-5)
        assert res_01.score == pytest.approx(res_pil.score, abs=1e-2)
        assert res_gray.diagnostics.passed_tier_1 is True
        assert res_rgba.score == pytest.approx(res_01.score, abs=1e-5)

        nan_grad = grad.clone()
        nan_grad[0, 0, 0, 0] = float("nan")
        res_nan = evaluator.evaluate(nan_grad)
        assert 0.0 <= res_nan.score <= 1.0
        assert not math.isnan(res_nan.score)

        res_bf16 = evaluator.evaluate(grad.to(torch.bfloat16))
        assert res_bf16.diagnostics.passed_tier_1 is True
        assert res_bf16.score == pytest.approx(res_01.score, abs=1e-2)

    def test_tier1_min_spectral_score_gate(self) -> None:
        strict_eval = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            tier1_hf_threshold=0.25,
            tier1_min_spectral_score=0.95,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(2, 8)),
        )
        grad = _make_smooth_gradient_tensor(2)
        res = strict_eval.evaluate(grad)
        assert res.diagnostics.high_freq_ratio <= 0.25
        assert res.diagnostics.spectral_score < 0.95
        assert res.diagnostics.passed_tier_1 is False
        assert res.diagnostics.tier_reached == 1
        assert res.score == pytest.approx(0.15 * res.diagnostics.spectral_score, abs=1e-6)


class TestTier2DINOv2Coherence:
    def test_aligned_embeddings_pass_and_respect_max_tier_2(self) -> None:
        aligned = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.98, 0.1, 0.0, 0.0],
                [0.99, -0.05, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        backbone = _DummyBackbone(aligned)
        vlm_called = False

        def vlm_fn(imgs: Any, fid: Any) -> dict[str, Any]:
            nonlocal vlm_called
            vlm_called = True
            return {}

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            dinov2_loader=lambda: backbone,
            vlm_judge_fn=vlm_fn,
        )
        res = evaluator.evaluate(_make_smooth_gradient_tensor(3), feature_id=7)

        assert vlm_called is False
        assert backbone.last_input_shape == (3, 3, 224, 224)
        assert res.diagnostics.tier_reached == 2
        assert res.diagnostics.passed_tier_1 is True
        assert res.diagnostics.passed_tier_2 is True
        assert res.diagnostics.dinov2_coherence > 0.95
        assert res.diagnostics.pairwise_cosine_min > 0.95
        expected = 0.30 * res.diagnostics.spectral_score + 0.70 * res.diagnostics.dinov2_coherence
        assert res.score == pytest.approx(expected, abs=1e-6)

    def test_discordant_embeddings_gated_before_tier3(self) -> None:
        orthogonal = torch.eye(3, 8, dtype=torch.float32)
        backbone = _DummyBackbone(orthogonal)
        vlm_called = False

        def vlm_fn(imgs: Any, fid: Any) -> dict[str, Any]:
            nonlocal vlm_called
            vlm_called = True
            return {}

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            tier2_coherence_threshold=0.65,
            dinov2_loader=lambda: backbone,
            vlm_judge_fn=vlm_fn,
        )
        res = evaluator.evaluate(_make_smooth_gradient_tensor(3))

        assert vlm_called is False
        assert res.diagnostics.tier_reached == 2
        assert res.diagnostics.passed_tier_1 is True
        assert res.diagnostics.passed_tier_2 is False
        assert res.diagnostics.dinov2_coherence == pytest.approx(0.0, abs=1e-6)
        assert res.diagnostics.pairwise_cosine_min == pytest.approx(0.0, abs=1e-6)
        assert res.score == pytest.approx(0.30 * res.diagnostics.spectral_score, abs=1e-6)

    def test_negative_cosine_similarity_clamped_for_score(self) -> None:
        opposite = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32)
        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            dinov2_loader=lambda: _DummyBackbone(opposite),
        )
        res = evaluator.evaluate(_make_smooth_gradient_tensor(2))

        assert res.diagnostics.tier_reached == 2
        assert res.diagnostics.passed_tier_2 is False
        assert res.diagnostics.dinov2_coherence == pytest.approx(-1.0, abs=1e-6)
        assert res.diagnostics.pairwise_cosine_min == pytest.approx(-1.0, abs=1e-6)
        assert 0.0 <= res.score <= 1.0
        assert res.score == pytest.approx(0.30 * res.diagnostics.spectral_score, abs=1e-6)

    def test_single_image_k1_returns_unit_coherence_without_nan(self) -> None:
        backbone = _DummyBackbone(torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32))
        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            dinov2_loader=lambda: backbone,
        )
        res = evaluator.evaluate(_make_smooth_gradient_tensor(1))

        assert res.diagnostics.tier_reached == 2
        assert res.diagnostics.passed_tier_2 is True
        assert res.diagnostics.dinov2_coherence == 1.0
        assert res.diagnostics.pairwise_cosine_min == 1.0
        assert not math.isnan(res.score)

    def test_lazy_load_cached_and_alternate_output_formats(self) -> None:
        load_calls = 0

        def loader() -> nn.Module:
            nonlocal load_calls
            load_calls += 1
            return _DummyBackbone(torch.ones(2, 8), output_format="dict")

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            dinov2_loader=loader,
        )
        imgs = _make_smooth_gradient_tensor(2)
        res1 = evaluator.evaluate(imgs)
        res2 = evaluator.evaluate(imgs)

        assert load_calls == 1
        assert res1.diagnostics.dinov2_coherence == pytest.approx(1.0, abs=1e-6)
        assert res2.score == pytest.approx(res1.score, abs=1e-6)

        eval_3d = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(2, 8), output_format="3d"),
        )
        res_3d = eval_3d.evaluate(imgs)
        assert res_3d.diagnostics.dinov2_coherence == pytest.approx(1.0, abs=1e-6)


class TestTier3VLMJudge:
    def test_custom_vlm_judge_fn_and_divisor_50(self) -> None:
        def perfect_judge(pil_images: Any, feature_id: Any) -> dict[str, Any]:
            assert len(pil_images) == 3
            assert all(isinstance(im, Image.Image) for im in pil_images)
            assert feature_id == 5081
            return {
                "feature_clarity": 10.0,
                "semantic_recognizability": 10.0,
                "artifact_absence": 10.0,
                "monosemantic_coherence": 10.0,
                "identified_concept": "impressionist_brushstroke",
                "reasoning": "All three seeds cleanly depict impasto brushwork.",
                "overall_score": 1.0,
            }

        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(3, 16)),
            vlm_judge_fn=perfect_judge,
        )
        res = evaluator.evaluate(_make_gaussian_blob_tensor(3), feature_id=5081)

        assert res.diagnostics.tier_reached == 3
        assert res.diagnostics.passed_tier_1 is True
        assert res.diagnostics.passed_tier_2 is True
        assert res.diagnostics.vlm_clarity == 10.0
        assert res.diagnostics.vlm_recognizability == 10.0
        assert res.diagnostics.vlm_artifact_absence == 10.0
        assert res.diagnostics.vlm_monosemantic_coherence == 10.0
        assert res.diagnostics.identified_concept == "impressionist_brushstroke"
        assert "impasto" in res.diagnostics.vlm_reasoning
        expected = (
            0.15 * res.diagnostics.spectral_score
            + 0.25 * res.diagnostics.dinov2_coherence
            + 0.60 * 1.0
        )
        assert res.score == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize(
        "wrapper",
        [
            lambda raw: raw,
            lambda raw: f"```json\n{raw}\n```",
            lambda raw: f"Here is the structured assessment:\n```json\n{raw}\n```\nDone.",
            lambda raw: f"Analysis:\n{raw}\nEnd of evaluation.",
        ],
    )
    def test_vlm_client_montage_and_json_parsing(self, wrapper: Any) -> None:
        payload = {
            "feature_clarity": 8.0,
            "semantic_recognizability": 6.0,
            "artifact_absence": 9.0,
            "monosemantic_coherence": 8.0,
            "identified_concept": "wooden_texture",
            "reasoning": "Consistent wood grain across seeds.",
            "overall_score": 0.76,
        }
        client = _FakeAnthropicClient(wrapper(json.dumps(payload)))
        evaluator = TieredGatedInterpretabilityEvaluator(
            vlm_client=client,
            vlm_model="claude-test-model",
            device="cpu",
            max_tier=3,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(3, 16)),
        )
        imgs = _make_smooth_gradient_tensor(batch_size=3, height=48, width=64)
        res = evaluator.evaluate(imgs, feature_id="f_wood")

        assert len(client.messages.calls) == 1
        call = client.messages.calls[0]
        assert call["model"] == "claude-test-model"
        img_block = call["messages"][0]["content"][0]
        assert img_block["source"]["media_type"] == "image/jpeg"
        montage_bytes = base64.b64decode(img_block["source"]["data"])
        montage = Image.open(io.BytesIO(montage_bytes))
        assert montage.size == (3 * 64, 48)

        expected_vlm = (1.0 * 8.0 + 1.5 * 6.0 + 1.0 * 9.0 + 1.5 * 8.0) / 50.0
        expected_total = (
            0.15 * res.diagnostics.spectral_score
            + 0.25 * res.diagnostics.dinov2_coherence
            + 0.60 * expected_vlm
        )
        assert res.score == pytest.approx(expected_total, abs=1e-6)
        assert res.diagnostics.identified_concept == "wooden_texture"
        assert res.diagnostics.raw_response["identified_concept"] == "wooden_texture"

    def test_vlm_fallback_and_clamping(self) -> None:
        evaluator = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(2, 16)),
        )
        res = evaluator.evaluate(_make_gaussian_blob_tensor(2))

        assert res.diagnostics.tier_reached == 3
        assert res.diagnostics.identified_concept == "unspecified_semantic_form"
        expected_vlm = (1.0 * 7.5 + 1.5 * 7.0 + 1.0 * 8.0 + 1.5 * 8.0) / 50.0
        assert expected_vlm == pytest.approx(0.76, abs=1e-6)
        expected = (
            0.15 * res.diagnostics.spectral_score
            + 0.25 * res.diagnostics.dinov2_coherence
            + 0.60 * expected_vlm
        )
        assert res.score == pytest.approx(expected, abs=1e-6)

        extreme_eval = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=3,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(2, 16)),
            vlm_judge_fn=lambda imgs, fid: {
                "feature_clarity": 25.0,
                "semantic_recognizability": 25.0,
                "artifact_absence": 25.0,
                "monosemantic_coherence": 25.0,
            },
        )
        extreme_res = extreme_eval.evaluate(_make_gaussian_blob_tensor(2))
        assert 0.0 <= extreme_res.score <= 1.0


class _CustomNoDeviceMetric(BaseInterpretabilityMetric):
    """Minimal custom metric without a `device` constructor parameter."""

    def __init__(self, bias: float = 0.65, pixel_div: float = 0.35) -> None:
        self.bias = float(bias)
        self.pixel_div = float(pixel_div)

    def evaluate(
        self,
        images: Any,
        feature_id: Any = None,
    ) -> InterpretabilityResult:
        del feature_id
        batch = self._normalize_images(images)
        return InterpretabilityResult(
            score=self.bias,
            diversity_score=self.pixel_div,
            metrics={"batch_size": int(batch.shape[0])},
        )


class TestBaseInterpretabilityMetricAndResult:
    def test_abc_enforcement_and_helpers(self) -> None:
        with pytest.raises(TypeError):
            BaseInterpretabilityMetric()  # type: ignore[abstract]

        custom = _CustomNoDeviceMetric(bias=0.72, pixel_div=0.31)
        assert isinstance(custom, BaseInterpretabilityMetric)
        assert isinstance(custom, InterpretabilityEvaluator)
        assert isinstance(MockInterpretabilityEvaluator(), BaseInterpretabilityMetric)
        assert isinstance(SpectralInterpretabilityMetric(device="cpu"), BaseInterpretabilityMetric)
        assert isinstance(
            TieredGatedInterpretabilityEvaluator(device="cpu"), BaseInterpretabilityMetric
        )
        assert custom.name == "_CustomNoDeviceMetric"
        assert custom.to("cpu") is custom

        imgs = _make_smooth_gradient_tensor(batch_size=2, height=16, width=16)
        res_eval = custom.evaluate(imgs, feature_id="ch1")
        res_call = custom(imgs, feature_id="ch1")
        assert res_eval == res_call
        assert res_eval.score == pytest.approx(0.72)
        assert res_eval.diversity_score == pytest.approx(0.31)
        assert res_eval.metrics == {"batch_size": 2}
        assert len(custom._to_pil_images(imgs)) == 2
        assert len(custom._to_pil_images(_tensor_to_pil(imgs))) == 2

    def test_result_defaults_validation_and_diversity_resolution(self) -> None:
        minimal = InterpretabilityResult(score=0.75)
        assert minimal.diagnostics == EvaluatorDiagnostics()
        assert minimal.diversity_score is None
        assert minimal.metrics == {}
        assert minimal.resolved_diversity_score() == 0.0

        explicit = InterpretabilityResult(score=0.75, diversity_score=0.42)
        assert explicit.resolved_diversity_score() == pytest.approx(0.42)

        tier2_fallback = InterpretabilityResult(
            score=0.80,
            diagnostics=EvaluatorDiagnostics(
                tier_reached=2,
                passed_tier_1=True,
                passed_tier_2=True,
                dinov2_coherence=0.70,
            ),
        )
        assert tier2_fallback.resolved_diversity_score() == pytest.approx(0.30)

        with pytest.raises(ValueError, match="diversity_score"):
            InterpretabilityResult(score=0.5, diversity_score=1.5)
        with pytest.raises(ValueError, match="diversity_score"):
            InterpretabilityResult(score=0.5, diversity_score=math.nan)


class TestSpectralInterpretabilityMetric:
    def test_smooth_beats_checkerboard_and_diversity_semantics(self) -> None:
        metric = SpectralInterpretabilityMetric(hf_threshold=0.25, tv_threshold=0.35, device="cpu")
        assert metric.to("cpu") is metric

        smooth = _make_smooth_gradient_tensor(batch_size=3, height=64, width=64)
        checker = _make_checkerboard_tensor(batch_size=3, height=64, width=64, block_size=1)
        res_smooth = metric.evaluate(smooth, feature_id=10)
        res_checker = metric.evaluate(checker, feature_id=10)

        assert res_smooth.diagnostics.passed_tier_1 is True
        assert res_checker.diagnostics.passed_tier_1 is False
        assert res_smooth.score > 0.6
        assert res_smooth.score > res_checker.score
        assert res_smooth.diversity_score is not None and res_smooth.diversity_score > 0.0
        assert set(res_smooth.metrics.keys()) == {
            "spectral_score",
            "high_freq_ratio",
            "tv_ratio",
            "pixel_diversity",
        }

        single = metric.evaluate(smooth[:1])
        assert single.diversity_score == 0.0

        identical = metric.evaluate(smooth[:1].repeat(3, 1, 1, 1))
        assert identical.diversity_score == pytest.approx(0.0, abs=1e-6)

        with pytest.raises(ValueError, match="hf_threshold"):
            SpectralInterpretabilityMetric(hf_threshold=0.0)
        with pytest.raises(ValueError, match="tv_threshold"):
            SpectralInterpretabilityMetric(tv_threshold=-0.1)


class TestBuildInterpretabilityEvaluator:
    def test_factory_backends(self) -> None:
        ev_mock = build_interpretability_evaluator("mock", fixed_score=0.65, mock_tier=2)
        assert isinstance(ev_mock, MockInterpretabilityEvaluator)
        assert ev_mock.fixed_score == 0.65
        assert ev_mock.mock_tier == 2

        ev_spectral = build_interpretability_evaluator(
            "spectral",
            device="cpu",
            tier2_coherence_threshold=0.65,
        )
        assert isinstance(ev_spectral, SpectralInterpretabilityMetric)
        assert ev_spectral.device == "cpu"

        ev_t1 = build_interpretability_evaluator("tiered_t1", device="cpu")
        assert isinstance(ev_t1, TieredGatedInterpretabilityEvaluator)
        assert ev_t1.max_tier == 1

        ev_t2 = build_interpretability_evaluator("Tiered_T2", device="cpu")
        assert isinstance(ev_t2, TieredGatedInterpretabilityEvaluator)
        assert ev_t2.max_tier == 2

        ev_t3 = build_interpretability_evaluator("tiered_t3", device="cpu")
        assert isinstance(ev_t3, TieredGatedInterpretabilityEvaluator)
        assert ev_t3.max_tier == 3

        ev_tiered = build_interpretability_evaluator("tiered", device="cpu")
        assert isinstance(ev_tiered, TieredGatedInterpretabilityEvaluator)
        assert ev_tiered.max_tier == 3

    def test_mock_backend_accepts_common_tiered_kwargs(self) -> None:
        ev = build_interpretability_evaluator(
            "mock",
            vlm_model="claude-3-5-sonnet-20241022",
            tier1_hf_threshold=0.25,
            tier2_coherence_threshold=0.65,
            fixed_score=0.55,
        )
        assert isinstance(ev, MockInterpretabilityEvaluator)
        assert ev.evaluate(_make_smooth_gradient_tensor(2)).score == 0.55

    def test_hydra_target_mapping_and_device_to_propagation(self) -> None:
        target_path = f"{_CustomNoDeviceMetric.__module__}.{_CustomNoDeviceMetric.__qualname__}"
        custom = build_interpretability_evaluator(
            {"_target_": target_path, "bias": 0.65, "pixel_div": 0.22},
            device="cpu",
        )
        assert isinstance(custom, _CustomNoDeviceMetric)
        assert custom.bias == 0.65
        assert custom.evaluate(_make_smooth_gradient_tensor(2)).score == pytest.approx(0.65)

        tiered = TieredGatedInterpretabilityEvaluator(
            device="cpu",
            max_tier=2,
            dinov2_loader=lambda: _DummyBackbone(torch.ones(2, 8)),
        )
        _ = tiered.evaluate(_make_gaussian_blob_tensor(2))
        assert tiered._dinov2_model is not None
        assert tiered.to("cpu") is tiered
        assert tiered.device == "cpu"

        with pytest.raises(TypeError, match="InterpretabilityEvaluator"):
            build_interpretability_evaluator({"_target_": "builtins.dict", "a": 1})

        with pytest.raises(ValueError, match="_target_"):
            build_interpretability_evaluator({"foo": "bar"})

    def test_registry_register_and_list(self) -> None:
        assert "spectral" in list_interpretability_metrics()
        key = "_temp_custom_test_metric"
        try:
            register_interpretability_metric(key, _CustomNoDeviceMetric)
            assert key in list_interpretability_metrics()
            built = build_interpretability_evaluator(key, bias=0.81)
            assert isinstance(built, _CustomNoDeviceMetric)
            assert built.evaluate(_make_smooth_gradient_tensor(2)).score == pytest.approx(0.81)
        finally:
            METRIC_REGISTRY.pop(key, None)

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown interpretability evaluator backend"):
            build_interpretability_evaluator("nonexistent_backend")
