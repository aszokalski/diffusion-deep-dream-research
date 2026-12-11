from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import pickle
import time
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Sequence, cast

from diffusers import StableDiffusionPipeline  # pyright: ignore[reportPrivateImportUsage]
from lightning import Fabric
from loguru import logger
import numpy as np
from PIL import Image
from submodules.SAeUron.SAE.sae import Sae
import torch

from diffusion_deep_dream_research.config.config_schema import (
    DeepDreamStageConfig,
    EvolutionStageConfig,
    ExperimentConfig,
    Stage,
)
from diffusion_deep_dream_research.core.hooks.capture_hook import CaptureHook
from diffusion_deep_dream_research.core.model.hooked_model_wrapper import HookedModelWrapper
from diffusion_deep_dream_research.stages.s04_prior import remap_steering_schedule
from diffusion_deep_dream_research.stages.s05_deep_dream import (
    generate_deep_dreams_for_channel_timestep,
)
from diffusion_deep_dream_research.utils.heartbeat import HeartbeatReporter
from diffusion_deep_dream_research.utils.logging import setup_distributed_logging
from diffusion_deep_dream_research.utils.torch_utils import get_dtype

if TYPE_CHECKING:
    from diffusion_deep_dream_research.core.evolution.genome import WholePipelineGenome
    from diffusion_deep_dream_research.core.evolution.nsga2 import (
        EvolutionRunResult,
        Individual,
    )
    from diffusion_deep_dream_research.core.metrics.interpretability_metric import (
        InterpretabilityEvaluator,
        InterpretabilityResult,
    )


DEFAULT_SEEDS: tuple[int, ...] = (1024, 1111, 4359, 3248, 1026)


@dataclass
class TimestepAnalysisData:
    """Loaded outputs from `s02_timestep_analysis` for either raw or SAE channels."""

    frequency_in_top_k: np.ndarray
    sorted_timesteps: list[int]
    max_activation: np.ndarray
    active_timesteps: list[list[int]]
    activity_peaks: list[list[int]]


def resolve_stage_path(outputs_dir: str | Path, stage_dir: str | Path) -> Path:
    """Safely join `outputs_dir` and `stage_dir`, preserving absolute `stage_dir` paths."""
    target = Path(stage_dir)
    if target.is_absolute():
        return target
    return Path(outputs_dir) / target


def resolve_seeds(seeds: Optional[Sequence[int]], n_results: int) -> list[int]:
    """Return a deterministic list of exactly `n_results` integer seeds."""
    if n_results < 1:
        raise ValueError(f"n_results must be >= 1, got {n_results}")
    base = [int(s) for s in seeds] if seeds else list(DEFAULT_SEEDS)
    if len(base) >= n_results:
        return base[:n_results]
    result = list(base)
    for fallback in DEFAULT_SEEDS:
        if len(result) >= n_results:
            break
        if fallback not in result:
            result.append(fallback)
    next_seed = (max(result) + 1) if result else 1024
    while len(result) < n_results:
        result.append(next_seed)
        next_seed += 1
    return result


def load_timestep_analysis_data(
    analysis_dir: Path,
    *,
    use_sae: bool,
) -> TimestepAnalysisData:
    """Load `s02_timestep_analysis` outputs once for reuse across all genome evaluations."""
    suffix = "_sae" if use_sae else ""
    pkl_path = analysis_dir / f"frequency_in_top_k_sorted_timesteps_max_activation{suffix}.pkl"
    active_path = analysis_dir / f"active_timesteps{suffix}.json"
    peaks_path = analysis_dir / f"activity_peaks{suffix}.json"

    with open(pkl_path, "rb") as f:
        frequency_in_top_k, sorted_timesteps, max_activation = pickle.load(f)
    with open(active_path, "r", encoding="utf-8") as f:
        active_timesteps = json.load(f)
    with open(peaks_path, "r", encoding="utf-8") as f:
        activity_peaks = json.load(f)

    return TimestepAnalysisData(
        frequency_in_top_k=np.asarray(frequency_in_top_k),
        sorted_timesteps=[int(t) for t in sorted_timesteps],
        max_activation=np.asarray(max_activation),
        active_timesteps=[[int(t) for t in ch_ts] for ch_ts in active_timesteps],
        activity_peaks=[[int(t) for t in ch_ts] for ch_ts in activity_peaks],
    )


def select_evolution_channels(
    analysis_data: TimestepAnalysisData,
    *,
    explicit_channels: Optional[Sequence[int]],
    default_count: int = 4,
) -> list[int]:
    """Resolve explicit channel list or deterministically select top active channels."""
    n_channels = int(analysis_data.max_activation.shape[0])
    if explicit_channels is not None and len(explicit_channels) > 0:
        channels = [int(c) for c in explicit_channels]
        invalid = [c for c in channels if c < 0 or c >= n_channels]
        if invalid:
            raise ValueError(
                f"Requested channel indices out of bounds for n_channels={n_channels}: {invalid}"
            )
        return channels

    ranked = sorted(
        range(n_channels),
        key=lambda c: (
            len(analysis_data.activity_peaks[c]) > 0,
            len(analysis_data.active_timesteps[c]) > 0,
            float(analysis_data.frequency_in_top_k[c].sum()),
            float(analysis_data.max_activation[c].max()),
            -c,
        ),
        reverse=True,
    )
    active = [c for c in ranked if len(analysis_data.active_timesteps[c]) > 0]
    chosen = active[:default_count] if active else ranked[:default_count]
    if not chosen:
        raise RuntimeError("No channels available for evolutionary optimization.")
    return chosen


def select_deep_dream_timesteps(
    analysis_data: TimestepAnalysisData,
    channel: int,
    *,
    use_just_one_timestep: bool,
    max_train_timestep: int = 999,
) -> list[int]:
    """Select target optimization timestep(s) for Phase 2 DeepDream for a given channel."""
    raw_candidates: list[int] = list(analysis_data.activity_peaks[channel])
    if not raw_candidates:
        freq_row = analysis_data.frequency_in_top_k[channel]
        if len(analysis_data.sorted_timesteps) > 0 and float(np.sum(freq_row)) > 0.0:
            best_idx = int(np.argmax(freq_row))
            raw_candidates = [analysis_data.sorted_timesteps[best_idx]]
        elif analysis_data.active_timesteps[channel]:
            mid = len(analysis_data.active_timesteps[channel]) // 2
            raw_candidates = [analysis_data.active_timesteps[channel][mid]]
        elif analysis_data.sorted_timesteps:
            mid_idx = len(analysis_data.sorted_timesteps) // 2
            raw_candidates = [analysis_data.sorted_timesteps[mid_idx]]
        else:
            raw_candidates = [0]

    clamped = list(
        dict.fromkeys(max(0, min(int(ts), max_train_timestep)) for ts in raw_candidates)
    )
    return clamped[:1] if use_just_one_timestep else clamped


def decoded_array_to_pil_images(images: np.ndarray) -> list[Image.Image]:
    """Convert decoded float image arrays `(K, H, W, 3)` to safe uint8 PIL images."""
    pil_images: list[Image.Image] = []
    for arr in images:
        clean = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
        clean = np.clip(clean, 0.0, 1.0)
        pil_images.append(Image.fromarray((clean * 255.0).round().astype(np.uint8)))
    return pil_images


def build_horizontal_montage(images: Sequence[Image.Image]) -> Image.Image:
    """Assemble a sequence of PIL images side-by-side into a single RGB montage."""
    if not images:
        raise ValueError("Cannot build montage from empty image sequence.")
    rgb_images = [img.convert("RGB") for img in images]
    total_width = sum(img.width for img in rgb_images)
    max_height = max(img.height for img in rgb_images)
    montage = Image.new("RGB", (total_width, max_height))
    x_offset = 0
    for img in rgb_images:
        montage.paste(img, (x_offset, 0))
        x_offset += img.width
    return montage


def montage_to_png_bytes(images: Sequence[Image.Image]) -> bytes:
    """Serialize a horizontal PIL montage into compact PNG bytes."""
    montage = build_horizontal_montage(images)
    buf = io.BytesIO()
    montage.save(buf, format="PNG")
    return buf.getvalue()


def compute_tri_objectives(
    results: Sequence["InterpretabilityResult"],
    *,
    compute_cost: float,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Compute minimized NSGA-II tri-objective vector `(-interpretability, compute, -diversity)`.

    Diversity is `clip(1.0 - dinov2_coherence, 0.0, 1.0)` ONLY when Tier 2 was reached
    (`passed_tier_1 and tier_reached >= 2`); Tier 1 failures receive `0.0` diversity so
    high-frequency noise never gets rewarded for fake diversity.
    """
    if not results:
        return (0.0, float(compute_cost), 0.0), {
            "mean_interpretability": 0.0,
            "compute_cost": float(compute_cost),
            "mean_diversity": 0.0,
            "tier1_pass_rate": 0.0,
            "tier2_pass_rate": 0.0,
            "mean_spectral_score": 0.0,
            "mean_dinov2_coherence": 0.0,
        }

    interp_scores: list[float] = []
    diversities: list[float] = []
    t1_passes: list[float] = []
    t2_passes: list[float] = []
    spectral_scores: list[float] = []
    dinov2_scores: list[float] = []

    for res in results:
        diag = res.diagnostics
        interp_scores.append(float(res.score))
        t1_passes.append(1.0 if diag.passed_tier_1 else 0.0)
        t2_passes.append(1.0 if diag.passed_tier_2 else 0.0)
        spectral_scores.append(float(diag.spectral_score))

        explicit_div = getattr(res, "diversity_score", None)
        if explicit_div is not None:
            diversities.append(float(np.clip(float(explicit_div), 0.0, 1.0)))
            if diag.passed_tier_1 and diag.tier_reached >= 2:
                dinov2_scores.append(float(diag.dinov2_coherence))
        elif diag.passed_tier_1 and diag.tier_reached >= 2:
            dinov2_coh = float(diag.dinov2_coherence)
            dinov2_scores.append(dinov2_coh)
            diversities.append(float(np.clip(1.0 - dinov2_coh, 0.0, 1.0)))
        else:
            diversities.append(0.0)

    mean_interp = float(np.mean(interp_scores))
    mean_diversity = float(np.mean(diversities))
    objectives = (-mean_interp, float(compute_cost), -mean_diversity)
    summary = {
        "mean_interpretability": mean_interp,
        "compute_cost": float(compute_cost),
        "mean_diversity": mean_diversity,
        "tier1_pass_rate": float(np.mean(t1_passes)),
        "tier2_pass_rate": float(np.mean(t2_passes)),
        "mean_spectral_score": float(np.mean(spectral_scores)),
        "mean_dinov2_coherence": float(np.mean(dinov2_scores)) if dinov2_scores else 0.0,
    }
    return objectives, summary


def build_deep_dream_stage_config(
    deep_dream_overrides: dict[str, Any],
    *,
    use_sae_features: bool,
    see_through_schedule_noise: bool,
    use_just_one_timestep: bool,
    n_results: int,
    seeds: list[int],
    moment_penalty_weight: Optional[float] = None,
    range_penalty_threshold: float = 3.0,
    gradient_smoothing_kernel_size: int = 9,
) -> DeepDreamStageConfig:
    """Build a standalone `DeepDreamStageConfig` from genome overrides for in-process Phase 2."""
    resolved_moment = (
        float(moment_penalty_weight)
        if moment_penalty_weight is not None
        else (0.5 if use_sae_features else 0.0)
    )
    num_steps = max(1, int(deep_dream_overrides["num_steps"]))
    return DeepDreamStageConfig(
        name="deep_dream",
        timestep_analysis_results_dir=Path("."),
        prior_results_dir=Path("."),
        timesteps=["activity_peaks"],
        use_just_one_timestep=use_just_one_timestep,
        see_through_schedule_noise=see_through_schedule_noise,
        use_prior=True,
        total_variation_penalty_weight=float(
            deep_dream_overrides["total_variation_penalty_weight"]
        ),
        range_penalty_weight=float(deep_dream_overrides["range_penalty_weight"]),
        range_penalty_threshold=float(range_penalty_threshold),
        moment_penalty_weight=resolved_moment,
        gradient_smoothing_sigma_start=float(
            deep_dream_overrides["gradient_smoothing_sigma_start"]
        ),
        gradient_smoothing_sigma_end=float(deep_dream_overrides["gradient_smoothing_sigma_end"]),
        gradient_smoothing_kernel_size=int(gradient_smoothing_kernel_size),
        use_gradient_spectral_filtering=bool(
            deep_dream_overrides["use_gradient_spectral_filtering"]
        ),
        jitter_max=int(deep_dream_overrides["jitter_max"]),
        rotate_max=float(deep_dream_overrides["rotate_max"]),
        scale_max=float(deep_dream_overrides["scale_max"]),
        num_steps=num_steps,
        learning_rate=float(deep_dream_overrides["learning_rate"]),
        seeds=list(seeds),
        n_results=int(n_results),
        log_every_n_steps=max(num_steps + 1, 1000),
        intermediate_opt_results_every_n_steps=0,
    )


def build_evaluator_from_stage_config(
    stage_config: EvolutionStageConfig,
    *,
    device: str | torch.device,
) -> "InterpretabilityEvaluator":
    """Instantiate the configured interpretability evaluator backend from stage config."""
    from diffusion_deep_dream_research.core.metrics.interpretability_metric import (
        build_interpretability_evaluator,
    )

    raw_backend = stage_config.evaluator_backend
    backend = (
        raw_backend.strip().lower()
        if raw_backend is not None and raw_backend.strip()
        else "tiered_t2"
    )
    if backend == "mock":
        return build_interpretability_evaluator("mock")
    return build_interpretability_evaluator(
        backend,
        vlm_model=stage_config.vlm_model,
        device=str(device),
        tier1_hf_threshold=stage_config.tier1_hf_threshold,
        tier2_coherence_threshold=stage_config.tier2_coherence_threshold,
    )


def build_evaluator_from_config(
    config: ExperimentConfig,
    *,
    device: str | torch.device,
) -> "InterpretabilityEvaluator":
    """Instantiate the interpretability metric from ``config.metric`` or legacy override.

    Precedence:
    1. Explicit ``stages.evolution.evaluator_backend`` when set (backward compatibility).
    2. Top-level Hydra ``config.metric`` mapping (``conf/metric/*.yaml`` via ``_target_``).
    3. Default fallback (``tiered_t2``).
    """
    from diffusion_deep_dream_research.core.metrics.interpretability_metric import (
        build_interpretability_evaluator,
    )

    stage_config = cast(EvolutionStageConfig, config.stage_config)
    raw_backend = stage_config.evaluator_backend
    if raw_backend is not None and raw_backend.strip():
        return build_evaluator_from_stage_config(stage_config, device=device)
    if config.metric:
        return build_interpretability_evaluator(config.metric, device=str(device))
    return build_evaluator_from_stage_config(stage_config, device=device)


def evaluate_genome_on_model(
    *,
    genome: "WholePipelineGenome",
    model_wrapper: HookedModelWrapper,
    analysis_data: TimestepAnalysisData,
    channels: Sequence[int],
    use_sae_features: bool,
    n_results: int,
    seeds: Sequence[int],
    evaluator: "InterpretabilityEvaluator",
    max_prior_steps: Optional[int] = None,
    max_deep_dream_steps: Optional[int] = None,
    use_just_one_timestep: bool = True,
    see_through_schedule_noise: bool = True,
    moment_penalty_weight: Optional[float] = None,
    range_penalty_threshold: float = 3.0,
    gradient_smoothing_kernel_size: int = 9,
    tmp_eval_dir: Optional[Path] = None,
    heartbeat: Optional[HeartbeatReporter] = None,
) -> tuple[tuple[float, float, float], dict[str, Any], dict[int, list[Image.Image]]]:
    """Evaluate one `WholePipelineGenome` in-process across Phase 1 -> Phase 2."""
    t0 = time.monotonic()
    resolved_seeds = resolve_seeds(seeds, n_results)
    overrides = genome.to_stage_overrides(
        sae=use_sae_features,
        max_num_steps=max_deep_dream_steps,
        max_prior_steps=max_prior_steps,
    )
    prior_ov = overrides["prior"]
    dd_ov = overrides["deep_dream"]

    if use_sae_features and "steer_strength_scale_sae" in prior_ov:
        steer_strength = float(prior_ov["steer_strength_scale_sae"])
    else:
        steer_strength = float(prior_ov["steer_strength_scale"])
    prior_timesteps_mode = str(prior_ov["timesteps"])
    guidance_scale = float(prior_ov["guidance_scale"])
    prior_steps = max(1, int(prior_ov["num_inference_steps"]))

    dd_stage_cfg = build_deep_dream_stage_config(
        dd_ov,
        use_sae_features=use_sae_features,
        see_through_schedule_noise=see_through_schedule_noise,
        use_just_one_timestep=use_just_one_timestep,
        n_results=n_results,
        seeds=resolved_seeds,
        moment_penalty_weight=moment_penalty_weight,
        range_penalty_threshold=range_penalty_threshold,
        gradient_smoothing_kernel_size=gradient_smoothing_kernel_size,
    )

    pipe = model_wrapper.pipe_adapter.pipe
    pipe.scheduler.set_timesteps(prior_steps)
    active_scheduler_timesteps = [int(t) for t in pipe.scheduler.timesteps.tolist()]
    max_train_timestep = int(getattr(pipe.scheduler.config, "num_train_timesteps", 1000)) - 1
    activation_type = (
        CaptureHook.ActivationType.ENCODED if use_sae_features else CaptureHook.ActivationType.RAW
    )
    eval_dir = tmp_eval_dir if tmp_eval_dir is not None else Path(".")

    all_results: list["InterpretabilityResult"] = []
    channel_images: dict[int, list[Image.Image]] = {}
    per_channel_meta: dict[str, Any] = {}

    for channel in channels:
        if prior_timesteps_mode == "active_timesteps":
            target_steer_timesteps = analysis_data.active_timesteps[channel]
        elif prior_timesteps_mode == "activity_peaks":
            target_steer_timesteps = (
                analysis_data.activity_peaks[channel] or analysis_data.active_timesteps[channel]
            )
        elif prior_timesteps_mode == "all_timesteps":
            target_steer_timesteps = analysis_data.sorted_timesteps
        else:
            raise ValueError(f"Unsupported steer_timesteps_mode: {prior_timesteps_mode}")

        strength_map, remapped_timesteps = remap_steering_schedule(
            sorted_timesteps=analysis_data.sorted_timesteps,
            max_activation_channel=analysis_data.max_activation[channel],
            target_timesteps=target_steer_timesteps,
            steer_strength=steer_strength,
            active_scheduler_timesteps=active_scheduler_timesteps,
        )

        with torch.no_grad():
            priors = model_wrapper.steer(
                channel=channel,
                strength=strength_map,
                timesteps=remapped_timesteps,
                n_results=n_results,
                seeds=resolved_seeds,
                output_type="latent",
                guidance_scale=guidance_scale,
                num_inference_steps=prior_steps,
            ).detach()

        dd_timesteps = select_deep_dream_timesteps(
            analysis_data,
            channel,
            use_just_one_timestep=use_just_one_timestep,
            max_train_timestep=max_train_timestep,
        )

        ch_scores: list[dict[str, Any]] = []
        for ts in dd_timesteps:
            final_latents, step_stats = generate_deep_dreams_for_channel_timestep(
                stage_config=dd_stage_cfg,
                model_wrapper=model_wrapper,
                channel=channel,
                timestep=ts,
                activation_type=activation_type,
                priors=priors,
                output_dir=eval_dir,
                heartbeat=heartbeat,
            )

            detached_latents = final_latents.detach()
            had_non_finite = not bool(torch.isfinite(detached_latents).all().item())
            if had_non_finite:
                detached_latents = torch.nan_to_num(
                    detached_latents, nan=0.0, posinf=3.0, neginf=-3.0
                )

            with torch.no_grad():
                decoded = model_wrapper.decode_latents(detached_latents)
            pil_images = decoded_array_to_pil_images(decoded)
            channel_images[int(channel)] = pil_images

            eval_result = evaluator.evaluate(pil_images, feature_id=channel)
            all_results.append(eval_result)

            diag = eval_result.diagnostics
            if hasattr(eval_result, "resolved_diversity_score"):
                div_score = float(eval_result.resolved_diversity_score())
            elif getattr(eval_result, "diversity_score", None) is not None:
                div_score = float(eval_result.diversity_score)
            elif diag.passed_tier_1 and diag.tier_reached >= 2:
                div_score = float(np.clip(1.0 - float(diag.dinov2_coherence), 0.0, 1.0))
            else:
                div_score = 0.0

            ch_entry: dict[str, Any] = {
                "timestep": int(ts),
                "score": float(eval_result.score),
                "diversity_score": div_score,
                "tier_reached": int(diag.tier_reached),
                "passed_tier_1": bool(diag.passed_tier_1),
                "passed_tier_2": bool(diag.passed_tier_2),
                "spectral_score": float(diag.spectral_score),
                "high_freq_ratio": float(diag.high_freq_ratio),
                "tv_ratio": float(diag.tv_ratio),
                "dinov2_coherence": float(diag.dinov2_coherence),
                "had_non_finite_latents": had_non_finite,
                "final_activation": float(step_stats.get("activation", 0.0)),
                "final_total_loss": float(step_stats.get("total_loss", 0.0)),
            }
            extra_metrics = getattr(eval_result, "metrics", None)
            if extra_metrics:
                ch_entry["metrics"] = dict(extra_metrics)
            ch_scores.append(ch_entry)

        per_channel_meta[str(channel)] = ch_scores

    objectives, summary_metrics = compute_tri_objectives(
        all_results,
        compute_cost=genome.estimate_compute_cost(),
    )
    metadata: dict[str, Any] = {
        **summary_metrics,
        "effective_prior_steps": prior_steps,
        "effective_deep_dream_steps": dd_stage_cfg.num_steps,
        "eval_duration_sec": round(time.monotonic() - t0, 3),
        "per_channel": per_channel_meta,
    }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return objectives, metadata, channel_images


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _load_model_wrapper_once(
    config: ExperimentConfig,
    *,
    use_sae_features: bool,
    device: torch.device,
) -> HookedModelWrapper:
    """Load SD 1.4 + optional SAeUron SAE once and freeze weights for gradient ascent."""
    dtype = get_dtype()
    logger.info(f"Loading StableDiffusionPipeline once from {config.model_to_analyse.path}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        config.model_to_analyse.path,
        torch_dtype=dtype,
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=config.infrastructure_name != "local")

    for param in pipe.unet.parameters():
        param.requires_grad_(False)
    for param in pipe.vae.parameters():
        param.requires_grad_(False)
    if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
        for param in pipe.text_encoder.parameters():
            param.requires_grad_(False)

    if use_sae_features:
        sae_path = f"{config.sae.path}/unet.{config.target_layer_name}"
        logger.info(f"Loading SAeUron SAE once from {sae_path}...")
        sae_model = Sae.load_from_disk(path=sae_path, device=device, decoder=True)
        for param in sae_model.parameters():
            param.requires_grad_(False)
        model_wrapper = HookedModelWrapper.from_sae(
            pipe=pipe,
            target_layer_name=config.target_layer_name,
            sae=sae_model,
        )
    else:
        model_wrapper = HookedModelWrapper.from_layer(
            pipe=pipe,
            target_layer_name=config.target_layer_name,
        )

    model_wrapper.eval()
    return model_wrapper


def _serialize_knee_point(
    knee: "Individual",
    *,
    use_sae_features: bool,
    max_deep_dream_steps: Optional[int],
    max_prior_steps: Optional[int],
) -> dict[str, Any]:
    return {
        "individual_id": int(knee.individual_id),
        "generation": int(knee.generation),
        "rank": int(knee.rank),
        "crowding_distance": float(knee.crowding_distance),
        "objectives": [float(v) for v in knee.objectives],
        "interpretability_score": float(-knee.objectives[0]),
        "compute_cost": float(knee.objectives[1]),
        "diversity_score": float(-knee.objectives[2]),
        "genome": knee.genome.to_dict(),
        "stage_overrides": knee.genome.to_stage_overrides(
            sae=use_sae_features,
            max_num_steps=max_deep_dream_steps,
            max_prior_steps=max_prior_steps,
        ),
        "metadata": knee.metadata,
    }


def run_evolution(
    config: ExperimentConfig,
    *,
    pipeline_evaluator_fn: Optional[
        Callable[
            ["WholePipelineGenome", int, int],
            tuple[tuple[float, float, float], dict[str, Any]]
            | tuple[tuple[float, float, float], dict[str, Any], dict[int, list[Image.Image]]],
        ]
    ] = None,
    evaluator: Optional["InterpretabilityEvaluator"] = None,
    output_dir: Optional[Path] = None,
) -> "EvolutionRunResult":
    """Execute Stage 2 whole-pipeline NSGA-II evolutionary hyperparameter optimization."""
    from diffusion_deep_dream_research.core.evolution.nsga2 import (
        NSGA2Config,
        NSGA2Optimizer,
        select_knee_point,
    )

    stage_start = time.monotonic()
    stage_config = cast(EvolutionStageConfig, config.stage_config)
    run_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    run_dir.mkdir(parents=True, exist_ok=True)
    heartbeat = HeartbeatReporter.from_config(config)

    fabric: Optional[Fabric] = None
    channels: list[int] = []
    eval_callback: Callable[
        ["WholePipelineGenome", int, int],
        tuple[tuple[float, float, float], dict[str, Any]]
        | tuple[tuple[float, float, float], dict[str, Any], dict[int, list[Image.Image]]],
    ]

    if pipeline_evaluator_fn is not None:
        explicit = (
            stage_config.channels_sae if stage_config.use_sae_features else stage_config.channels
        )
        channels = [int(c) for c in explicit] if explicit else []
        metric_name = (
            getattr(evaluator, "name", evaluator.__class__.__name__)
            if evaluator is not None
            else (
                stage_config.evaluator_backend
                or str(config.metric.get("_target_", "pipeline_evaluator_fn"))
            )
        )
        eval_callback = pipeline_evaluator_fn
    else:
        logger.info("Starting Fabric for Stage 2 evolutionary tuning...")
        fabric = Fabric(
            accelerator=config.fabric.accelerator,
            devices=config.fabric.devices,
            strategy=config.fabric.strategy,
        )
        fabric.launch()
        setup_distributed_logging(fabric.global_rank)

        if fabric.global_rank != 0:
            logger.info(
                f"Rank {fabric.global_rank}: waiting at barrier while rank 0 runs evolution."
            )
            fabric.barrier()
            raise RuntimeError("Non-zero rank does not return EvolutionRunResult.")

        analysis_dir = resolve_stage_path(
            config.outputs_dir,
            stage_config.timestep_analysis_results_dir,
        )
        logger.info(f"Loading timestep analysis data from {analysis_dir}...")
        analysis_data = load_timestep_analysis_data(
            analysis_dir,
            use_sae=stage_config.use_sae_features,
        )
        explicit = (
            stage_config.channels_sae if stage_config.use_sae_features else stage_config.channels
        )
        channels = select_evolution_channels(analysis_data, explicit_channels=explicit)
        resolved_seeds = resolve_seeds(stage_config.seeds, stage_config.n_results)
        logger.info(
            f"Stage 2 evolution target channels (sae={stage_config.use_sae_features}): "
            f"{channels} | n_results={stage_config.n_results} | seeds={resolved_seeds}"
        )

        model_wrapper = _load_model_wrapper_once(
            config,
            use_sae_features=stage_config.use_sae_features,
            device=fabric.device,
        )
        active_evaluator = (
            evaluator
            if evaluator is not None
            else build_evaluator_from_config(config, device=fabric.device)
        )
        metric_name = getattr(active_evaluator, "name", active_evaluator.__class__.__name__)

        base_dd_cfg = config.stages.get(Stage.deep_dream)
        moment_penalty_weight: Optional[float] = None
        range_penalty_threshold = 3.0
        gradient_smoothing_kernel_size = 9
        if isinstance(base_dd_cfg, DeepDreamStageConfig):
            if stage_config.use_sae_features and base_dd_cfg.moment_penalty_weight_sae is not None:
                moment_penalty_weight = float(base_dd_cfg.moment_penalty_weight_sae)
            else:
                moment_penalty_weight = float(base_dd_cfg.moment_penalty_weight)
            range_penalty_threshold = float(base_dd_cfg.range_penalty_threshold)
            gradient_smoothing_kernel_size = int(base_dd_cfg.gradient_smoothing_kernel_size)

        def _model_eval_callback(
            genome: "WholePipelineGenome",
            generation: int,
            individual_id: int,
        ) -> tuple[tuple[float, float, float], dict[str, Any], dict[int, list[Image.Image]]]:
            logger.info(
                f"[Evolution] Evaluating gen={generation} ind={individual_id} "
                f"(prior_steps={genome.prior_num_inference_steps}, dd_steps={genome.num_steps}, "
                f"lr={genome.learning_rate:.4g}, steer={genome.steer_strength_scale_sae:.1f})"
            )
            return evaluate_genome_on_model(
                genome=genome,
                model_wrapper=model_wrapper,
                analysis_data=analysis_data,
                channels=channels,
                use_sae_features=stage_config.use_sae_features,
                n_results=stage_config.n_results,
                seeds=resolved_seeds,
                evaluator=active_evaluator,
                max_prior_steps=stage_config.max_prior_steps,
                max_deep_dream_steps=stage_config.max_deep_dream_steps,
                use_just_one_timestep=stage_config.use_just_one_timestep,
                see_through_schedule_noise=stage_config.see_through_schedule_noise,
                moment_penalty_weight=moment_penalty_weight,
                range_penalty_threshold=range_penalty_threshold,
                gradient_smoothing_kernel_size=gradient_smoothing_kernel_size,
                tmp_eval_dir=run_dir / "_tmp_eval",
                heartbeat=heartbeat,
            )

        eval_callback = _model_eval_callback

    image_cache: dict[int, dict[int, bytes]] = {}

    def tracked_evaluate(
        genome: "WholePipelineGenome",
        generation: int,
        individual_id: int,
    ) -> tuple[tuple[float, float, float], dict[str, Any]]:
        eval_out = eval_callback(genome, generation, individual_id)
        if len(eval_out) == 3:
            objectives, metadata, ch_images = eval_out
            if stage_config.save_pareto_images and ch_images:
                image_cache[individual_id] = {
                    int(ch): montage_to_png_bytes(imgs)
                    for ch, imgs in ch_images.items()
                    if imgs
                }
        else:
            objectives, metadata = eval_out

        heartbeat.touch(
            note=f"evolution:gen_{generation}:ind_{individual_id}",
            force=True,
        )
        return objectives, metadata

    nsga2_config = NSGA2Config(
        population_size=stage_config.population_size,
        num_generations=stage_config.num_generations,
        seed=stage_config.seed,
        crossover_operator=cast(
            Literal["rotated_de", "pcx", "sbx"],
            stage_config.crossover_operator,
        ),
        include_default_seed=True,
    )
    optimizer = NSGA2Optimizer(nsga2_config)
    history_path = run_dir / "history.jsonl"
    result = optimizer.run(
        tracked_evaluate,
        history_path=history_path,
        resume=stage_config.resume,
    )

    pareto_sorted = sorted(result.pareto_front, key=lambda ind: float(ind.objectives[0]))
    knee_point = (
        result.knee_point
        if result.knee_point is not None
        else select_knee_point(pareto_sorted)
    )

    saved_pareto_images: list[str] = []
    if stage_config.save_pareto_images:
        images_dir = run_dir / "pareto_images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for ind in pareto_sorted:
            cached = image_cache.get(ind.individual_id, {})
            for ch, png_bytes in sorted(cached.items()):
                img_path = images_dir / f"pareto_ind_{ind.individual_id:04d}_ch_{ch:04d}.png"
                img_path.write_bytes(png_bytes)
                saved_pareto_images.append(str(img_path.relative_to(run_dir)))

        knee_cached = image_cache.get(knee_point.individual_id, {})
        for ch, png_bytes in sorted(knee_cached.items()):
            knee_path = images_dir / f"knee_point_ch_{ch:04d}.png"
            knee_path.write_bytes(png_bytes)
            saved_pareto_images.append(str(knee_path.relative_to(run_dir)))

    pareto_payload = [ind.to_dict() for ind in pareto_sorted]
    knee_payload = _serialize_knee_point(
        knee_point,
        use_sae_features=stage_config.use_sae_features,
        max_deep_dream_steps=stage_config.max_deep_dream_steps,
        max_prior_steps=stage_config.max_prior_steps,
    )
    duration_sec = round(time.monotonic() - stage_start, 2)
    metric_dict = dict(config.metric) if config.metric else {}
    effective_backend = (
        stage_config.evaluator_backend
        or (str(metric_dict["_target_"]) if "_target_" in metric_dict else None)
        or "tiered_t2"
    )
    summary_payload = {
        "experiment_name": config.experiment_name,
        "use_sae_features": stage_config.use_sae_features,
        "channels": channels,
        "evaluator_backend": effective_backend,
        "metric_name": metric_name,
        "metric_config": metric_dict,
        "crossover_operator": stage_config.crossover_operator,
        "population_size": stage_config.population_size,
        "num_generations": stage_config.num_generations,
        "seed": stage_config.seed,
        "max_prior_steps": stage_config.max_prior_steps,
        "max_deep_dream_steps": stage_config.max_deep_dream_steps,
        "total_evaluations": int(result.total_evaluations),
        "pareto_front_size": len(pareto_sorted),
        "hypervolume_by_generation": [float(hv) for hv in result.hypervolume_by_generation],
        "knee_point": knee_payload,
        "pareto_images": saved_pareto_images,
        "duration_sec": duration_sec,
    }

    _write_json_atomic(run_dir / "pareto_front.json", pareto_payload)
    _write_json_atomic(run_dir / "knee_point_genome.json", knee_payload)
    _write_json_atomic(run_dir / "evolution_summary.json", summary_payload)

    if fabric is not None and fabric.world_size > 1:
        fabric.barrier()

    logger.info(
        f"Stage 2 evolution complete in {duration_sec}s: "
        f"evaluations={result.total_evaluations}, pareto_front={len(pareto_sorted)}, "
        f"knee_interp={knee_payload['interpretability_score']:.4f}, "
        f"knee_compute={knee_payload['compute_cost']:.1f}"
    )
    return result
