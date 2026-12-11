import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import hydra
import main as main_entrypoint
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
import torch
import torch.nn as nn

from diffusion_deep_dream_research.config.config_schema import (
    EvolutionStageConfig,
    ExperimentConfig,
    PriorStageConfig,
    Stage,
    Timesteps,
    register_configs,
)
from diffusion_deep_dream_research.core.metrics import (
    BaseInterpretabilityMetric,
    InterpretabilityResult,
    MockInterpretabilityEvaluator,
    SpectralInterpretabilityMetric,
    TieredGatedInterpretabilityEvaluator,
)
from diffusion_deep_dream_research.core.model.hooked_model_wrapper import HookedModelWrapper
from diffusion_deep_dream_research.stages.s04_prior import remap_steering_schedule
from diffusion_deep_dream_research.stages.s08_evolution import (
    TimestepAnalysisData,
    build_deep_dream_stage_config,
    build_evaluator_from_config,
    build_horizontal_montage,
    compute_tri_objectives,
    decoded_array_to_pil_images,
    evaluate_genome_on_model,
    montage_to_png_bytes,
    resolve_seeds,
    resolve_stage_path,
    run_evolution,
    select_deep_dream_timesteps,
    select_evolution_channels,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = str(REPO_ROOT / "conf")


class _CustomStage2Metric(BaseInterpretabilityMetric):
    """Non-tiered custom metric subclass without `device` in `__init__`."""

    def __init__(self, bias: float = 0.81, custom_div: float = 0.42) -> None:
        self.bias = float(bias)
        self.custom_div = float(custom_div)

    def evaluate(self, images, feature_id=None) -> InterpretabilityResult:
        del images, feature_id
        return InterpretabilityResult(
            score=self.bias,
            diversity_score=self.custom_div,
            metrics={"custom": 1.5},
        )

def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


HAS_SIBLING_PACKAGES = _module_available(
    "diffusion_deep_dream_research.core.evolution.nsga2"
) and _module_available("diffusion_deep_dream_research.core.metrics.interpretability_metric")


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("infra", ["brev", "local", "athena"])
def test_hydra_composition_evolution_stage_all_infras(infra, monkeypatch):
    monkeypatch.setenv("PLG_GROUPS_STORAGE", "/tmp/plg")
    register_configs()
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "stage=evolution",
                f"infrastructure={infra}",
                "stages.evolution.timestep_analysis_results_dir=exp/Stage.timestep_analysis/2026-01-01/00-00-00",
                "stages.evolution.population_size=6",
                "stages.evolution.num_generations=3",
                "stages.evolution.channels_sae=[5081,1110]",
                "stages.evolution.max_prior_steps=15",
                "stages.evolution.max_deep_dream_steps=12",
            ],
        )
    obj = OmegaConf.to_object(cfg)
    assert isinstance(obj, ExperimentConfig)
    assert obj.stage == Stage.evolution
    assert isinstance(obj.stage_config, EvolutionStageConfig)
    assert obj.stage_config.population_size == 6
    assert obj.stage_config.num_generations == 3
    assert obj.stage_config.channels_sae == [5081, 1110]
    assert obj.stage_config.max_prior_steps == 15
    assert obj.stage_config.max_deep_dream_steps == 12
    assert main_entrypoint.stages[Stage.evolution] is run_evolution


def test_prior_config_defaults_preserve_stage1_parity_and_standalone_overrides(monkeypatch):
    monkeypatch.setenv("BREV_DATA_ROOT", "/tmp/brev_decouple")
    register_configs()
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_default = hydra.compose(
            config_name="config",
            overrides=["stage=prior", "infrastructure=brev"],
        )
    obj_default = OmegaConf.to_object(cfg_default)
    assert isinstance(obj_default, ExperimentConfig)
    assert isinstance(obj_default.stage_config, PriorStageConfig)
    assert obj_default.stage_config.guidance_scale == 1.0
    assert obj_default.stage_config.num_inference_steps is None
    assert obj_default.stage_config.timesteps == Timesteps.active_timesteps
    assert obj_default.stage_config.steer_strength_scale == 50
    assert obj_default.stage_config.steer_strength_scale_sae == 500

    # Standalone stage invocations with explicit path overrides across s01-s06 + evolution
    standalone_cases = [
        ("capture", ["stages.capture.dev_n_prompts=1"]),
        ("timestep_analysis", ["stages.timestep_analysis.capture_results_dir=exp/cap"]),
        ("plots", ["stages.plots.timestep_analysis_results_dir=exp/ts"]),
        (
            "prior",
            [
                "stages.prior.timestep_analysis_results_dir=exp/ts",
                "stages.prior.timesteps=activity_peaks",
                "stages.prior.guidance_scale=5.0",
                "stages.prior.num_inference_steps=20",
            ],
        ),
        (
            "deep_dream",
            [
                "stages.deep_dream.timestep_analysis_results_dir=exp/ts",
                "stages.deep_dream.prior_results_dir=exp/prior",
            ],
        ),
        (
            "representation",
            [
                "stages.representation.timestep_analysis_results_dir=exp/ts",
                "stages.representation.prior_results_dir=exp/prior",
                "stages.representation.deep_dream_results_dir_noise=exp/dd",
            ],
        ),
        ("evolution", ["stages.evolution.timestep_analysis_results_dir=/abs/exp/ts"]),
    ]
    for stage_name, overrides in standalone_cases:
        with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
            cfg = hydra.compose(
                config_name="config",
                overrides=[f"stage={stage_name}", "infrastructure=brev", *overrides],
            )
        obj = OmegaConf.to_object(cfg)
        assert isinstance(obj, ExperimentConfig)
        assert obj.stage.value == stage_name


def _make_tiny_hooked_wrapper():
    captured_calls: list[dict] = []

    class TinyScheduler:
        def __init__(self):
            self.config = SimpleNamespace(num_train_timesteps=1000)
            self.timesteps = torch.tensor([900, 600, 300, 100], dtype=torch.long)

        def set_timesteps(self, num_inference_steps: int):
            self.timesteps = torch.linspace(950, 1, steps=num_inference_steps).long()

        def add_noise(self, *, original_samples, noise, timesteps):
            del timesteps
            return original_samples + 0.01 * noise

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, kernel_size=1)
            self.dtype = torch.float32

        def forward(self, sample, timestep, encoder_hidden_states, **kwargs):
            del timestep, encoder_hidden_states, kwargs
            return self.conv(sample)

    class TinyPipe:
        def __init__(self):
            self.device = torch.device("cpu")
            self.unet = TinyUNet()
            self.scheduler = TinyScheduler()
            self.vae = SimpleNamespace(
                dtype=torch.float32,
                config=SimpleNamespace(scaling_factor=1.0),
                decode=lambda x: SimpleNamespace(sample=torch.tanh(x[:, :3])),
            )

        def encode_prompt(self, *, prompt, device, num_images_per_prompt, **_kwargs):
            del prompt
            emb = torch.zeros(num_images_per_prompt, 4, device=device)
            return emb, emb

        def __call__(self, **kwargs):
            captured_calls.append(kwargs)
            num_steps = kwargs.get("num_inference_steps")
            if num_steps is not None:
                self.scheduler.set_timesteps(num_steps)
            z = torch.ones(len(kwargs["prompt"]), 4, 16, 16)
            for t in self.scheduler.timesteps:
                z = self.unet(z, t, None)
            return SimpleNamespace(images=z)

    tiny_pipe = TinyPipe()
    wrapper = HookedModelWrapper.from_layer(
        pipe=tiny_pipe,  # type: ignore[arg-type]
        target_layer_name="conv",
    )
    return wrapper, captured_calls


def test_hooked_model_wrapper_steer_backward_compat_and_extensions():
    wrapper, captured_calls = _make_tiny_hooked_wrapper()
    sched_steps = [int(t) for t in wrapper.pipe_adapter.pipe.scheduler.timesteps.tolist()]
    strength = {t: 1.0 for t in sched_steps}

    # Default Stage 1 signature: guidance_scale=1.0 and NO num_inference_steps kwarg
    out_default = wrapper.steer(
        channel=1,
        strength=strength,
        timesteps=[sched_steps[0]],
        n_results=2,
        seeds=[1024, 1111],
        output_type="latent",
    )
    assert out_default.shape == (2, 4, 16, 16)
    assert captured_calls[-1]["guidance_scale"] == 1.0
    assert "num_inference_steps" not in captured_calls[-1]

    # Stage 2 extended signature: custom guidance_scale and num_inference_steps
    wrapper.pipe_adapter.pipe.scheduler.set_timesteps(18)
    sched_18 = [int(t) for t in wrapper.pipe_adapter.pipe.scheduler.timesteps.tolist()]
    out_ext = wrapper.steer(
        channel=1,
        strength={t: 2.0 for t in sched_18},
        timesteps=[sched_18[0]],
        n_results=2,
        seeds=[1024, 1111],
        output_type="latent",
        guidance_scale=6.5,
        num_inference_steps=18,
    )
    assert out_ext.shape == (2, 4, 16, 16)
    assert captured_calls[-1]["guidance_scale"] == 6.5
    assert captured_calls[-1]["num_inference_steps"] == 18


def test_evaluate_genome_on_model_in_process_cpu(tmp_path):
    """Run real Phase 1 (steer + remap) -> Phase 2 (s05_deep_dream) on CPU."""
    wrapper, _ = _make_tiny_hooked_wrapper()
    analysis_data = TimestepAnalysisData(
        frequency_in_top_k=np.ones((4, 3), dtype=np.float32),
        sorted_timesteps=[100, 500, 900],
        max_activation=np.ones((4, 3), dtype=np.float32) * 2.0,
        active_timesteps=[[100, 500, 900] for _ in range(4)],
        activity_peaks=[[500] for _ in range(4)],
    )

    class StubGenome:
        prior_num_inference_steps = 20
        num_steps = 40

        def estimate_compute_cost(self) -> float:
            return float(self.prior_num_inference_steps * 0.5 + self.num_steps)

        def to_stage_overrides(
            self, *, sae=True, max_num_steps=None, max_prior_steps=None
        ) -> dict:
            prior_key = "steer_strength_scale_sae" if sae else "steer_strength_scale"
            return {
                "prior": {
                    prior_key: 25.0,
                    "timesteps": "activity_peaks",
                    "guidance_scale": 3.0,
                    "num_inference_steps": min(
                        self.prior_num_inference_steps,
                        max_prior_steps or self.prior_num_inference_steps,
                    ),
                },
                "deep_dream": {
                    "learning_rate": 0.05,
                    "num_steps": min(self.num_steps, max_num_steps or self.num_steps),
                    "jitter_max": 1,
                    "rotate_max": 5.0,
                    "scale_max": 1.1,
                    "use_gradient_spectral_filtering": True,
                    "gradient_smoothing_sigma_start": 0.5,
                    "gradient_smoothing_sigma_end": 0.0,
                    "total_variation_penalty_weight": 0.5,
                    "range_penalty_weight": 0.5,
                },
            }

    class StubEvaluator:
        def evaluate(self, images, feature_id=None):
            assert len(images) == 2 and all(isinstance(im, Image.Image) for im in images)
            return SimpleNamespace(
                score=0.72,
                diagnostics=SimpleNamespace(
                    tier_reached=2,
                    passed_tier_1=True,
                    passed_tier_2=True,
                    spectral_score=0.88,
                    high_freq_ratio=0.09,
                    tv_ratio=0.14,
                    dinov2_coherence=0.70,
                    feature_id=feature_id,
                ),
            )

    objectives, meta, ch_images = evaluate_genome_on_model(
        genome=StubGenome(),  # type: ignore[arg-type]
        model_wrapper=wrapper,
        analysis_data=analysis_data,
        channels=[1, 2],
        use_sae_features=False,
        n_results=2,
        seeds=[1024, 1111],
        evaluator=StubEvaluator(),  # type: ignore[arg-type]
        max_prior_steps=4,
        max_deep_dream_steps=2,
        tmp_eval_dir=tmp_path / "tmp_eval",
    )
    assert objectives == pytest.approx((-0.72, 50.0, -0.30))
    assert set(ch_images.keys()) == {1, 2}
    assert meta["effective_prior_steps"] == 4
    assert meta["effective_deep_dream_steps"] == 2
    assert meta["tier1_pass_rate"] == 1.0


def test_remap_steering_schedule_exact_coarse_and_peaks():
    sorted_ts = list(range(1, 1000, 20))  # 50 steps: 1, 21, ..., 981
    max_act = np.linspace(1.0, 5.0, len(sorted_ts))

    # 1. Stage 1 parity on matching 50-step active interval
    active_interval = list(range(200, 401))
    strength_map, remapped = remap_steering_schedule(
        sorted_timesteps=sorted_ts,
        max_activation_channel=max_act,
        target_timesteps=active_interval,
        steer_strength=10.0,
        active_scheduler_timesteps=list(reversed(sorted_ts)),
    )
    expected_exact = [t for t in reversed(sorted_ts) if 200 <= t <= 400]
    assert remapped == expected_exact
    for t in remapped:
        idx = sorted_ts.index(t)
        assert strength_map[t] == pytest.approx(float(max_act[idx]) * 10.0)

    # 2. Coarse 15-step schedule: no KeyError and non-empty steering on narrow interval & peaks
    coarse_sched = [934, 867, 801, 734, 667, 601, 534, 467, 401, 334, 267, 201, 134, 67, 1]
    strength_coarse, remapped_all = remap_steering_schedule(
        sorted_timesteps=sorted_ts,
        max_activation_channel=max_act,
        target_timesteps=sorted_ts,
        steer_strength=2.0,
        active_scheduler_timesteps=coarse_sched,
    )
    assert set(strength_coarse.keys()) == set(coarse_sched)
    assert remapped_all == coarse_sched

    # Narrow interval falling strictly between coarse steps 201 and 267 -> snaps to nearest
    strength_narrow, remapped_narrow = remap_steering_schedule(
        sorted_timesteps=sorted_ts,
        max_activation_channel=max_act,
        target_timesteps=list(range(210, 225)),
        steer_strength=2.0,
        active_scheduler_timesteps=coarse_sched,
    )
    assert remapped_narrow == [201]
    assert all(t in strength_narrow for t in remapped_narrow)

    # Off-grid activity peaks (e.g., 291, 621, 871) snap cleanly to nearest scheduler steps
    strength_peaks, remapped_peaks = remap_steering_schedule(
        sorted_timesteps=sorted_ts,
        max_activation_channel=max_act,
        target_timesteps=[291, 621, 871],
        steer_strength=5.0,
        active_scheduler_timesteps=coarse_sched,
    )
    assert remapped_peaks == [867, 601, 267]
    assert all(t in strength_peaks for t in remapped_peaks)

    # Empty targets return empty steering list cleanly
    _, remapped_empty = remap_steering_schedule(
        sorted_timesteps=sorted_ts,
        max_activation_channel=max_act,
        target_timesteps=[],
        steer_strength=5.0,
        active_scheduler_timesteps=coarse_sched,
    )
    assert remapped_empty == []


def test_s08_evolution_pure_helpers(tmp_path):
    # Path resolution handles both relative and absolute paths cleanly
    assert resolve_stage_path("/data/outputs", "exp/ts") == Path("/data/outputs/exp/ts")
    assert resolve_stage_path("/data/outputs", Path("/abs/ts")) == Path("/abs/ts")

    # Seed resolution slices and extends deterministically
    assert resolve_seeds([1024, 1111, 4359], 2) == [1024, 1111]
    assert len(resolve_seeds([1024], 4)) == 4

    # Timestep selection clamps 1000 -> 999
    analysis = TimestepAnalysisData(
        frequency_in_top_k=np.array([[0.0, 0.0], [0.2, 0.8], [0.5, 0.1]]),
        sorted_timesteps=[100, 500],
        max_activation=np.array([[0.0, 0.0], [2.0, 4.0], [3.0, 1.0]]),
        active_timesteps=[[], [100, 500], [100]],
        activity_peaks=[[], [1000, 500], []],
    )
    assert select_evolution_channels(analysis, explicit_channels=None, default_count=2) == [1, 2]
    assert select_deep_dream_timesteps(analysis, 1, use_just_one_timestep=True) == [999]
    assert select_deep_dream_timesteps(analysis, 1, use_just_one_timestep=False) == [999, 500]
    assert select_deep_dream_timesteps(analysis, 2, use_just_one_timestep=True) == [100]

    # NaN / Inf safe image conversion and montage encoding
    noisy = np.array([np.full((8, 8, 3), np.nan), np.full((8, 8, 3), np.inf)], dtype=np.float32)
    pils = decoded_array_to_pil_images(noisy)
    assert len(pils) == 2 and pils[0].size == (8, 8)
    montage = build_horizontal_montage(pils)
    assert montage.size == (16, 8)
    assert len(montage_to_png_bytes(pils)) > 0

    # DeepDream stage config construction disables per-step intermediate disk saves
    dd_cfg = build_deep_dream_stage_config(
        {
            "learning_rate": 0.04,
            "num_steps": 12,
            "jitter_max": 2,
            "rotate_max": 5.0,
            "scale_max": 1.1,
            "use_gradient_spectral_filtering": True,
            "gradient_smoothing_sigma_start": 0.6,
            "gradient_smoothing_sigma_end": 0.1,
            "total_variation_penalty_weight": 0.8,
            "range_penalty_weight": 0.4,
        },
        use_sae_features=True,
        see_through_schedule_noise=True,
        use_just_one_timestep=True,
        n_results=2,
        seeds=[1024, 1111],
    )
    assert dd_cfg.intermediate_opt_results_every_n_steps == 0
    assert dd_cfg.num_steps == 12
    assert dd_cfg.moment_penalty_weight == 0.5

    # Tri-objective: Tier 1 fail gets diversity 0.0; Tier 2 pass gets 1 - dinov2_coherence
    t1_fail = SimpleNamespace(
        score=0.05,
        diagnostics=SimpleNamespace(
            tier_reached=1,
            passed_tier_1=False,
            passed_tier_2=False,
            spectral_score=0.2,
            dinov2_coherence=0.0,
        ),
    )
    t2_pass = SimpleNamespace(
        score=0.80,
        diagnostics=SimpleNamespace(
            tier_reached=2,
            passed_tier_1=True,
            passed_tier_2=True,
            spectral_score=0.9,
            dinov2_coherence=0.75,
        ),
    )
    obj_fail, meta_fail = compute_tri_objectives([t1_fail], compute_cost=50.0)  # type: ignore[list-item]
    assert obj_fail == pytest.approx((-0.05, 50.0, 0.0))
    assert meta_fail["mean_diversity"] == 0.0

    obj_pass, meta_pass = compute_tri_objectives([t2_pass], compute_cost=40.0)  # type: ignore[list-item]
    assert obj_pass == pytest.approx((-0.80, 40.0, -0.25))
    assert meta_pass["mean_diversity"] == pytest.approx(0.25)


def test_brev_remote_runner_stage2_flags_and_auto_stop_on_failure(monkeypatch):
    # 1. Dry-run CLI check for Stage 2 flags + Stage 2 artifact pull
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "brev" / "brev-remote-runner.py"),
            "--dry-run",
            "--host",
            "flux2-interpretability",
            "--experiment-name",
            "stage2_evolution_dry_run",
            "--sync",
            "--run-stage2-evolution",
            "--stage2-args",
            "--dry-run --evaluator-backend tiered_t2",
            "--pull-outputs",
            "--auto-stop",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "run-stage2-evolution.py" in res.stdout
    assert "--dry-run --evaluator-backend tiered_t2" in res.stdout
    assert "stage2_verification_report.json" in res.stdout
    assert "stage2_artifacts_bundle.tar.gz" in res.stdout
    assert "stage1_artifacts_bundle.tar.gz" not in res.stdout
    assert "brev stop flux2-interpretability" in res.stdout

    # 2. Billing safety: auto-stop MUST run in `finally` even when remote command fails
    runner = _load_script_module("brev_remote_runner_s2", "scripts/brev/brev-remote-runner.py")
    recorded_cmds: list[list[str]] = []

    def fake_run_cmd(cmd, *, dry_run=False, check=True):
        del dry_run, check
        recorded_cmds.append(list(cmd))
        if any("run-stage2-evolution.py" in tok for tok in cmd):
            raise RuntimeError("Simulated remote Stage 2 failure")
        return 0

    monkeypatch.setattr(runner, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "brev-remote-runner.py",
            "--host",
            "flux2-interpretability",
            "--run-stage2-evolution",
            "--auto-stop",
        ],
    )
    with pytest.raises(RuntimeError, match="Simulated remote Stage 2 failure"):
        runner.main()

    assert any(cmd == ["brev", "stop", "flux2-interpretability"] for cmd in recorded_cmds)


def test_run_stage2_evolution_cli_discovery_and_packaging(tmp_path):
    stage2 = _load_script_module("run_stage2_evolution", "scripts/brev/run-stage2-evolution.py")

    # 1. Dry-run defaults
    parser = stage2.build_arg_parser()
    dry_params = stage2.resolve_stage2_params(parser.parse_args(["--dry-run"]))
    assert dry_params["experiment_name"] == "stage2_evolution_dry_run"
    assert dry_params["evaluator_backend"] == "tiered_t2"
    assert dry_params["population_size"] == 4
    assert dry_params["num_generations"] == 2
    assert dry_params["channels_sae"] == [5081, 1110]
    assert dry_params["n_results"] == 2
    assert dry_params["seeds"] == [1024, 1111]
    assert dry_params["max_prior_steps"] == 15
    assert dry_params["max_deep_dream_steps"] == 12

    # 2. Full defaults
    full_params = stage2.resolve_stage2_params(parser.parse_args([]))
    assert full_params["population_size"] == 16
    assert full_params["num_generations"] == 15
    assert full_params["n_results"] == 3
    assert full_params["max_prior_steps"] is None
    assert full_params["max_deep_dream_steps"] is None

    # 3. Auto-discovery of latest valid Stage.timestep_analysis directory
    outputs_dir = tmp_path / "data" / "outputs"
    ts_root = outputs_dir / "stage1_baseline" / "Stage.timestep_analysis"
    old_ts = ts_root / "2026-01-01" / "00-00-00"
    new_ts = ts_root / "2026-01-02" / "00-00-00"
    broken_ts = ts_root / "2026-01-03" / "00-00-00"
    for d in (old_ts, new_ts):
        d.mkdir(parents=True)
        (d / "frequency_in_top_k_sorted_timesteps_max_activation_sae.pkl").write_bytes(b"ok")
        (d / "active_timesteps_sae.json").write_text("[]", encoding="utf-8")
        (d / "activity_peaks_sae.json").write_text("[]", encoding="utf-8")
    broken_ts.mkdir(parents=True)
    os.utime(old_ts, (1000, 1000))
    os.utime(new_ts, (2000, 2000))
    os.utime(broken_ts, (3000, 3000))

    discovered = stage2.discover_timestep_analysis_dir(
        outputs_dir, "stage2_evolution_dry_run", use_sae=True
    )
    assert discovered == Path("stage1_baseline/Stage.timestep_analysis/2026-01-02/00-00-00")

    # 4. Overrides + verification + tarball packaging
    overrides = stage2.build_evolution_overrides(
        dry_params,
        timestep_analysis_dir=discovered,
        channels_sae=[5081, 1110],
    )
    assert "stages.evolution.max_prior_steps=15" in overrides
    assert "stages.evolution.max_deep_dream_steps=12" in overrides
    assert "stages.evolution.channels_sae=[5081,1110]" in overrides

    evo_dir = (
        outputs_dir / "stage2_evolution_dry_run" / "Stage.evolution" / "2026-01-01" / "00-00-00"
    )
    (evo_dir / "pareto_images").mkdir(parents=True)
    Image.new("RGB", (16, 8), color=(30, 120, 200)).save(
        evo_dir / "pareto_images" / "knee_point_ch_5081.png"
    )
    (evo_dir / "evolution_summary.json").write_text(
        json.dumps({"hypervolume_by_generation": [10.0, 12.5]}),
        encoding="utf-8",
    )
    (evo_dir / "pareto_front.json").write_text(
        json.dumps([{"individual_id": 0, "objectives": [-0.7, 45.0, -0.3]}]),
        encoding="utf-8",
    )
    (evo_dir / "knee_point_genome.json").write_text(
        json.dumps({"individual_id": 0, "objectives": [-0.7, 45.0, -0.3], "genome": {}}),
        encoding="utf-8",
    )
    (evo_dir / "history.jsonl").write_text(
        "\n".join(
            json.dumps({"individual_id": i, "objectives": [-0.6, 50.0 + i, -0.2]})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    verified = stage2.verify_stage2_outputs(evo_dir, min_evaluations=4)
    assert verified["pareto_front_size"] == 1
    assert verified["pareto_images_count"] == 1

    report_path = outputs_dir / "stage2_evolution_dry_run" / "stage2_verification_report.json"
    report_path.write_text(json.dumps({"status": "PASSED"}), encoding="utf-8")
    bundle_path = outputs_dir / "stage2_evolution_dry_run" / "stage2_artifacts_bundle.tar.gz"
    count = stage2.package_stage2_bundle(
        bundle_path=bundle_path,
        outputs_dir=outputs_dir,
        report_path=report_path,
        evolution_dir=evo_dir,
    )
    assert count == 6
    with tarfile.open(bundle_path, "r:gz") as tar:
        names = tar.getnames()
    assert any(n.endswith("stage2_verification_report.json") for n in names)
    assert any(n.endswith("knee_point_ch_5081.png") for n in names)


@pytest.mark.skipif(
    not HAS_SIBLING_PACKAGES,
    reason="Awaiting merge of sibling core.evolution and core.metrics branches",
)
def test_s08_evolution_end_to_end_cpu_integration(tmp_path, monkeypatch):
    """Full Stage 2 integration test across s08_evolution, NSGA2Optimizer, WholePipelineGenome,
    MockInterpretabilityEvaluator, HookedModelWrapper, remap_steering_schedule, and s05_deep_dream.
    """
    from diffusion_deep_dream_research.core.evolution.genome import WholePipelineGenome
    from diffusion_deep_dream_research.core.metrics.interpretability_metric import (
        MockInterpretabilityEvaluator,
    )

    # Part 1: Full run_evolution() with injected pipeline_evaluator_fn + Heartbeat + Pareto PNGs
    heartbeat_file = tmp_path / ".heartbeat"
    monkeypatch.setenv("BREV_HEARTBEAT_FILE", str(heartbeat_file))
    monkeypatch.setenv("BREV_DATA_ROOT", str(tmp_path / "data"))
    register_configs()

    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "stage=evolution",
                "infrastructure=local",
                "experiment_name=unit_evo_e2e",
                "stages.evolution.timestep_analysis_results_dir=dummy/ts",
                "stages.evolution.channels_sae=[5081,1110]",
                "stages.evolution.population_size=4",
                "stages.evolution.num_generations=2",
                "stages.evolution.n_results=2",
                "stages.evolution.seeds=[1024,1111]",
                "stages.evolution.evaluator_backend=mock",
                "stages.evolution.max_prior_steps=15",
                "stages.evolution.max_deep_dream_steps=3",
            ],
        )
    exp_cfg: ExperimentConfig = OmegaConf.to_object(cfg)  # type: ignore[assignment]
    mock_eval = MockInterpretabilityEvaluator()
    out_dir = tmp_path / "evo_run"

    def fake_pipeline_eval(genome: WholePipelineGenome, generation: int, individual_id: int):
        del generation
        val = int(np.clip(genome.learning_rate * 400.0 + individual_id * 7, 20, 235))
        imgs = {
            5081: [
                Image.new("RGB", (16, 16), color=(val, 80, 140)),
                Image.new("RGB", (16, 16), color=(val, 110, 160)),
            ],
            1110: [
                Image.new("RGB", (16, 16), color=(60, val, 180)),
                Image.new("RGB", (16, 16), color=(90, val, 150)),
            ],
        }
        results = [mock_eval.evaluate(im_list, feature_id=ch) for ch, im_list in imgs.items()]
        objectives, meta = compute_tri_objectives(
            results, compute_cost=genome.estimate_compute_cost()
        )
        return objectives, meta, imgs

    result = run_evolution(
        exp_cfg,
        pipeline_evaluator_fn=fake_pipeline_eval,
        output_dir=out_dir,
    )
    assert result.total_evaluations >= 4
    assert len(result.pareto_front) >= 1
    assert (out_dir / "history.jsonl").is_file()
    assert (out_dir / "pareto_front.json").is_file()
    assert (out_dir / "knee_point_genome.json").is_file()
    assert (out_dir / "evolution_summary.json").is_file()
    assert list((out_dir / "pareto_images").glob("knee_point_ch_*.png"))
    assert heartbeat_file.is_file()

    # Part 2: Real in-process evaluate_genome_on_model() with tiny CPU differentiable UNet/VAE
    wrapper, _ = _make_tiny_hooked_wrapper()
    analysis_data = TimestepAnalysisData(
        frequency_in_top_k=np.ones((4, 3), dtype=np.float32),
        sorted_timesteps=[100, 500, 900],
        max_activation=np.ones((4, 3), dtype=np.float32) * 2.0,
        active_timesteps=[[100, 500, 900] for _ in range(4)],
        activity_peaks=[[500] for _ in range(4)],
    )
    genome = WholePipelineGenome.default_sd14()
    objectives, meta, ch_images = evaluate_genome_on_model(
        genome=genome,
        model_wrapper=wrapper,
        analysis_data=analysis_data,
        channels=[1, 2],
        use_sae_features=False,
        n_results=2,
        seeds=[1024, 1111],
        evaluator=mock_eval,
        max_prior_steps=4,
        max_deep_dream_steps=2,
        tmp_eval_dir=tmp_path / "tmp_eval",
    )
    assert len(objectives) == 3
    assert all(np.isfinite(v) for v in objectives)
    assert set(ch_images.keys()) == {1, 2}
    assert meta["effective_prior_steps"] == 4
    assert meta["effective_deep_dream_steps"] == 2


@pytest.mark.parametrize(
    ("preset", "expected_cls", "attr_name", "attr_val"),
    [
        ("mock", MockInterpretabilityEvaluator, "mock_tier", 3),
        ("spectral", SpectralInterpretabilityMetric, "hf_threshold", 0.25),
        ("tiered_t1", TieredGatedInterpretabilityEvaluator, "max_tier", 1),
        ("tiered_t2", TieredGatedInterpretabilityEvaluator, "max_tier", 2),
        ("tiered_t3", TieredGatedInterpretabilityEvaluator, "max_tier", 3),
    ],
)
def test_hydra_metric_config_group_presets_and_instantiation(
    preset, expected_cls, attr_name, attr_val, monkeypatch
):
    monkeypatch.setenv("BREV_DATA_ROOT", "/tmp/brev_metric")
    register_configs()
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "stage=evolution",
                "infrastructure=local",
                "stages.evolution.timestep_analysis_results_dir=dummy/ts",
                f"metric={preset}",
            ],
        )
    exp_cfg: ExperimentConfig = OmegaConf.to_object(cfg)  # type: ignore[assignment]
    assert exp_cfg.stages[Stage.evolution].evaluator_backend is None
    ev = build_evaluator_from_config(exp_cfg, device="cpu")
    assert isinstance(ev, expected_cls)
    assert getattr(ev, attr_name) == attr_val


def test_hydra_metric_inline_target_switching_and_legacy_precedence(monkeypatch):
    monkeypatch.setenv("BREV_DATA_ROOT", "/tmp/brev_metric")
    register_configs()
    target_path = f"{_CustomStage2Metric.__module__}.{_CustomStage2Metric.__qualname__}"

    # 1. Inline `_target_` replacement via `~metric +metric._target_=...`
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_custom = hydra.compose(
            config_name="config",
            overrides=[
                "stage=evolution",
                "infrastructure=local",
                "stages.evolution.timestep_analysis_results_dir=dummy/ts",
                "~metric",
                f"+metric._target_={target_path}",
                "+metric.bias=0.77",
                "+metric.custom_div=0.33",
            ],
        )
    exp_custom: ExperimentConfig = OmegaConf.to_object(cfg_custom)  # type: ignore[assignment]
    ev_custom = build_evaluator_from_config(exp_custom, device="cpu")
    assert isinstance(ev_custom, _CustomStage2Metric)
    assert ev_custom.bias == pytest.approx(0.77)
    assert ev_custom.custom_div == pytest.approx(0.33)

    # 2. Legacy `stages.evolution.evaluator_backend` still overrides default `metric=tiered_t2`
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_legacy = hydra.compose(
            config_name="config",
            overrides=[
                "stage=evolution",
                "infrastructure=local",
                "stages.evolution.timestep_analysis_results_dir=dummy/ts",
                "stages.evolution.evaluator_backend=mock",
            ],
        )
    exp_legacy: ExperimentConfig = OmegaConf.to_object(cfg_legacy)  # type: ignore[assignment]
    ev_legacy = build_evaluator_from_config(exp_legacy, device="cpu")
    assert isinstance(ev_legacy, MockInterpretabilityEvaluator)


def test_custom_non_tiered_metric_flows_through_evaluate_genome_on_model(tmp_path):
    from diffusion_deep_dream_research.core.evolution.genome import WholePipelineGenome

    wrapper, _ = _make_tiny_hooked_wrapper()
    analysis_data = TimestepAnalysisData(
        frequency_in_top_k=np.ones((4, 3), dtype=np.float32),
        sorted_timesteps=[100, 500, 900],
        max_activation=np.ones((4, 3), dtype=np.float32) * 2.0,
        active_timesteps=[[100, 500, 900] for _ in range(4)],
        activity_peaks=[[500] for _ in range(4)],
    )
    custom_metric = _CustomStage2Metric(bias=0.81, custom_div=0.42)
    genome = WholePipelineGenome.default_sd14()

    objectives, meta, _ = evaluate_genome_on_model(
        genome=genome,
        model_wrapper=wrapper,
        analysis_data=analysis_data,
        channels=[1],
        use_sae_features=False,
        n_results=2,
        seeds=[1024, 1111],
        evaluator=custom_metric,
        max_prior_steps=4,
        max_deep_dream_steps=2,
        tmp_eval_dir=tmp_path / "tmp_eval_custom",
    )
    assert objectives == pytest.approx((-0.81, genome.estimate_compute_cost(), -0.42))
    assert meta["mean_diversity"] == pytest.approx(0.42)
    assert meta["per_channel"]["1"][0]["diversity_score"] == pytest.approx(0.42)
    assert meta["per_channel"]["1"][0]["metrics"] == {"custom": 1.5}


def test_run_stage2_evolution_metric_cli_override():
    stage2 = _load_script_module("run_stage2_evo_metric", "scripts/brev/run-stage2-evolution.py")
    parser = stage2.build_arg_parser()
    params = stage2.resolve_stage2_params(parser.parse_args(["--dry-run", "--metric", "spectral"]))
    assert params["metric"] == "spectral"
    overrides = stage2.build_evolution_overrides(
        params,
        timestep_analysis_dir=Path("stage1_baseline/Stage.timestep_analysis/2026-01-01/00-00-00"),
        channels_sae=[5081, 1110],
    )
    assert "metric=spectral" in overrides
    assert not any(ov.startswith("stages.evolution.evaluator_backend=") for ov in overrides)
