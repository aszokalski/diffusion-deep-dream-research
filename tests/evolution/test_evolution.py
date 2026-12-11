"""Unit and integration tests for Stage 2 14D WholePipelineGenome and epistasis-aware NSGA-II."""

from dataclasses import fields
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from diffusion_deep_dream_research.config.config_schema import DeepDreamStageConfig
import diffusion_deep_dream_research.core.evolution as evolution_pkg
from diffusion_deep_dream_research.core.evolution.genome import (
    GENOME_DIM,
    STEER_TIMESTEPS_MODES,
    WholePipelineGenome,
)
from diffusion_deep_dream_research.core.evolution.nsga2 import (
    EvolutionRunResult,
    Individual,
    NSGA2Config,
    NSGA2Optimizer,
    assign_crowding_distance,
    compute_hypervolume_3d,
    fast_non_dominated_sort,
    pcx_crossover,
    polynomial_mutation,
    rotated_de_crossover,
    sbx_crossover,
    select_knee_point,
)


def _assert_genomes_close(a: WholePipelineGenome, b: WholePipelineGenome, tol: float = 1e-9) -> None:
    assert a.steer_strength_scale_sae == pytest.approx(b.steer_strength_scale_sae, rel=tol, abs=tol)
    assert a.steer_timesteps_mode == b.steer_timesteps_mode
    assert a.prior_guidance_scale == pytest.approx(b.prior_guidance_scale, rel=tol, abs=tol)
    assert a.prior_num_inference_steps == b.prior_num_inference_steps
    assert a.learning_rate == pytest.approx(b.learning_rate, rel=tol, abs=tol)
    assert a.num_steps == b.num_steps
    assert a.jitter_max == b.jitter_max
    assert a.rotate_max == pytest.approx(b.rotate_max, rel=tol, abs=tol)
    assert a.scale_max == pytest.approx(b.scale_max, rel=tol, abs=tol)
    assert a.use_gradient_spectral_filtering == b.use_gradient_spectral_filtering
    assert a.gradient_smoothing_sigma_start == pytest.approx(
        b.gradient_smoothing_sigma_start, rel=tol, abs=tol
    )
    assert a.gradient_smoothing_sigma_end == pytest.approx(
        b.gradient_smoothing_sigma_end, rel=tol, abs=tol
    )
    assert a.total_variation_penalty_weight == pytest.approx(
        b.total_variation_penalty_weight, rel=tol, abs=tol
    )
    assert a.range_penalty_weight == pytest.approx(b.range_penalty_weight, rel=tol, abs=tol)


def _synthetic_epistatic_ridge_eval(
    genome: WholePipelineGenome,
    generation: int,
    individual_id: int,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Synthetic 14D tri-objective landscape with rotated epistatic ridges.

    Models the core couplings from research/09_WHOLE_PIPELINE_EVOLUTIONARY_TUNING.md:
    - Triad {lr, tv, sigma_start}: high lr only produces high interpretability when tv and
      sigma_start increase synchronously along the diagonal ridge.
    - Cross-phase {steer_strength, num_steps}: strong prior steering needs fewer DeepDream steps,
      creating a genuine interpretability-vs-compute Pareto trade-off.
    """
    v = genome.to_vector()
    # Normalized coordinates:
    # v[0]=steer_strength, v[4]=lr, v[5]=num_steps, v[6]=jitter, v[7]=rotate,
    # v[10]=sigma_start, v[12]=tv, v[13]=range
    steer_u = float(v[0])
    lr_u = float(v[4])
    steps_u = float(v[5])
    jitter_u = float(v[6])
    rotate_u = float(v[7])
    sigma_u = float(v[10])
    tv_u = float(v[12])

    # Rotated epistatic ridge 1: tv_u ~= lr_u and sigma_u ~= 0.8 * lr_u
    ridge1_err = (tv_u - lr_u) ** 2 + (sigma_u - 0.8 * lr_u) ** 2
    # Rotated epistatic ridge 2: steer_u + steps_u ~= 1.15 (co-adaptation across phases)
    ridge2_err = (steer_u + steps_u - 1.15) ** 2
    # Higher compute & spectral filtering boost ceiling interpretability slightly.
    spectral_bonus = 0.08 if genome.use_gradient_spectral_filtering else 0.0
    compute_bonus = 0.22 * (1.0 - np.exp(-2.8 * steps_u))

    interpretability = float(
        np.clip(
            0.12
            + 0.58 * np.exp(-6.0 * ridge1_err - 4.0 * ridge2_err)
            + compute_bonus
            + spectral_bonus,
            0.0,
            1.0,
        )
    )

    compute_cost = genome.estimate_compute_cost()

    # Cross-seed diversity peaks at moderate jitter/rotation and degrades under extreme steering.
    diversity = float(
        np.clip(
            0.25
            + 0.45 * np.exp(-4.0 * (jitter_u - 0.35) ** 2 - 3.0 * (rotate_u - 0.45) ** 2)
            + 0.25 * (1.0 - steer_u),
            0.0,
            1.0,
        )
    )

    return (
        (-interpretability, compute_cost, -diversity),
        {
            "interpretability": interpretability,
            "diversity": diversity,
            "generation": generation,
            "individual_id": individual_id,
        },
    )


def test_package_reexports_public_contract() -> None:
    expected_symbols = [
        "STEER_TIMESTEPS_MODES",
        "WholePipelineGenome",
        "Individual",
        "NSGA2Config",
        "EvolutionRunResult",
        "fast_non_dominated_sort",
        "assign_crowding_distance",
        "compute_hypervolume_3d",
        "rotated_de_crossover",
        "pcx_crossover",
        "sbx_crossover",
        "polynomial_mutation",
        "select_knee_point",
        "NSGA2Optimizer",
    ]
    for sym in expected_symbols:
        assert hasattr(evolution_pkg, sym), f"Missing re-export: {sym}"


def test_genome_default_sd14_and_compute_cost() -> None:
    g = WholePipelineGenome.default_sd14()
    assert g.steer_strength_scale_sae == 500.0
    assert g.steer_timesteps_mode == "active_timesteps"
    assert g.prior_guidance_scale == 1.0
    assert g.prior_num_inference_steps == 50
    assert g.learning_rate == 0.05
    assert g.num_steps == 100
    assert g.jitter_max == 1
    assert g.rotate_max == 5.0
    assert g.scale_max == 1.1
    assert g.use_gradient_spectral_filtering is True
    assert g.gradient_smoothing_sigma_start == 0.5
    assert g.gradient_smoothing_sigma_end == 0.0
    assert g.total_variation_penalty_weight == 0.5
    assert g.range_penalty_weight == 0.5
    assert g.estimate_compute_cost() == pytest.approx(50 * 0.5 + 100)


def test_genome_14d_vector_round_trip() -> None:
    rng = np.random.default_rng(12345)
    samples = [
        WholePipelineGenome(),
        WholePipelineGenome.default_sd14(),
        WholePipelineGenome.from_vector(np.zeros(GENOME_DIM)),
        WholePipelineGenome.from_vector(np.ones(GENOME_DIM)),
        *(WholePipelineGenome.sample_random(rng) for _ in range(50)),
    ]

    for mode in STEER_TIMESTEPS_MODES:
        samples.append(WholePipelineGenome(steer_timesteps_mode=mode))

    for genome in samples:
        vec = genome.to_vector()
        assert vec.shape == (GENOME_DIM,)
        assert vec.dtype == np.float64
        assert np.all(vec >= 0.0) and np.all(vec <= 1.0)
        restored = WholePipelineGenome.from_vector(vec)
        _assert_genomes_close(genome, restored)
        assert restored.gradient_smoothing_sigma_end <= restored.gradient_smoothing_sigma_start


def test_genome_from_vector_clamping_and_sigma_constraint() -> None:
    # Out-of-bounds vector must clamp cleanly to domain endpoints.
    low = WholePipelineGenome.from_vector(np.full(GENOME_DIM, -2.5))
    assert low.steer_strength_scale_sae == pytest.approx(25.0)
    assert low.steer_timesteps_mode == "active_timesteps"
    assert low.prior_guidance_scale == pytest.approx(1.0)
    assert low.prior_num_inference_steps == 15
    assert low.learning_rate == pytest.approx(0.001)
    assert low.num_steps == 20
    assert low.jitter_max == 0
    assert low.rotate_max == pytest.approx(0.0)
    assert low.scale_max == pytest.approx(1.0)
    assert low.use_gradient_spectral_filtering is False
    assert low.gradient_smoothing_sigma_start == pytest.approx(0.0)
    assert low.gradient_smoothing_sigma_end == pytest.approx(0.0)
    assert low.total_variation_penalty_weight == pytest.approx(0.0)
    assert low.range_penalty_weight == pytest.approx(0.0)

    high = WholePipelineGenome.from_vector(np.full(GENOME_DIM, 3.0))
    assert high.steer_strength_scale_sae == pytest.approx(2500.0)
    assert high.steer_timesteps_mode == "all_timesteps"
    assert high.prior_guidance_scale == pytest.approx(15.0)
    assert high.prior_num_inference_steps == 50
    assert high.learning_rate == pytest.approx(0.30)
    assert high.num_steps == 300
    assert high.jitter_max == 8
    assert high.rotate_max == pytest.approx(15.0)
    assert high.scale_max == pytest.approx(1.25)
    assert high.use_gradient_spectral_filtering is True
    assert high.gradient_smoothing_sigma_start == pytest.approx(3.0)
    assert high.gradient_smoothing_sigma_end == pytest.approx(0.8)
    assert high.total_variation_penalty_weight == pytest.approx(3.0)
    assert high.range_penalty_weight == pytest.approx(2.5)

    # When sigma_start < raw sigma_end, sigma_end must be clamped to sigma_start.
    vec = np.full(GENOME_DIM, 0.5)
    vec[10] = 0.1  # sigma_start = 0.3
    vec[11] = 1.0  # raw sigma_end = 0.8
    g_clamped = WholePipelineGenome.from_vector(vec)
    assert g_clamped.gradient_smoothing_sigma_start == pytest.approx(0.3)
    assert g_clamped.gradient_smoothing_sigma_end == pytest.approx(0.3)

    # When sigma_start == 0.0, sigma_end is clamped to 0.0.
    vec[10] = 0.0
    g_zero_sigma = WholePipelineGenome.from_vector(vec)
    assert g_zero_sigma.gradient_smoothing_sigma_start == pytest.approx(0.0)
    assert g_zero_sigma.gradient_smoothing_sigma_end == pytest.approx(0.0)

    with pytest.raises(ValueError):
        WholePipelineGenome.from_vector(np.zeros(10))
    with pytest.raises(ValueError):
        bad = np.zeros(GENOME_DIM)
        bad[0] = np.nan
        WholePipelineGenome.from_vector(bad)


def test_genome_dict_round_trip_and_stage_overrides() -> None:
    g = WholePipelineGenome.default_sd14()
    payload = json.loads(json.dumps(g.to_dict()))
    restored = WholePipelineGenome.from_dict(payload)
    assert restored == g

    overrides_sae = g.to_stage_overrides(sae=True, max_num_steps=12, max_prior_steps=15)
    assert set(overrides_sae.keys()) == {"prior", "deep_dream"}
    assert overrides_sae["prior"] == {
        "timesteps": "active_timesteps",
        "guidance_scale": 1.0,
        "num_inference_steps": 15,
        "steer_strength_scale_sae": 500.0,
    }
    assert overrides_sae["deep_dream"]["num_steps"] == 12
    assert overrides_sae["deep_dream"]["learning_rate"] == pytest.approx(0.05)

    # Verify every deep_dream override key exists on DeepDreamStageConfig.
    dd_field_names = {f.name for f in fields(DeepDreamStageConfig)}
    assert set(overrides_sae["deep_dream"].keys()).issubset(dd_field_names)

    # Step caps must NOT mutate the genome instance.
    assert g.prior_num_inference_steps == 50
    assert g.num_steps == 100

    # Non-SAE mode uses steer_strength_scale instead of steer_strength_scale_sae.
    overrides_raw = g.to_stage_overrides(sae=False)
    assert "steer_strength_scale" in overrides_raw["prior"]
    assert "steer_strength_scale_sae" not in overrides_raw["prior"]
    assert overrides_raw["prior"]["num_inference_steps"] == 50
    assert overrides_raw["deep_dream"]["num_steps"] == 100


def test_individual_dict_round_trip() -> None:
    ind = Individual(
        genome=WholePipelineGenome.default_sd14(),
        objectives=(-0.82, 125.0, -0.45),
        generation=3,
        individual_id=19,
        rank=0,
        crowding_distance=float("inf"),
        metadata={"score": np.float32(0.82), "counts": np.array([1, 2])},
    )
    serialized = json.loads(json.dumps(ind.to_dict()))
    restored = Individual.from_dict(serialized)
    assert restored.genome == ind.genome
    assert restored.objectives == ind.objectives
    assert restored.generation == 3
    assert restored.individual_id == 19
    assert restored.rank == 0
    assert np.isinf(restored.crowding_distance)
    assert restored.metadata["counts"] == [1, 2]


def test_fast_non_dominated_sort() -> None:
    objectives = np.array(
        [
            [1.0, 5.0, 2.0],  # 0: Front 0
            [2.0, 3.0, 2.0],  # 1: Front 0
            [4.0, 1.0, 2.0],  # 2: Front 0
            [2.0, 3.0, 2.0],  # 3: Duplicate of 1 -> Front 0
            [2.0, 5.0, 2.0],  # 4: Dominated by 0 and 1 -> Front 1
            [3.0, 4.0, 2.0],  # 5: Dominated by 1 -> Front 1
            [5.0, 6.0, 3.0],  # 6: Dominated by Front 0 & Front 1 -> Front 2
            [np.nan, 1.0, 1.0],  # 7: NaN pushed to last front -> Front 3
        ],
        dtype=np.float64,
    )
    fronts = fast_non_dominated_sort(objectives)
    assert [sorted(f) for f in fronts] == [[0, 1, 2, 3], [4, 5], [6], [7]]
    assert fast_non_dominated_sort(np.empty((0, 3))) == []


def test_assign_crowding_distance() -> None:
    # 4 points on 2D Pareto line: (0, 1), (0.2, 0.8), (0.8, 0.2), (1, 0)
    # Point 1 has neighbors 0 and 2 -> span (0.8 - 0.0)/1 + (1.0 - 0.2)/1 = 1.6
    # Point 2 has neighbors 1 and 3 -> span (1.0 - 0.2)/1 + (0.8 - 0.0)/1 = 1.6
    # Add a clustered point near (0.2, 0.8) to verify sparser point gets larger distance.
    objectives = np.array(
        [
            [0.0, 1.0, 0.5],  # 0: boundary
            [0.15, 0.85, 0.5],  # 1: crowded
            [0.20, 0.80, 0.5],  # 2: crowded
            [0.75, 0.25, 0.5],  # 3: sparse
            [1.0, 0.0, 0.5],  # 4: boundary
            [9.0, 9.0, 9.0],  # 5: not in front
        ],
        dtype=np.float64,
    )
    front = [0, 1, 2, 3, 4]
    dists = assign_crowding_distance(objectives, front)
    assert dists.shape == (5,)
    assert np.isinf(dists[0]) and np.isinf(dists[4])
    assert np.all(np.isfinite(dists[1:4]))
    # Objective 2 is constant (span=0) and must not produce NaN.
    assert not np.any(np.isnan(dists))
    # Sparse point 3 must have strictly larger crowding distance than crowded points 1 & 2.
    assert dists[3] > dists[2]
    assert dists[3] > dists[1]

    assert assign_crowding_distance(objectives, []).shape == (0,)
    assert np.all(np.isinf(assign_crowding_distance(objectives, [0, 4])))


def test_compute_hypervolume_3d_exact_and_monotonic() -> None:
    ref = (0.0, 350.0, 0.0)
    assert compute_hypervolume_3d(np.empty((0, 3)), ref_point=ref) == 0.0

    # Outside reference point -> 0 volume.
    outside = np.array([[0.1, 100.0, -0.5], [-0.5, 400.0, -0.5], [-0.5, 100.0, 0.0]])
    assert compute_hypervolume_3d(outside, ref_point=ref) == 0.0

    # Single box: 0.8 * (350 - 100) * 0.5 = 100.0
    p1 = np.array([[-0.8, 100.0, -0.5]])
    hv1 = compute_hypervolume_3d(p1, ref_point=ref)
    assert hv1 == pytest.approx(100.0)

    # Two overlapping boxes: exact inclusion-exclusion = 100 + 144 - 75 = 169.0
    p2 = np.array([[-0.8, 100.0, -0.5], [-0.6, 50.0, -0.8]])
    hv2 = compute_hypervolume_3d(p2, ref_point=ref)
    assert hv2 == pytest.approx(169.0)
    assert hv2 > hv1

    # Permutation invariance.
    assert compute_hypervolume_3d(p2[::-1], ref_point=ref) == pytest.approx(hv2)

    # Adding a dominated point must not change HV.
    p2_with_dom = np.vstack([p2, np.array([[-0.5, 120.0, -0.4]])])
    assert compute_hypervolume_3d(p2_with_dom, ref_point=ref) == pytest.approx(hv2)

    # Adding a new non-dominated interior point strictly increases HV.
    p3 = np.vstack([p2, np.array([[-0.9, 200.0, -0.9]])])
    hv3 = compute_hypervolume_3d(p3, ref_point=ref)
    assert hv3 > hv2


def test_genetic_operators_bounds_and_epistasis() -> None:
    rng = np.random.default_rng(7)

    # Rotated DE: bounds across normal, small-front (<3), degenerate, and N=1 cases.
    pop = rng.uniform(0.0, 1.0, size=(10, GENOME_DIM))
    for f1 in ([0, 1, 2, 3, 4], [0, 1], [0], []):
        child = rotated_de_crossover(pop, f1, parent_idx=0, rng=rng, scale=0.5, cr=0.9)
        assert child.shape == (GENOME_DIM,)
        assert np.all(np.isfinite(child))
        assert np.all((child >= 0.0) & (child <= 1.0))

    # Degenerate zero-variance Front 1 fallback.
    identical_pop = np.tile(np.full(GENOME_DIM, 0.4), (5, 1))
    child_deg = rotated_de_crossover(identical_pop, [0, 1, 2, 3], parent_idx=0, rng=rng)
    assert np.allclose(child_deg, 0.4)

    # Single individual population fallback.
    single = rotated_de_crossover(pop[:1], [0], parent_idx=0, rng=rng)
    assert np.allclose(single, pop[0])

    # Epistatic alignment check: Front-1 points on diagonal x1 == x0 in 2D.
    t = np.linspace(0.2, 0.8, 8)
    diag_pop = np.column_stack([t, t])
    offspring = np.array(
        [
            rotated_de_crossover(diag_pop, list(range(8)), parent_idx=i % 8, rng=rng, cr=0.5)
            for i in range(60)
        ]
    )
    assert np.allclose(offspring[:, 0], offspring[:, 1], atol=1e-12)

    # PCX: collinear parents along diagonal stay on diagonal & within [0, 1].
    pcx_parents = np.column_stack([np.array([0.2, 0.5, 0.8]), np.array([0.2, 0.5, 0.8])])
    for _ in range(30):
        c = pcx_crossover(pcx_parents, rng)
        assert c.shape == (2,)
        assert np.all((c >= 0.0) & (c <= 1.0))
        assert c[0] == pytest.approx(c[1], abs=1e-12)

    # PCX: 14D general & degenerate identical parents.
    c14 = pcx_crossover(pop[:4], rng)
    assert c14.shape == (GENOME_DIM,)
    assert np.all((c14 >= 0.0) & (c14 <= 1.0))
    c_id = pcx_crossover(identical_pop[:3], rng)
    assert np.allclose(c_id, 0.4)

    # SBX: bounds & identical parent invariance.
    for _ in range(25):
        c1, c2 = sbx_crossover(pop[0], pop[1], rng)
        assert c1.shape == (GENOME_DIM,) and c2.shape == (GENOME_DIM,)
        assert np.all((c1 >= 0.0) & (c1 <= 1.0))
        assert np.all((c2 >= 0.0) & (c2 <= 1.0))
    eq1, eq2 = sbx_crossover(pop[0], pop[0], rng)
    assert np.allclose(eq1, pop[0]) and np.allclose(eq2, pop[0])

    # Polynomial mutation: bounds, non-mutating input, prob=0 vs prob=1.
    orig = pop[0].copy()
    unchanged = polynomial_mutation(orig, rng, prob=0.0)
    assert np.allclose(unchanged, orig)
    mutated = polynomial_mutation(orig, rng, prob=1.0)
    assert np.allclose(orig, pop[0])  # Input not mutated in-place.
    assert np.all((mutated >= 0.0) & (mutated <= 1.0))
    assert not np.allclose(mutated, orig)


def test_select_knee_point() -> None:
    g = WholePipelineGenome.default_sd14()
    high_cost = Individual(genome=g, objectives=(-0.92, 260.0, -0.70), generation=0, individual_id=0)
    balanced = Individual(genome=g, objectives=(-0.87, 85.0, -0.68), generation=0, individual_id=1)
    low_cost = Individual(genome=g, objectives=(-0.55, 35.0, -0.35), generation=0, individual_id=2)
    nan_outlier = Individual(
        genome=g, objectives=(float("nan"), 10.0, 0.0), generation=0, individual_id=3
    )

    knee = select_knee_point([high_cost, balanced, low_cost])
    assert knee.individual_id == balanced.individual_id
    assert select_knee_point([nan_outlier, high_cost, balanced, low_cost]).individual_id == 1
    assert select_knee_point([low_cost]).individual_id == low_cost.individual_id

    with pytest.raises(ValueError):
        select_knee_point([])


def test_nsga2_config_validation() -> None:
    cfg = NSGA2Config()
    assert cfg.population_size == 16
    assert cfg.num_generations == 15
    assert cfg.crossover_operator == "rotated_de"
    assert cfg.mutation_prob is None
    assert cfg.include_default_seed is True

    with pytest.raises(ValueError):
        NSGA2Config(population_size=0)
    with pytest.raises(ValueError):
        NSGA2Config(num_generations=0)
    with pytest.raises(ValueError):
        NSGA2Config(crossover_operator="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NSGA2Config(crossover_rate=1.5)
    with pytest.raises(ValueError):
        NSGA2Config(de_scale=0.0)
    with pytest.raises(ValueError):
        NSGA2Config(mutation_prob=-0.1)


@pytest.mark.parametrize("operator", ["rotated_de", "pcx", "sbx"])
def test_nsga2_discovers_pareto_front_and_increases_hypervolume(operator: str) -> None:
    cfg = NSGA2Config(
        population_size=12,
        num_generations=8,
        seed=42,
        crossover_operator=operator,  # type: ignore[arg-type]
        include_default_seed=True,
    )
    opt = NSGA2Optimizer(cfg)
    result = opt.run(_synthetic_epistatic_ridge_eval)

    assert isinstance(result, EvolutionRunResult)
    assert result.total_evaluations == cfg.population_size * cfg.num_generations
    assert len(result.history) == result.total_evaluations
    assert len(result.final_population) == cfg.population_size
    assert len(result.hypervolume_by_generation) == cfg.num_generations
    assert result.history[0].genome == WholePipelineGenome.default_sd14()

    # Hypervolume must increase across generations on the epistatic ridge problem.
    assert result.hypervolume_by_generation[-1] > result.hypervolume_by_generation[0]
    assert result.hypervolume_by_generation[-1] > 0.0

    # Pareto front must be mutually non-dominated and contain the selected knee point.
    pf = result.pareto_front
    assert len(pf) >= 2
    assert result.knee_point in pf
    pf_objs = np.array([ind.objectives for ind in pf], dtype=np.float64)
    fronts = fast_non_dominated_sort(pf_objs)
    assert len(fronts) == 1 and len(fronts[0]) == len(pf)


def test_nsga2_atomic_jsonl_checkpointing_and_fault_recovery(tmp_path: Path) -> None:
    cfg = NSGA2Config(
        population_size=6,
        num_generations=4,
        seed=99,
        crossover_operator="rotated_de",
        include_default_seed=True,
    )

    # 1. Baseline uninterrupted run.
    ref_result = NSGA2Optimizer(cfg).run(_synthetic_epistatic_ridge_eval)

    # 2. Interrupted run crashing mid-generation (at 10th evaluation: gen 1, slot 4).
    history_file = tmp_path / "evolution" / "history.jsonl"
    eval_calls_run1 = 0

    def crashing_eval(
        genome: WholePipelineGenome, generation: int, individual_id: int
    ) -> tuple[tuple[float, float, float], dict[str, Any]]:
        nonlocal eval_calls_run1
        if eval_calls_run1 == 10:
            raise RuntimeError("Simulated instance preemption mid-generation")
        eval_calls_run1 += 1
        return _synthetic_epistatic_ridge_eval(genome, generation, individual_id)

    with pytest.raises(RuntimeError, match="Simulated instance preemption"):
        NSGA2Optimizer(cfg).run(crashing_eval, history_path=history_file, resume=True)

    assert history_file.exists()
    lines = history_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10

    # Simulate a partially flushed truncated trailing line from sudden power loss.
    with open(history_file, "a", encoding="utf-8") as fh:
        fh.write('{"genome": {"learning_rate": 0.05')

    # 3. Resume run: must only evaluate the remaining 14 individuals and match baseline bit-for-bit.
    resumed_calls: list[tuple[int, int]] = []

    def counting_eval(
        genome: WholePipelineGenome, generation: int, individual_id: int
    ) -> tuple[tuple[float, float, float], dict[str, Any]]:
        resumed_calls.append((generation, individual_id))
        return _synthetic_epistatic_ridge_eval(genome, generation, individual_id)

    resumed_result = NSGA2Optimizer(cfg).run(counting_eval, history_path=history_file, resume=True)
    assert len(resumed_calls) == cfg.population_size * cfg.num_generations - 10
    assert resumed_result.total_evaluations == ref_result.total_evaluations
    assert resumed_result.hypervolume_by_generation == pytest.approx(
        ref_result.hypervolume_by_generation
    )
    assert [ind.objectives for ind in resumed_result.pareto_front] == pytest.approx(
        [ind.objectives for ind in ref_result.pareto_front]
    )
    assert resumed_result.knee_point.objectives == pytest.approx(ref_result.knee_point.objectives)
    assert len(history_file.read_text(encoding="utf-8").splitlines()) == 24

    # 4. Re-running with resume=True on a completed history makes zero new evaluations.
    zero_calls: list[int] = []

    def forbidden_eval(
        genome: WholePipelineGenome, generation: int, individual_id: int
    ) -> tuple[tuple[float, float, float], dict[str, Any]]:
        zero_calls.append(individual_id)
        return _synthetic_epistatic_ridge_eval(genome, generation, individual_id)

    cached_result = NSGA2Optimizer(cfg).run(forbidden_eval, history_path=history_file, resume=True)
    assert zero_calls == []
    assert cached_result.total_evaluations == 24
    assert cached_result.knee_point.objectives == pytest.approx(ref_result.knee_point.objectives)

    # 5. Running with resume=False overwrites history cleanly and runs all 24 evaluations.
    fresh_calls = 0

    def fresh_eval(
        genome: WholePipelineGenome, generation: int, individual_id: int
    ) -> tuple[tuple[float, float, float], dict[str, Any]]:
        nonlocal fresh_calls
        fresh_calls += 1
        return _synthetic_epistatic_ridge_eval(genome, generation, individual_id)

    fresh_result = NSGA2Optimizer(cfg).run(fresh_eval, history_path=history_file, resume=False)
    assert fresh_calls == 24
    assert fresh_result.total_evaluations == 24
    assert len(history_file.read_text(encoding="utf-8").splitlines()) == 24
