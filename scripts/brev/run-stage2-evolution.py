#!/usr/bin/env python3
"""NVIDIA Brev Stage 2 Whole-Pipeline Evolutionary Optimization Runner & Verifier."""

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS: tuple[int, ...] = (1024, 1111, 4359, 3248, 1026)
DRY_RUN_DEFAULT_SAE_CHANNELS = "5081,1110"


def build_seeds_for_n_results(n_results: int) -> list[int]:
    """Return a deterministic list of seeds whose length matches `n_results`."""
    if n_results < 1:
        raise ValueError(f"n_results must be >= 1, got {n_results}")
    if n_results <= len(DEFAULT_SEEDS):
        return list(DEFAULT_SEEDS[:n_results])
    extra = [DEFAULT_SEEDS[-1] + i + 1 for i in range(n_results - len(DEFAULT_SEEDS))]
    return list(DEFAULT_SEEDS) + extra


def parse_channel_csv(raw: Optional[str]) -> Optional[list[int]]:
    """Parse a comma-separated list of integer channel IDs."""
    if raw is None or not raw.strip():
        return None
    return [int(token.strip()) for token in raw.split(",") if token.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 whole-pipeline NSGA-II evolution on NVIDIA Brev."
    )
    parser.add_argument("--experiment-name", default="stage2_evolution_dry_run")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("BREV_DATA_ROOT", "/home/ubuntu/workspace/data"),
    )
    parser.add_argument(
        "--timestep-analysis-dir",
        default=None,
        help="Optional s02_timestep_analysis output dir (relative to outputs_dir or absolute).",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help=(
            "Hydra metric config group name under conf/metric/ "
            "(e.g. tiered_t2, tiered_t3, spectral, mock). Overrides --evaluator-backend when set."
        ),
    )
    parser.add_argument("--evaluator-backend", default="tiered_t2")
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument(
        "--channels-sae",
        default=None,
        help="Comma-separated SAE channel indices (default '5081,1110' in --dry-run mode).",
    )
    parser.add_argument(
        "--channels",
        default=None,
        help="Comma-separated raw channel indices (used when --use-raw is set).",
    )
    parser.add_argument(
        "--use-raw",
        action="store_true",
        help="Optimize raw UNet layer channels instead of SAE features.",
    )
    parser.add_argument("--n-results", type=int, default=None)
    parser.add_argument("--max-prior-steps", type=int, default=None)
    parser.add_argument("--max-deep-dream-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crossover-operator", default="rotated_de")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select fast GPU smoke parameters (pop=4, gen=2, 2 channels, capped steps).",
    )
    return parser


def resolve_stage2_params(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve effective Stage 2 parameters applying `--dry-run` defaults cleanly."""
    dry_run = bool(args.dry_run)
    use_sae_features = not bool(args.use_raw)

    population_size = (
        args.population_size if args.population_size is not None else (4 if dry_run else 16)
    )
    num_generations = (
        args.num_generations if args.num_generations is not None else (2 if dry_run else 15)
    )
    n_results = args.n_results if args.n_results is not None else (2 if dry_run else 3)
    max_prior_steps = (
        args.max_prior_steps if args.max_prior_steps is not None else (15 if dry_run else None)
    )
    max_deep_dream_steps = (
        args.max_deep_dream_steps
        if args.max_deep_dream_steps is not None
        else (12 if dry_run else None)
    )

    channels_sae_raw = args.channels_sae
    if channels_sae_raw is None and dry_run and use_sae_features:
        channels_sae_raw = DRY_RUN_DEFAULT_SAE_CHANNELS

    channels_sae = parse_channel_csv(channels_sae_raw)
    channels_raw = parse_channel_csv(args.channels)

    return {
        "experiment_name": args.experiment_name,
        "data_root": Path(args.data_root),
        "timestep_analysis_dir": args.timestep_analysis_dir,
        "metric": args.metric,
        "evaluator_backend": args.evaluator_backend,
        "population_size": int(population_size),
        "num_generations": int(num_generations),
        "use_sae_features": use_sae_features,
        "channels_sae": channels_sae,
        "channels": channels_raw,
        "n_results": int(n_results),
        "seeds": build_seeds_for_n_results(int(n_results)),
        "max_prior_steps": int(max_prior_steps) if max_prior_steps is not None else None,
        "max_deep_dream_steps": (
            int(max_deep_dream_steps) if max_deep_dream_steps is not None else None
        ),
        "seed": int(args.seed),
        "crossover_operator": args.crossover_operator,
        "resume": not bool(args.no_resume),
        "dry_run": dry_run,
    }


def parse_relative_output_dir(
    stdout_text: str, outputs_dir: Path, experiment_name: str, stage_name: str
) -> Path:
    """Extract `[relative to outputs] <path>` from `main.py` output or fall back to mtime scan."""
    match = re.search(r"\[relative to outputs\]\s+([^\s]+)", stdout_text)
    if match:
        return Path(match.group(1).strip())

    exp_dir = outputs_dir / experiment_name
    candidates: list[Path] = []
    for stage_dir_name in (f"Stage.{stage_name}", stage_name):
        stage_dir = exp_dir / stage_dir_name
        if stage_dir.exists():
            for date_dir in stage_dir.iterdir():
                if date_dir.is_dir() and date_dir.name != "multirun":
                    for time_dir in date_dir.iterdir():
                        if time_dir.is_dir():
                            candidates.append(time_dir)
    if not candidates:
        raise RuntimeError(
            f"Could not resolve output directory for stage={stage_name} under {exp_dir}"
        )
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return latest.relative_to(outputs_dir)


def _is_valid_timestep_analysis_dir(candidate: Path, *, use_sae: bool) -> bool:
    suffix = "_sae" if use_sae else ""
    required = [
        candidate / f"frequency_in_top_k_sorted_timesteps_max_activation{suffix}.pkl",
        candidate / f"active_timesteps{suffix}.json",
        candidate / f"activity_peaks{suffix}.json",
    ]
    return all(p.is_file() for p in required)


def discover_timestep_analysis_dir(
    outputs_dir: Path,
    experiment_name: str,
    *,
    use_sae: bool = True,
) -> Optional[Path]:
    """Auto-discover latest valid `Stage.timestep_analysis/*/*` under baseline or experiment."""
    search_experiments = list(dict.fromkeys(["stage1_baseline", experiment_name]))
    candidates: list[Path] = []

    for exp_name in search_experiments:
        exp_dir = outputs_dir / exp_name
        if not exp_dir.is_dir():
            continue
        for stage_dir_name in ("Stage.timestep_analysis", "timestep_analysis"):
            stage_dir = exp_dir / stage_dir_name
            if not stage_dir.is_dir():
                continue
            for date_dir in stage_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                if date_dir.name == "multirun":
                    for mr_date in date_dir.iterdir():
                        if not mr_date.is_dir():
                            continue
                        for mr_time in mr_date.iterdir():
                            if not mr_time.is_dir():
                                continue
                            for job_dir in mr_time.iterdir():
                                if job_dir.is_dir() and _is_valid_timestep_analysis_dir(
                                    job_dir, use_sae=use_sae
                                ):
                                    candidates.append(job_dir)
                else:
                    for time_dir in date_dir.iterdir():
                        if time_dir.is_dir() and _is_valid_timestep_analysis_dir(
                            time_dir, use_sae=use_sae
                        ):
                            candidates.append(time_dir)

    if not candidates:
        return None
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return latest.relative_to(outputs_dir)


def _validate_or_fallback_channels(
    analysis_abs_dir: Path,
    requested: Optional[list[int]],
    *,
    use_sae: bool,
    fallback_count: int = 2,
) -> Optional[list[int]]:
    if requested is None:
        return None
    suffix = "_sae" if use_sae else ""
    with open(analysis_abs_dir / f"active_timesteps{suffix}.json", "r", encoding="utf-8") as f:
        active_timesteps = json.load(f)
    n_channels = len(active_timesteps)

    valid = [c for c in requested if 0 <= c < n_channels and len(active_timesteps[c]) > 0]
    if len(valid) == len(requested):
        return requested

    with open(
        analysis_abs_dir / f"frequency_in_top_k_sorted_timesteps_max_activation{suffix}.pkl",
        "rb",
    ) as f:
        freq, _sorted_ts, max_act = pickle.load(f)
    with open(analysis_abs_dir / f"activity_peaks{suffix}.json", "r", encoding="utf-8") as f:
        activity_peaks = json.load(f)

    ranked = sorted(
        range(n_channels),
        key=lambda c: (
            len(activity_peaks[c]) > 0,
            len(active_timesteps[c]) > 0,
            float(freq[c].sum()),
            float(max_act[c].max()),
            -c,
        ),
        reverse=True,
    )
    active_ranked = [c for c in ranked if len(active_timesteps[c]) > 0]
    chosen = active_ranked[: max(fallback_count, len(requested))]
    print(
        f"[stage2] WARNING: Requested channels {requested} had inactive/out-of-bounds entries; "
        f"falling back to active channels {chosen}.",
        flush=True,
    )
    return chosen


def _run_stage(
    *,
    stage: str,
    overrides: list[str],
    data_root: Path,
    experiment_name: str,
) -> tuple[Path, float]:
    env = os.environ.copy()
    env["BREV_DATA_ROOT"] = str(data_root)
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "main.py"),
        f"stage={stage}",
        "infrastructure=brev",
        f"experiment_name={experiment_name}",
        *overrides,
    ]
    print(f"[stage2] Running {stage}: {' '.join(cmd)}", flush=True)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    elapsed = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"Stage {stage} failed with exit code {rc}")

    outputs_dir = data_root / "outputs"
    rel_dir = parse_relative_output_dir("".join(lines), outputs_dir, experiment_name, stage)
    return rel_dir, elapsed


def build_evolution_overrides(
    params: dict[str, Any],
    *,
    timestep_analysis_dir: Path | str,
    channels_sae: Optional[list[int]] = None,
    channels_raw: Optional[list[int]] = None,
) -> list[str]:
    """Build Hydra override list for `main.py stage=evolution`."""
    seeds_json = json.dumps(params["seeds"], separators=(",", ":"))
    metric_group = params.get("metric")
    metric_override = (
        f"metric={metric_group}"
        if metric_group
        else f"stages.evolution.evaluator_backend={params['evaluator_backend']}"
    )
    overrides = [
        f"stages.evolution.timestep_analysis_results_dir={timestep_analysis_dir}",
        f"stages.evolution.use_sae_features={'true' if params['use_sae_features'] else 'false'}",
        metric_override,
        f"stages.evolution.population_size={params['population_size']}",
        f"stages.evolution.num_generations={params['num_generations']}",
        f"stages.evolution.n_results={params['n_results']}",
        f"stages.evolution.seeds={seeds_json}",
        f"stages.evolution.seed={params['seed']}",
        f"stages.evolution.crossover_operator={params['crossover_operator']}",
        f"stages.evolution.resume={'true' if params['resume'] else 'false'}",
        "stages.evolution.save_pareto_images=true",
    ]
    if channels_sae is not None:
        overrides.append(
            f"stages.evolution.channels_sae={json.dumps(channels_sae, separators=(',', ':'))}"
        )
    if channels_raw is not None:
        overrides.append(
            f"stages.evolution.channels={json.dumps(channels_raw, separators=(',', ':'))}"
        )
    if params["max_prior_steps"] is not None:
        overrides.append(f"stages.evolution.max_prior_steps={params['max_prior_steps']}")
    if params["max_deep_dream_steps"] is not None:
        overrides.append(f"stages.evolution.max_deep_dream_steps={params['max_deep_dream_steps']}")
    return overrides


def verify_stage2_outputs(
    evolution_dir: Path,
    *,
    min_evaluations: int,
) -> dict[str, Any]:
    """Validate all Stage 2 evolution deliverables (summary, Pareto front, knee point, JSONL)."""
    summary_path = evolution_dir / "evolution_summary.json"
    pareto_path = evolution_dir / "pareto_front.json"
    knee_path = evolution_dir / "knee_point_genome.json"
    history_path = evolution_dir / "history.jsonl"

    for req in (summary_path, pareto_path, knee_path, history_path):
        if not req.is_file():
            raise RuntimeError(f"Missing Stage 2 evolution artifact: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pareto_front = json.loads(pareto_path.read_text(encoding="utf-8"))
    knee_point = json.loads(knee_path.read_text(encoding="utf-8"))
    history_lines = [
        line for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    if len(history_lines) < min_evaluations:
        raise RuntimeError(
            f"Expected at least {min_evaluations} records in {history_path}, "
            f"found {len(history_lines)}"
        )
    for idx, line in enumerate(history_lines):
        rec = json.loads(line)
        objs = rec.get("objectives", [])
        if len(objs) != 3 or not all(math.isfinite(float(v)) for v in objs):
            raise RuntimeError(f"Invalid objectives at history.jsonl line {idx + 1}: {rec}")

    if not pareto_front:
        raise RuntimeError(f"Empty Pareto front in {pareto_path}")
    for ind in pareto_front:
        objs = ind.get("objectives", [])
        if len(objs) != 3 or not all(math.isfinite(float(v)) for v in objs):
            raise RuntimeError(f"Non-finite objectives in {pareto_path}: {ind}")

    knee_objs = knee_point.get("objectives", [])
    if len(knee_objs) != 3 or not all(math.isfinite(float(v)) for v in knee_objs):
        raise RuntimeError(f"Non-finite knee point objectives in {knee_path}: {knee_point}")

    pareto_images_dir = evolution_dir / "pareto_images"
    pareto_pngs = sorted(pareto_images_dir.glob("*.png")) if pareto_images_dir.is_dir() else []

    return {
        "summary": summary,
        "pareto_front_size": len(pareto_front),
        "history_records": len(history_lines),
        "knee_point": knee_point,
        "hypervolume_by_generation": summary.get("hypervolume_by_generation", []),
        "pareto_images_count": len(pareto_pngs),
    }


def package_stage2_bundle(
    *,
    bundle_path: Path,
    outputs_dir: Path,
    report_path: Path,
    evolution_dir: Path,
) -> int:
    """Create compact Stage 2 artifact tarball with JSON summaries, history.jsonl, and PNGs."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with tarfile.open(bundle_path, "w:gz") as tar:
        def _add(file_path: Path) -> None:
            nonlocal added
            if file_path.is_file():
                tar.add(file_path, arcname=str(file_path.relative_to(outputs_dir)))
                added += 1

        _add(report_path)
        for name in (
            "evolution_summary.json",
            "pareto_front.json",
            "knee_point_genome.json",
            "history.jsonl",
        ):
            _add(evolution_dir / name)

        pareto_images_dir = evolution_dir / "pareto_images"
        if pareto_images_dir.is_dir():
            for png in sorted(pareto_images_dir.glob("*.png")):
                _add(png)
    return added


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    params = resolve_stage2_params(args)

    data_root: Path = params["data_root"]
    outputs_dir = data_root / "outputs"
    experiment_name: str = params["experiment_name"]
    exp_root = outputs_dir / experiment_name
    exp_root.mkdir(parents=True, exist_ok=True)

    durations: dict[str, float] = {}
    ts_rel_or_abs: Optional[Path] = None

    if params["timestep_analysis_dir"]:
        raw_ts = Path(params["timestep_analysis_dir"])
        if raw_ts.is_absolute():
            try:
                ts_rel_or_abs = raw_ts.relative_to(outputs_dir)
            except ValueError:
                ts_rel_or_abs = raw_ts
        else:
            ts_rel_or_abs = raw_ts
    else:
        ts_rel_or_abs = discover_timestep_analysis_dir(
            outputs_dir,
            experiment_name,
            use_sae=params["use_sae_features"],
        )

    if ts_rel_or_abs is None:
        print(
            "[stage2] No existing s02_timestep_analysis directory found; "
            "bootstrapping s00_provision -> s01_capture (2 batches) -> s02_timestep_analysis...",
            flush=True,
        )
        _, dur_prov = _run_stage(
            stage="provision",
            overrides=[],
            data_root=data_root,
            experiment_name=experiment_name,
        )
        durations["provision"] = round(dur_prov, 2)

        cap_rel, dur_cap = _run_stage(
            stage="capture",
            overrides=[
                "stages.capture.dev_n_prompts=2",
                "stages.capture.batch_size=4",
                "stages.capture.num_images_per_prompt=5",
            ],
            data_root=data_root,
            experiment_name=experiment_name,
        )
        durations["capture"] = round(dur_cap, 2)

        ts_rel_or_abs, dur_ts = _run_stage(
            stage="timestep_analysis",
            overrides=[
                "stages.capture.batch_size=4",
                "stages.capture.num_images_per_prompt=5",
                f"stages.timestep_analysis.capture_results_dir={cap_rel}",
            ],
            data_root=data_root,
            experiment_name=experiment_name,
        )
        durations["timestep_analysis"] = round(dur_ts, 2)
    else:
        print(f"[stage2] Using timestep_analysis dir: {ts_rel_or_abs}", flush=True)

    ts_abs_dir = ts_rel_or_abs if ts_rel_or_abs.is_absolute() else (outputs_dir / ts_rel_or_abs)
    channels_sae = params["channels_sae"]
    channels_raw = params["channels"]
    if params["use_sae_features"] and channels_sae is not None:
        channels_sae = _validate_or_fallback_channels(
            ts_abs_dir,
            channels_sae,
            use_sae=True,
            fallback_count=len(channels_sae),
        )
    elif not params["use_sae_features"] and channels_raw is not None:
        channels_raw = _validate_or_fallback_channels(
            ts_abs_dir,
            channels_raw,
            use_sae=False,
            fallback_count=len(channels_raw),
        )

    evo_overrides = build_evolution_overrides(
        params,
        timestep_analysis_dir=ts_rel_or_abs,
        channels_sae=channels_sae,
        channels_raw=channels_raw,
    )
    evo_rel, evo_elapsed = _run_stage(
        stage="evolution",
        overrides=evo_overrides,
        data_root=data_root,
        experiment_name=experiment_name,
    )
    durations["evolution"] = round(evo_elapsed, 2)

    evo_abs_dir = outputs_dir / evo_rel
    verified = verify_stage2_outputs(
        evo_abs_dir,
        min_evaluations=params["population_size"],
    )

    report_path = exp_root / "stage2_verification_report.json"
    report = {
        "status": "PASSED",
        "experiment_name": experiment_name,
        "data_root": str(data_root),
        "dry_run": params["dry_run"],
        "duration_sec": round(evo_elapsed, 2),
        "durations_sec": durations,
        "timestep_analysis_dir": str(ts_rel_or_abs),
        "evolution_dir": str(evo_rel),
        "metric": params.get("metric"),
        "evaluator_backend": params["evaluator_backend"],
        "pareto_front_size": verified["pareto_front_size"],
        "total_evaluations": verified["history_records"],
        "knee_point": verified["knee_point"],
        "hypervolume_by_generation": verified["hypervolume_by_generation"],
        "pareto_images_count": verified["pareto_images_count"],
    }
    tmp_report = report_path.with_suffix(".json.tmp")
    tmp_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_report, report_path)

    bundle_path = exp_root / "stage2_artifacts_bundle.tar.gz"
    bundled = package_stage2_bundle(
        bundle_path=bundle_path,
        outputs_dir=outputs_dir,
        report_path=report_path,
        evolution_dir=evo_abs_dir,
    )
    print(
        f"[stage2] Stage 2 Evolution PASSED! Pareto front={verified['pareto_front_size']}, "
        f"evaluations={verified['history_records']}, bundled {bundled} files into {bundle_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
