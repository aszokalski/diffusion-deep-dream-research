#!/usr/bin/env python3
"""Resumable Stage 1 Baseline Runner (s00 -> s06 + Watchdog Dry-Run + Verification)."""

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
import tempfile
import time
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS: tuple[int, ...] = (1024, 1111, 4359, 3248, 1026)


def build_seeds_for_n_results(n_results: int) -> list[int]:
    """Return a deterministic list of seeds whose length matches `n_results`."""
    if n_results < 1:
        raise ValueError(f"n_results must be >= 1, got {n_results}")
    if n_results <= len(DEFAULT_SEEDS):
        return list(DEFAULT_SEEDS[:n_results])
    extra = [DEFAULT_SEEDS[-1] + i + 1 for i in range(n_results - len(DEFAULT_SEEDS))]
    return list(DEFAULT_SEEDS) + extra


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


def select_baseline_channels(
    timestep_analysis_dir: Path,
    *,
    num_raw: int = 5,
    num_sae: int = 5,
) -> tuple[list[int], list[int]]:
    """Deterministically rank and pick top active raw + SAE channels from s02 outputs."""
    selected: list[list[int]] = []
    for sae in (False, True):
        suffix = "_sae" if sae else ""
        count = num_sae if sae else num_raw
        with open(
            timestep_analysis_dir
            / f"frequency_in_top_k_sorted_timesteps_max_activation{suffix}.pkl",
            "rb",
        ) as f:
            frequency_in_top_k, _sorted_timesteps, max_activation = pickle.load(f)
        with open(timestep_analysis_dir / f"active_timesteps{suffix}.json", "r", encoding="utf-8") as f:
            active_timesteps = json.load(f)
        with open(timestep_analysis_dir / f"activity_peaks{suffix}.json", "r", encoding="utf-8") as f:
            activity_peaks = json.load(f)

        n_channels = int(frequency_in_top_k.shape[0])
        ranked = sorted(
            range(n_channels),
            key=lambda c: (
                len(activity_peaks[c]) > 0,
                len(active_timesteps[c]) > 0,
                float(frequency_in_top_k[c].sum()),
                float(max_activation[c].max()),
                -c,
            ),
            reverse=True,
        )
        chosen = [c for c in ranked if len(active_timesteps[c]) > 0][:count]
        if len(chosen) < count:
            raise RuntimeError(
                f"Expected at least {count} active channels for sae={sae}, found {len(chosen)}"
            )
        selected.append(chosen)
    return selected[0], selected[1]


def _run_stage(
    *,
    stage: str,
    overrides: list[str],
    data_root: Path,
    experiment_name: str,
    dry_run: bool = False,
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
    print(f"[stage1] Running {stage}: {' '.join(cmd)}", flush=True)
    if dry_run:
        return Path(experiment_name) / f"Stage.{stage}" / "dry_run", 0.0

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


def verify_stage1_outputs(
    *,
    data_root: Path,
    plots_dir: Path,
    prior_dir: Path,
    deep_dream_dir: Path,
    representation_dir: Path,
    raw_channels: list[int],
    sae_channels: list[int],
) -> dict[str, Any]:
    """Verify all Stage 1 deliverables across assets, GIFs, priors, deep dreams, and shards."""
    assets_dir = data_root / "assets"
    required_assets = [
        assets_dir / "style50" / "model_index.json",
        assets_dir / "saeuron" / "unet.up_blocks.1.attentions.1" / "sae.safetensors",
        assets_dir / "UnlearnCanvasMetadata.jsonl",
    ]
    for asset_path in required_assets:
        if not asset_path.exists():
            raise RuntimeError(f"Missing provisioned asset: {asset_path}")

    summary: dict[str, Any] = {
        "raw_channels": raw_channels,
        "sae_channels": sae_channels,
        "plots": {"raw": [], "sae": []},
        "priors": {"raw": {}, "sae": {}},
        "deep_dream": {"raw": {}, "sae": {}},
        "representation_shards": {"raw": [], "sae": []},
    }

    for mode_key, channels, suffix, mode_subdir in (
        ("raw", raw_channels, "", "non-sae"),
        ("sae", sae_channels, "_sae", "sae"),
    ):
        plot_base = plots_dir / f"plots{suffix}"
        prior_base = prior_dir / "fabric_rank_0" / f"priors{suffix}"
        dd_base = deep_dream_dir / "fabric_rank_0" / f"deep_dream{suffix}"
        repr_base = representation_dir / mode_subdir

        meta_path = repr_base / "index_metadata.pkl"
        if not meta_path.exists():
            raise RuntimeError(f"Missing representation index metadata: {meta_path}")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        for ch in channels:
            gif_path = plot_base / f"channel_{ch:04d}.gif"
            png_path = plot_base / f"channel_{ch:04d}.png"
            chosen_plot = gif_path if gif_path.exists() else png_path
            if not chosen_plot.exists() or chosen_plot.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty plot output for {mode_key} channel {ch}")
            summary["plots"][mode_key].append(str(chosen_plot))

            ch_prior = prior_base / f"channel_{ch:04d}"
            prior_imgs = sorted((ch_prior / "images").glob("prior_image_*.png"))
            prior_lats = sorted((ch_prior / "latents").glob("prior_latent_*.safetensors"))
            if not prior_imgs or not prior_lats:
                raise RuntimeError(f"Missing prior artifacts in {ch_prior}")
            summary["priors"][mode_key][str(ch)] = {
                "images": len(prior_imgs),
                "latents": len(prior_lats),
            }

            ch_dd = dd_base / f"channel_{ch:04d}"
            ts_dirs = sorted(d for d in ch_dd.glob("timestep_*") if d.is_dir())
            if not ts_dirs:
                raise RuntimeError(f"Missing deep_dream timestep directories in {ch_dd}")
            ts_stats: dict[str, Any] = {}
            for ts_dir in ts_dirs:
                imgs = sorted((ts_dir / "images").glob("deep_dream_image_*.png"))
                lats = sorted((ts_dir / "latents").glob("deep_dream_latent_*.safetensors"))
                stats_file = ts_dir / "stats.json"
                if not imgs or not lats or not stats_file.exists():
                    raise RuntimeError(f"Incomplete deep_dream outputs in {ts_dir}")
                with open(stats_file, "r", encoding="utf-8") as f:
                    stats = json.load(f)
                act_val = float(stats["activation"])
                loss_val = float(stats["total_loss"])
                if not (math.isfinite(act_val) and math.isfinite(loss_val)):
                    raise RuntimeError(f"Non-finite stats in {stats_file}: {stats}")
                ts_stats[ts_dir.name] = {
                    "images": len(imgs),
                    "activation": act_val,
                    "total_loss": loss_val,
                }
            summary["deep_dream"][mode_key][str(ch)] = ts_stats

            shard_path = repr_base / "channels" / f"channel_{ch:05d}.pkl"
            if not shard_path.exists():
                raise RuntimeError(f"Missing representation shard: {shard_path}")
            with open(shard_path, "rb") as f:
                shard = pickle.load(f)
            if shard.id != ch or not shard.priors.images_with_latents or not shard.timesteps:
                raise RuntimeError(f"Corrupt or incomplete shard payload in {shard_path}")
            summary["representation_shards"][mode_key].append(
                {
                    "channel": ch,
                    "active_in_meta": ch in meta.active_channels,
                    "timesteps": sorted(shard.timesteps.keys()),
                }
            )

    return summary


def run_watchdog_dry_run_check() -> dict[str, Any]:
    """Simulate a 15-minute idle VM sequence via `brev-idle-watchdog.sh` dry-run mode."""
    watchdog_script = REPO_ROOT / "scripts" / "brev" / "brev-idle-watchdog.sh"
    with tempfile.TemporaryDirectory(prefix="brev_watchdog_dryrun_") as tmp:
        tmp_path = Path(tmp)
        bin_dir = tmp_path / "bin"
        workspace_dir = tmp_path / "workspace"
        bin_dir.mkdir(parents=True)
        workspace_dir.mkdir(parents=True)

        fake_nvidia_smi = bin_dir / "nvidia-smi"
        fake_nvidia_smi.write_text("#!/bin/sh\necho '0'\n", encoding="utf-8")
        fake_who = bin_dir / "who"
        fake_who.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_pgrep = bin_dir / "pgrep"
        fake_pgrep.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        for binary in (fake_nvidia_smi, fake_who, fake_pgrep):
            binary.chmod(0o755)

        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{bin_dir}:{env.get('PATH', '')}",
                "WORKSPACE_DIR": str(workspace_dir),
                "HEARTBEAT_FILE": str(workspace_dir / ".heartbeat"),
                "PAUSE_SENTINEL": str(workspace_dir / ".watchdog_pause"),
                "LOG_FILE": str(workspace_dir / "watchdog.log"),
                "IDLE_THRESHOLD_MINUTES": "15",
                "CHECK_INTERVAL_SECONDS": "0",
                "BOOT_GRACE_PERIOD_SECONDS": "0",
                "NET_RX_SAMPLE_SECONDS": "0",
                "BREV_WATCHDOG_DRY_RUN": "1",
                "BREV_WATCHDOG_MAX_LOOPS": "20",
            }
        )
        res = subprocess.run(
            ["bash", str(watchdog_script)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or "[DRY-RUN] Would execute poweroff now" not in res.stdout:
            raise RuntimeError(
                f"Watchdog dry-run failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        return {"passed": True, "stdout_tail": res.stdout.strip().splitlines()[-3:]}


def package_compact_bundle(
    *,
    bundle_path: Path,
    outputs_dir: Path,
    report_path: Path,
    plots_dir: Path,
    prior_dir: Path,
    deep_dream_dir: Path,
    representation_dir: Path,
    raw_channels: list[int],
    sae_channels: list[int],
) -> int:
    """Create a compact tarball containing Stage 1 plots, images, stats, and selected shards."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with tarfile.open(bundle_path, "w:gz") as tar:
        def _add(file_path: Path) -> None:
            nonlocal added
            if file_path.exists():
                tar.add(file_path, arcname=str(file_path.relative_to(outputs_dir)))
                added += 1

        _add(report_path)
        for p in sorted(plots_dir.rglob("*")):
            if p.is_file():
                _add(p)
        for ch_list, suffix, mode_subdir in (
            (raw_channels, "", "non-sae"),
            (sae_channels, "_sae", "sae"),
        ):
            _add(representation_dir / mode_subdir / "index_metadata.pkl")
            for ch in ch_list:
                for p in sorted((prior_dir / "fabric_rank_0" / f"priors{suffix}" / f"channel_{ch:04d}" / "images").glob("*.png")):
                    _add(p)
                dd_ch_dir = deep_dream_dir / "fabric_rank_0" / f"deep_dream{suffix}" / f"channel_{ch:04d}"
                for ts_dir in sorted(dd_ch_dir.glob("timestep_*")):
                    _add(ts_dir / "stats.json")
                    for img in sorted((ts_dir / "images").glob("*.png")):
                        _add(img)
                _add(representation_dir / mode_subdir / "channels" / f"channel_{ch:05d}.pkl")
    return added


def _load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_stages": {}, "durations_sec": {}}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Stage 1 Brev baseline (s00 -> s06).")
    parser.add_argument("--experiment-name", default="stage1_baseline")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("BREV_DATA_ROOT", "/home/ubuntu/workspace/data"),
    )
    parser.add_argument("--dev-n-batches", type=int, default=5)
    parser.add_argument("--capture-batch-size", type=int, default=4)
    parser.add_argument("--capture-images-per-prompt", type=int, default=5)
    parser.add_argument("--num-raw-channels", type=int, default=5)
    parser.add_argument("--num-sae-channels", type=int, default=5)
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--deep-dream-steps", type=int, default=100)
    parser.add_argument("--skip-watchdog-dry-run", action="store_true")
    parser.add_argument("--reset-state", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    outputs_dir = data_root / "outputs"
    exp_root = outputs_dir / args.experiment_name
    exp_root.mkdir(parents=True, exist_ok=True)
    state_path = exp_root / "stage1_state.json"

    if args.reset_state and state_path.exists():
        state_path.unlink()
    state = _load_state(state_path)
    completed: dict[str, str] = state.setdefault("completed_stages", {})
    durations: dict[str, float] = state.setdefault("durations_sec", {})

    # 1. s00_provision
    if "provision" not in completed:
        rel, elapsed = _run_stage(
            stage="provision",
            overrides=[],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["provision"] = str(rel)
        durations["provision"] = round(elapsed, 2)
        _save_state(state_path, state)

    # 2. s01_capture
    if "capture" not in completed:
        rel, elapsed = _run_stage(
            stage="capture",
            overrides=[
                f"stages.capture.dev_n_prompts={args.dev_n_batches}",
                f"stages.capture.batch_size={args.capture_batch_size}",
                f"stages.capture.num_images_per_prompt={args.capture_images_per_prompt}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["capture"] = str(rel)
        durations["capture"] = round(elapsed, 2)
        _save_state(state_path, state)

    # 3. s02_timestep_analysis
    if "timestep_analysis" not in completed:
        rel, elapsed = _run_stage(
            stage="timestep_analysis",
            overrides=[
                f"stages.capture.batch_size={args.capture_batch_size}",
                f"stages.capture.num_images_per_prompt={args.capture_images_per_prompt}",
                f"stages.timestep_analysis.capture_results_dir={completed['capture']}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["timestep_analysis"] = str(rel)
        durations["timestep_analysis"] = round(elapsed, 2)
        _save_state(state_path, state)

    ts_abs_dir = outputs_dir / completed["timestep_analysis"]
    if "raw_channels" not in state or "sae_channels" not in state:
        raw_channels, sae_channels = select_baseline_channels(
            ts_abs_dir,
            num_raw=args.num_raw_channels,
            num_sae=args.num_sae_channels,
        )
        state["raw_channels"] = raw_channels
        state["sae_channels"] = sae_channels
        _save_state(state_path, state)
    else:
        raw_channels = [int(c) for c in state["raw_channels"]]
        sae_channels = [int(c) for c in state["sae_channels"]]

    raw_arg = json.dumps(raw_channels, separators=(",", ":"))
    sae_arg = json.dumps(sae_channels, separators=(",", ":"))
    seeds_arg = json.dumps(build_seeds_for_n_results(args.n_results), separators=(",", ":"))

    # 4. s03_plots
    if "plots" not in completed:
        rel, elapsed = _run_stage(
            stage="plots",
            overrides=[
                f"stages.plots.timestep_analysis_results_dir={completed['timestep_analysis']}",
                f"stages.plots.channels={raw_arg}",
                f"stages.plots.channels_sae={sae_arg}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["plots"] = str(rel)
        durations["plots"] = round(elapsed, 2)
        _save_state(state_path, state)

    # 5. s04_prior
    if "prior" not in completed:
        rel, elapsed = _run_stage(
            stage="prior",
            overrides=[
                f"stages.prior.timestep_analysis_results_dir={completed['timestep_analysis']}",
                f"stages.prior.n_results={args.n_results}",
                f"stages.prior.seeds={seeds_arg}",
                f"stages.prior.channels={raw_arg}",
                f"stages.prior.channels_sae={sae_arg}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["prior"] = str(rel)
        durations["prior"] = round(elapsed, 2)
        _save_state(state_path, state)

    # 6. s05_deep_dream
    if "deep_dream" not in completed:
        rel, elapsed = _run_stage(
            stage="deep_dream",
            overrides=[
                f"stages.deep_dream.timestep_analysis_results_dir={completed['timestep_analysis']}",
                f"stages.deep_dream.prior_results_dir={completed['prior']}",
                f"stages.deep_dream.n_results={args.n_results}",
                f"stages.deep_dream.seeds={seeds_arg}",
                f"stages.deep_dream.num_steps={args.deep_dream_steps}",
                f"stages.deep_dream.channels={raw_arg}",
                f"stages.deep_dream.channels_sae={sae_arg}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["deep_dream"] = str(rel)
        durations["deep_dream"] = round(elapsed, 2)
        _save_state(state_path, state)

    # 7. s06_representation
    if "representation" not in completed:
        rel, elapsed = _run_stage(
            stage="representation",
            overrides=[
                f"stages.representation.timestep_analysis_results_dir={completed['timestep_analysis']}",
                f"stages.representation.prior_results_dir={completed['prior']}",
                f"stages.representation.deep_dream_results_dir_noise={completed['deep_dream']}",
            ],
            data_root=data_root,
            experiment_name=args.experiment_name,
        )
        completed["representation"] = str(rel)
        durations["representation"] = round(elapsed, 2)
        _save_state(state_path, state)

    plots_dir = outputs_dir / completed["plots"]
    prior_dir = outputs_dir / completed["prior"]
    dd_dir = outputs_dir / completed["deep_dream"]
    repr_dir = outputs_dir / completed["representation"]

    verification = verify_stage1_outputs(
        data_root=data_root,
        plots_dir=plots_dir,
        prior_dir=prior_dir,
        deep_dream_dir=dd_dir,
        representation_dir=repr_dir,
        raw_channels=raw_channels,
        sae_channels=sae_channels,
    )

    watchdog_report: Optional[dict[str, Any]] = None
    if not args.skip_watchdog_dry_run:
        watchdog_report = run_watchdog_dry_run_check()

    py_compile = subprocess.run(
        [sys.executable, "-m", "py_compile", str(REPO_ROOT / "scripts" / "inspector.py")],
        check=False,
    )
    if py_compile.returncode != 0:
        raise RuntimeError("scripts/inspector.py failed syntax check")

    report_path = exp_root / "stage1_verification_report.json"
    report = {
        "experiment_name": args.experiment_name,
        "data_root": str(data_root),
        "completed_stages": completed,
        "durations_sec": durations,
        "verification": verification,
        "watchdog_dry_run": watchdog_report,
        "status": "PASSED",
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    bundle_path = exp_root / "stage1_artifacts_bundle.tar.gz"
    bundled_files = package_compact_bundle(
        bundle_path=bundle_path,
        outputs_dir=outputs_dir,
        report_path=report_path,
        plots_dir=plots_dir,
        prior_dir=prior_dir,
        deep_dream_dir=dd_dir,
        representation_dir=repr_dir,
        raw_channels=raw_channels,
        sae_channels=sae_channels,
    )
    print(
        f"[stage1] Stage 1 Baseline PASSED! Packaged {bundled_files} artifact files into {bundle_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
