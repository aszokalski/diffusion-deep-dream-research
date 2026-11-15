import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import gdown
import hydra
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
from safetensors.torch import save_file
from submodules.SAeUron.SAE.config import SaeConfig
from submodules.SAeUron.SAE.sae import Sae
import torch

from diffusion_deep_dream_research.config.config_schema import (
    AssetSourceType,
    AssetType,
    ExperimentConfig,
    register_configs,
)
from diffusion_deep_dream_research.core.data.unique_prompt_dataset import UniquePromptDataset
from diffusion_deep_dream_research.stages import s00_provision
from diffusion_deep_dream_research.stages.s00_provision import run_provision
from diffusion_deep_dream_research.stages.s02_timestep_analysis import run_timestep_analysis
from diffusion_deep_dream_research.stages.s03_plots import run_plots
from diffusion_deep_dream_research.stages.s06_representation import run_representation

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = str(REPO_ROOT / "conf")


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_brev_remote_runner_dry_run_and_host_resolution(tmp_path, monkeypatch):
    runner = _load_script_module("brev_remote_runner", "scripts/brev/brev-remote-runner.py")
    brev_ssh_cfg = tmp_path / "brev_ssh_config"
    brev_ssh_cfg.write_text("Host flux2-included-host\n  HostName 9.9.9.9\n", encoding="utf-8")
    ssh_cfg = tmp_path / "ssh_config"
    ssh_cfg.write_text(
        f'Include "{brev_ssh_cfg}"\n'
        "Host other-box\n  HostName 1.2.3.4\nHost flux2-interpretability-ssh\n  HostName 5.6.7.8\n",
        encoding="utf-8",
    )
    aliases = runner.discover_ssh_hosts(ssh_cfg)
    assert aliases == ["flux2-included-host", "other-box", "flux2-interpretability-ssh"]

    assert runner.resolve_remote_target("custom-alias", "flux2-interpretability", None) == "custom-alias"
    assert runner.resolve_remote_target("custom-alias", "flux2-interpretability", "nvidia") == "nvidia@custom-alias"
    monkeypatch.setenv("BREV_SSH_HOST", "custom-alias")
    assert runner.resolve_remote_target(None, "flux2-interpretability", None) == "custom-alias"
    assert runner.resolve_remote_target(None, "flux2-interpretability", "ubuntu") == "ubuntu@custom-alias"
    monkeypatch.delenv("BREV_SSH_HOST", raising=False)
    assert runner.resolve_remote_target("10.0.0.2", "flux2-interpretability", None) == "ubuntu@10.0.0.2"
    assert runner.resolve_remote_target("10.0.0.2", "flux2-interpretability", "ubuntu") == "ubuntu@10.0.0.2"

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "brev" / "brev-remote-runner.py"),
            "--dry-run",
            "--host",
            "flux2-interpretability",
            "--setup",
            "--run-stage1-baseline",
            "--watchdog-dry-run",
            "--pull-outputs",
            "--stop",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "rsync -az --delete" in res.stdout
    assert "setup-brev-env.sh" in res.stdout
    assert "run-stage1-baseline.py" in res.stdout
    assert "brev-idle-watchdog.sh" in res.stdout
    assert "stage1_artifacts_bundle.tar.gz" in res.stdout
    assert "brev stop flux2-interpretability" in res.stdout


def test_parse_output_dir_and_synthetic_stage1_pipeline(tmp_path, monkeypatch):
    baseline = _load_script_module("run_stage1_baseline", "scripts/brev/run-stage1-baseline.py")
    assert baseline.build_seeds_for_n_results(3) == [1024, 1111, 4359]
    assert baseline.build_seeds_for_n_results(5) == [1024, 1111, 4359, 3248, 1026]
    assert baseline.build_seeds_for_n_results(7) == [1024, 1111, 4359, 3248, 1026, 1027, 1028]
    outputs_dir = tmp_path / "data" / "outputs"
    assets_dir = tmp_path / "data" / "assets"
    exp = "unit_stage1"

    parsed = baseline.parse_relative_output_dir(
        f"Done! Results at:\n [relative to outputs] {exp}/Stage.capture/2026-01-01/00-00-00\n",
        outputs_dir,
        exp,
        "capture",
    )
    assert parsed == Path(f"{exp}/Stage.capture/2026-01-01/00-00-00")

    # Fallback scan when stdout lacks line
    fallback_dir = outputs_dir / exp / "Stage.capture" / "2026-01-01" / "00-00-01"
    fallback_dir.mkdir(parents=True)
    assert baseline.parse_relative_output_dir("no marker", outputs_dir, exp, "capture") == Path(
        f"{exp}/Stage.capture/2026-01-01/00-00-01"
    )

    # Synthetic s00 assets (including offline Sae serialization check)
    (assets_dir / "style50").mkdir(parents=True)
    (assets_dir / "style50" / "model_index.json").write_text("{}", encoding="utf-8")
    (assets_dir / "UnlearnCanvasMetadata.jsonl").write_text("{}\n", encoding="utf-8")
    sae = Sae(d_in=8, cfg=SaeConfig(expansion_factor=2, normalize_decoder=True))
    sae.save_to_disk(assets_dir / "saeuron" / "unet.up_blocks.1.attentions.1")
    reloaded = Sae.load_from_disk(assets_dir / "saeuron" / "unet.up_blocks.1.attentions.1")
    assert reloaded.num_latents == 16

    # Synthetic s01_capture outputs: 16 raw channels, 64 sparse SAE channels (channels 0..9 dead)
    cap_rel = Path(exp) / "Stage.capture" / "2026-01-01" / "00-00-00"
    cap_dir = outputs_dir / cap_rel
    batch_dir = cap_dir / "fabric_rank_0" / "batch_00000"
    (batch_dir / "generated_images").mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (16, 16), color=(i * 40, 20, 80)).save(
            batch_dir / "generated_images" / f"image_{i:04d}.png"
        )
    (batch_dir / "prompts.json").write_text(json.dumps(["p0", "p1", "p2", "p3"]), encoding="utf-8")

    for ts in (100, 500, 900):
        ts_dir = batch_dir / f"timestep_{ts:04d}"
        ts_dir.mkdir(parents=True)
        raw = torch.zeros(4, 16)
        raw[:, [11, 13]] = 5.0
        raw[:, [12, 14]] = 3.0
        enc = torch.zeros(4, 64)
        enc[:, [25, 42]] = 7.0
        enc[:, [33, 55]] = 4.0
        save_file({"activations": raw}, ts_dir / "capture_raw.safetensors")
        save_file({"activations": enc}, ts_dir / "capture_encoded.safetensors")

    register_configs()
    monkeypatch.setenv("BREV_DATA_ROOT", str(tmp_path / "data"))

    # Run s02_timestep_analysis
    ts_rel = Path(exp) / "Stage.timestep_analysis" / "2026-01-01" / "00-00-00"
    ts_abs = outputs_dir / ts_rel
    ts_abs.mkdir(parents=True)
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_ts = hydra.compose(
            config_name="config",
            overrides=[
                "stage=timestep_analysis",
                "infrastructure=brev",
                f"experiment_name={exp}",
                "stages.capture.batch_size=2",
                "stages.capture.num_images_per_prompt=2",
                "stages.timestep_analysis.top_k=2",
                f"stages.timestep_analysis.capture_results_dir={cap_rel}",
            ],
        )
    orig_cwd = os.getcwd()
    try:
        os.chdir(ts_abs)
        run_timestep_analysis(OmegaConf.to_object(cfg_ts))  # type: ignore[arg-type]
    finally:
        os.chdir(orig_cwd)

    raw_ch, sae_ch = baseline.select_baseline_channels(ts_abs, num_raw=2, num_sae=2)
    assert set(raw_ch) == {11, 13}
    assert set(sae_ch) == {25, 42}

    # Run s03_plots filtered strictly to selected channels
    plots_dir = outputs_dir / exp / "Stage.plots" / "2026-01-01" / "00-00-00"
    plots_dir.mkdir(parents=True)
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_plots = hydra.compose(
            config_name="config",
            overrides=[
                "stage=plots",
                "infrastructure=brev",
                f"experiment_name={exp}",
                f"stages.plots.timestep_analysis_results_dir={ts_rel}",
                f"stages.plots.channels={json.dumps(raw_ch, separators=(',', ':'))}",
                f"stages.plots.channels_sae={json.dumps(sae_ch, separators=(',', ':'))}",
            ],
        )
    try:
        os.chdir(plots_dir)
        run_plots(OmegaConf.to_object(cfg_plots))  # type: ignore[arg-type]
    finally:
        os.chdir(orig_cwd)

    # Create synthetic s04_prior & s05_deep_dream matching stage output schemas
    prior_rel = Path(exp) / "Stage.prior" / "2026-01-01" / "00-00-00"
    prior_dir = outputs_dir / prior_rel
    dd_rel = Path(exp) / "Stage.deep_dream" / "2026-01-01" / "00-00-00"
    dd_dir = outputs_dir / dd_rel

    for channels, suffix in ((raw_ch, ""), (sae_ch, "_sae")):
        for ch in channels:
            ch_p = prior_dir / "fabric_rank_0" / f"priors{suffix}" / f"channel_{ch:04d}"
            (ch_p / "images").mkdir(parents=True)
            (ch_p / "latents").mkdir(parents=True)
            Image.new("RGB", (16, 16), color=(10, 120, 200)).save(
                ch_p / "images" / "prior_image_0000.png"
            )
            save_file({"latent": torch.zeros(4, 8, 8)}, ch_p / "latents" / "prior_latent_0000.safetensors")

            ch_dd = (
                dd_dir
                / "fabric_rank_0"
                / f"deep_dream{suffix}"
                / f"channel_{ch:04d}"
                / "timestep_0500"
            )
            (ch_dd / "images").mkdir(parents=True)
            (ch_dd / "latents").mkdir(parents=True)
            Image.new("RGB", (16, 16), color=(220, 80, 40)).save(
                ch_dd / "images" / "deep_dream_image_0000.png"
            )
            save_file({"latent": torch.zeros(4, 8, 8)}, ch_dd / "latents" / "deep_dream_latent_0000.safetensors")
            (ch_dd / "stats.json").write_text(
                json.dumps(
                    {
                        "step": 99,
                        "activation": float(np.pi),
                        "penalties": {"TotalVariationPenalty": 0.1},
                        "total_loss": -3.0,
                    }
                ),
                encoding="utf-8",
            )

    # Run s06_representation
    repr_dir = outputs_dir / exp / "Stage.representation" / "2026-01-01" / "00-00-00"
    repr_dir.mkdir(parents=True)
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg_repr = hydra.compose(
            config_name="config",
            overrides=[
                "stage=representation",
                "infrastructure=brev",
                f"experiment_name={exp}",
                f"stages.representation.timestep_analysis_results_dir={ts_rel}",
                f"stages.representation.prior_results_dir={prior_rel}",
                f"stages.representation.deep_dream_results_dir_noise={dd_rel}",
            ],
        )
    try:
        os.chdir(repr_dir)
        obj_repr: ExperimentConfig = OmegaConf.to_object(cfg_repr)  # type: ignore[assignment]
        run_representation(obj_repr)
    finally:
        os.chdir(orig_cwd)

    summary = baseline.verify_stage1_outputs(
        data_root=tmp_path / "data",
        plots_dir=plots_dir,
        prior_dir=prior_dir,
        deep_dream_dir=dd_dir,
        representation_dir=repr_dir,
        raw_channels=raw_ch,
        sae_channels=sae_ch,
    )
    assert len(summary["plots"]["raw"]) == 2
    assert len(summary["plots"]["sae"]) == 2

    report_path = outputs_dir / exp / "stage1_verification_report.json"
    report_path.write_text(json.dumps(summary), encoding="utf-8")
    bundle_path = outputs_dir / exp / "stage1_artifacts_bundle.tar.gz"
    count = baseline.package_compact_bundle(
        bundle_path=bundle_path,
        outputs_dir=outputs_dir,
        report_path=report_path,
        plots_dir=plots_dir,
        prior_dir=prior_dir,
        deep_dream_dir=dd_dir,
        representation_dir=repr_dir,
        raw_channels=raw_ch,
        sae_channels=sae_ch,
    )
    assert count >= 15
    assert bundle_path.exists() and bundle_path.stat().st_size > 0


def test_rsync_rules_preserve_core_data_and_protect_remote_saeuron(tmp_path):
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    (src / "diffusion_deep_dream_research" / "core" / "data").mkdir(parents=True)
    (src / "diffusion_deep_dream_research" / "core" / "data" / "unique_prompt_dataset.py").write_text(
        "# dataset\n", encoding="utf-8"
    )
    (src / "data").mkdir(parents=True)
    (src / "data" / "ignored.bin").write_bytes(b"ignored")

    (dest / "submodules" / "SAeUron").mkdir(parents=True)
    (dest / "submodules" / "SAeUron" / "keep.txt").write_text("keep", encoding="utf-8")

    rules = REPO_ROOT / "scripts" / "brev" / "rsync-rules.txt"
    res = subprocess.run(
        ["rsync", "-az", "--delete", "--filter", f"merge {rules}", f"{src}/", f"{dest}/"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (dest / "diffusion_deep_dream_research/core/data/unique_prompt_dataset.py").exists()
    assert not (dest / "data/ignored.bin").exists()
    assert (dest / "submodules/SAeUron/keep.txt").exists()


def test_s00_provision_handles_gdown_with_and_without_remaining_ok(tmp_path, monkeypatch):
    monkeypatch.setenv("BREV_HEARTBEAT_FILE", str(tmp_path / ".heartbeat"))

    # Case 1: gdown >= 6 signature without `remaining_ok`
    assets_v6 = tmp_path / "assets_v6"
    style_v6 = assets_v6 / "style50"

    def fake_v6(url=None, output=None, quiet=False):
        del url, quiet
        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model_index.json").write_text("{}", encoding="utf-8")
        return [str(out_dir / "model_index.json")]

    monkeypatch.setattr(gdown, "download_folder", fake_v6)
    cfg_v6 = SimpleNamespace(
        assets_dir=assets_v6,
        infrastructure_name="brev",
        models={
            "style50": SimpleNamespace(
                name="style50",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/drive/folders/fake_id",
                path=style_v6,
                asset_type=AssetType.model,
            )
        },
        datasets={},
    )
    run_provision(cfg_v6)  # type: ignore[arg-type]
    assert (style_v6 / "model_index.json").exists()

    # Case 2: gdown 5.x signature with `remaining_ok`
    assets_v5 = tmp_path / "assets_v5"
    style_v5 = assets_v5 / "style50"
    observed = {}

    def fake_v5(url=None, output=None, quiet=False, remaining_ok=False):
        del url, quiet
        observed["remaining_ok"] = remaining_ok
        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model_index.json").write_text("{}", encoding="utf-8")
        return [str(out_dir / "model_index.json")]

    monkeypatch.setattr(gdown, "download_folder", fake_v5)
    cfg_v5 = SimpleNamespace(
        assets_dir=assets_v5,
        infrastructure_name="brev",
        models={
            "style50": SimpleNamespace(
                name="style50",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/drive/folders/fake_id",
                path=style_v5,
                asset_type=AssetType.model,
            )
        },
        datasets={},
    )
    run_provision(cfg_v5)  # type: ignore[arg-type]
    assert observed["remaining_ok"] is True
    assert (style_v5 / "model_index.json").exists()

    # Case 3: style50 falls back to HuggingFace mirror when gdown folder fails
    assets_hf = tmp_path / "assets_hf"
    style_hf = assets_hf / "style50"

    def fake_empty(url=None, output=None, quiet=False):
        del url, quiet
        Path(output).mkdir(parents=True, exist_ok=True)
        return None

    hf_calls = {}

    def fake_snapshot_download(*, repo_id, local_dir, repo_type, allow_patterns, ignore_patterns):
        hf_calls["repo_id"] = repo_id
        hf_calls["repo_type"] = repo_type
        hf_calls["allow_patterns"] = allow_patterns
        hf_calls["ignore_patterns"] = ignore_patterns
        ckpt_dir = Path(local_dir) / "diffusion" / "diffuser" / "style50"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "model_index.json").write_text("{}", encoding="utf-8")
        return str(local_dir)

    monkeypatch.setattr(gdown, "download_folder", fake_empty)
    monkeypatch.setattr(s00_provision, "snapshot_download", fake_snapshot_download)
    cfg_hf = SimpleNamespace(
        assets_dir=assets_hf,
        infrastructure_name="brev",
        models={
            "style50": SimpleNamespace(
                name="style50",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/drive/folders/fake_id",
                path=style_hf,
                asset_type=AssetType.model,
            )
        },
        datasets={},
    )
    run_provision(cfg_hf)  # type: ignore[arg-type]
    assert hf_calls["repo_id"] == "NormalUhr/UnlearnCanvas-ckpts"
    assert (style_hf / "model_index.json").exists()
    assert not (assets_hf / ".tmp_style50_hf").exists()

    # Case 4: Incomplete download fails loudly for non-style50 gdrive folder
    assets_fail = tmp_path / "assets_fail"
    other_fail = assets_fail / "other_gdrive_model"

    monkeypatch.setattr(gdown, "download_folder", fake_empty)
    cfg_fail = SimpleNamespace(
        assets_dir=assets_fail,
        infrastructure_name="brev",
        models={
            "other_gdrive_model": SimpleNamespace(
                name="other_gdrive_model",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/drive/folders/fake_id",
                path=other_fail,
                asset_type=AssetType.model,
            )
        },
        datasets={},
    )
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        run_provision(cfg_fail)  # type: ignore[arg-type]

    # Case 5: gdown.download without `fuzzy` kwarg succeeds without TypeError
    assets_file_nofuzzy = tmp_path / "assets_file_nofuzzy"
    meta_nofuzzy = assets_file_nofuzzy / "UnlearnCanvasMetadata.jsonl"

    def fake_download_no_fuzzy(url=None, output=None, quiet=False):
        del url, quiet
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text('{"text": "An Dog image in Sketch style."}\n', encoding="utf-8")
        return str(out_path)

    monkeypatch.setattr(gdown, "download", fake_download_no_fuzzy)
    cfg_file_nofuzzy = SimpleNamespace(
        assets_dir=assets_file_nofuzzy,
        infrastructure_name="brev",
        models={},
        datasets={
            "UnlearnCanvasMetadata": SimpleNamespace(
                name="UnlearnCanvasMetadata.jsonl",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/uc?id=fake_file_id",
                path=meta_nofuzzy,
                asset_type=AssetType.dataset,
            )
        },
    )
    run_provision(cfg_file_nofuzzy)  # type: ignore[arg-type]
    assert meta_nofuzzy.is_file()
    assert meta_nofuzzy.stat().st_size > 0

    # Case 6: UnlearnCanvasMetadata.jsonl falls back to HfApi().list_repo_files when gdown returns None
    assets_meta_hf = tmp_path / "assets_meta_hf"
    meta_hf = assets_meta_hf / "UnlearnCanvasMetadata.jsonl"

    def fake_download_none(url=None, output=None, quiet=False):
        del url, output, quiet
        return None

    class FakeHfApi:
        def list_repo_files(self, *, repo_id, repo_type):
            assert repo_type == "dataset"
            if repo_id == "quickjkee/unlearn_canvas":
                return ["README.md"]
            assert repo_id == "OPTML-Group/UnlearnCanvas"
            return [
                "README.md",
                "Seed_Image/Architectures/0.jpg",
                "Watercolor/Dog/2.jpg",
                "Van_Gogh/Architectures/1.jpg",
                "Van_Gogh/Architectures/2.jpg",
            ]

    monkeypatch.setattr(gdown, "download", fake_download_none)
    monkeypatch.setattr(s00_provision, "HfApi", FakeHfApi)
    cfg_meta_hf = SimpleNamespace(
        assets_dir=assets_meta_hf,
        infrastructure_name="brev",
        models={},
        datasets={
            "UnlearnCanvasMetadata": SimpleNamespace(
                name="UnlearnCanvasMetadata.jsonl",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/uc?id=fake_file_id",
                path=meta_hf,
                asset_type=AssetType.dataset,
            )
        },
    )
    run_provision(cfg_meta_hf)  # type: ignore[arg-type]
    assert meta_hf.is_file()
    lines = [json.loads(line) for line in meta_hf.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"text": "An Architectures image in Van Gogh style."},
        {"text": "An Dog image in Watercolor style."},
    ]
    assert not (assets_meta_hf / ".tmp_unlearn_canvas_hf").exists()

    # Case 7: UnlearnCanvasMetadata.jsonl extracts SAeUron const.py via AST without importing deps
    class FakeArchiveHfApi:
        def list_repo_files(self, *, repo_id, repo_type):
            assert repo_type == "dataset"
            del repo_id
            return ["README.md", "UnlearnCanvas.tar.gz"]

    proj_saeuron = tmp_path / "proj_saeuron"
    const_py = proj_saeuron / "submodules" / "SAeUron" / "UnlearnCanvas_resources" / "const.py"
    const_py.parent.mkdir(parents=True, exist_ok=True)
    const_py.write_text(
        'import nonexistent_pkg_xyz\n'
        'theme_available = ["Seed_Images", "Cubism", "Pop_Art"]\n'
        'class_available = ["Cats", "Dogs"]\n',
        encoding="utf-8",
    )
    assets_saeuron = tmp_path / "assets_saeuron"
    meta_saeuron = assets_saeuron / "UnlearnCanvasMetadata.jsonl"
    monkeypatch.setattr(s00_provision, "HfApi", FakeArchiveHfApi)
    cfg_saeuron = SimpleNamespace(
        project_root=proj_saeuron,
        assets_dir=assets_saeuron,
        infrastructure_name="brev",
        models={},
        datasets={
            "UnlearnCanvasMetadata": SimpleNamespace(
                name="UnlearnCanvasMetadata.jsonl",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/uc?id=fake_file_id",
                path=meta_saeuron,
                asset_type=AssetType.dataset,
            )
        },
    )
    run_provision(cfg_saeuron)  # type: ignore[arg-type]
    saeuron_lines = [
        json.loads(line) for line in meta_saeuron.read_text(encoding="utf-8").splitlines()
    ]
    assert saeuron_lines == [
        {"text": "An Cats image in Cubism style."},
        {"text": "An Cats image in Pop Art style."},
        {"text": "An Dogs image in Cubism style."},
        {"text": "An Dogs image in Pop Art style."},
    ]

    # Case 8: Canonical Style50 x 20-object fallback writes 1000 prompts readable by UniquePromptDataset
    proj_empty = tmp_path / "proj_empty"
    proj_empty.mkdir(parents=True, exist_ok=True)
    assets_canonical = tmp_path / "assets_canonical"
    meta_canonical = assets_canonical / "UnlearnCanvasMetadata.jsonl"
    cfg_canonical = SimpleNamespace(
        project_root=proj_empty,
        assets_dir=assets_canonical,
        infrastructure_name="brev",
        models={},
        datasets={
            "UnlearnCanvasMetadata": SimpleNamespace(
                name="UnlearnCanvasMetadata.jsonl",
                source_type=AssetSourceType.gdrive,
                url="https://drive.google.com/uc?id=fake_file_id",
                path=meta_canonical,
                asset_type=AssetType.dataset,
            )
        },
    )
    run_provision(cfg_canonical)  # type: ignore[arg-type]
    raw_lines = meta_canonical.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 1000
    assert all("text" in json.loads(line) for line in raw_lines)
    ds = UniquePromptDataset(meta_canonical)
    assert len(ds) == 1000
