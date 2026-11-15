from pathlib import Path

import hydra
from omegaconf import OmegaConf
import pytest

from diffusion_deep_dream_research.config.config_schema import (
    ExperimentConfig,
    register_configs,
)

CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")
ALL_STAGES = [
    "provision",
    "capture",
    "timestep_analysis",
    "plots",
    "prior",
    "deep_dream",
    "representation",
]


@pytest.mark.parametrize("infra", ["brev", "local", "athena"])
@pytest.mark.parametrize("stage", ALL_STAGES)
def test_hydra_composition_all_stages(infra, stage, monkeypatch):
    monkeypatch.setenv("PLG_GROUPS_STORAGE", "/tmp/plg")
    register_configs()
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[f"stage={stage}", f"infrastructure={infra}"],
        )
    obj = OmegaConf.to_object(cfg)
    assert isinstance(obj, ExperimentConfig)
    assert obj.infrastructure_name == infra


def test_brev_defaults_and_channel_overrides(monkeypatch, tmp_path):
    custom_root = tmp_path / "brev_data"
    monkeypatch.setenv("BREV_DATA_ROOT", str(custom_root))
    register_configs()
    with hydra.initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "stage=prior",
                "infrastructure=brev",
                "stages.plots.channels=[1,3,5]",
                "stages.prior.channels_sae=[10,20]",
                "stages.deep_dream.channels=[2,4]",
            ],
        )
    obj = OmegaConf.to_object(cfg)
    assert isinstance(obj, ExperimentConfig)
    assert obj.fabric.accelerator == "cuda"
    assert obj.fabric.strategy == "auto"
    assert obj.fabric.devices == "auto"
    assert obj.brev is not None
    assert obj.brev.profile == "a100"
    assert obj.brev.idle_timeout_min == 15
    assert obj.brev.persistent_disk_gb == 250
    assert str(obj.data_root) == str(custom_root)
    assert obj.stages["plots"].channels == [1, 3, 5]
    assert obj.stages["prior"].channels_sae == [10, 20]
    assert obj.stages["deep_dream"].channels == [2, 4]
