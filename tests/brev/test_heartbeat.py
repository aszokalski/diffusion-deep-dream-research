import json
from types import SimpleNamespace

import pytest

from diffusion_deep_dream_research.utils.heartbeat import HeartbeatReporter


def test_touch_writes_valid_json_and_throttles(tmp_path):
    hb_path = tmp_path / ".heartbeat"
    reporter = HeartbeatReporter(path=hb_path, enabled=True, default_min_interval_sec=60.0)

    assert reporter.touch(note="first_step") is True
    assert hb_path.exists()
    data = json.loads(hb_path.read_text(encoding="utf-8"))
    assert data["note"] == "first_step"
    assert isinstance(data["pid"], int)
    assert isinstance(data["timestamp"], float)

    # Immediate non-forced call should be throttled
    assert reporter.touch(note="second_step") is False
    data_after = json.loads(hb_path.read_text(encoding="utf-8"))
    assert data_after["note"] == "first_step"

    # Forced call bypasses throttle
    assert reporter.touch(note="forced_step", force=True) is True
    data_forced = json.loads(hb_path.read_text(encoding="utf-8"))
    assert data_forced["note"] == "forced_step"


def test_guard_writes_start_and_done_on_exception(tmp_path):
    hb_path = tmp_path / ".heartbeat"
    reporter = HeartbeatReporter(path=hb_path, enabled=True, default_min_interval_sec=60.0)

    with pytest.raises(RuntimeError, match="boom"):
        with reporter.guard("Stage.capture"):
            start_data = json.loads(hb_path.read_text(encoding="utf-8"))
            assert start_data["note"] == "start:Stage.capture"
            raise RuntimeError("boom")

    done_data = json.loads(hb_path.read_text(encoding="utf-8"))
    assert done_data["note"] == "done:Stage.capture"


def test_from_config_activation_rules(tmp_path, monkeypatch):
    monkeypatch.delenv("BREV_HEARTBEAT_FILE", raising=False)
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))

    local_cfg = SimpleNamespace(infrastructure_name="local", brev=None)
    local_hb = HeartbeatReporter.from_config(local_cfg)  # type: ignore[arg-type]
    assert local_hb.enabled is False
    assert local_hb.touch(force=True) is False
    assert not (tmp_path / ".heartbeat").exists()

    athena_cfg = SimpleNamespace(infrastructure_name="athena", brev=None)
    assert HeartbeatReporter.from_config(athena_cfg).enabled is False  # type: ignore[arg-type]

    brev_cfg = SimpleNamespace(
        infrastructure_name="brev",
        brev=SimpleNamespace(remote_workspace_root=str(tmp_path / "remote_ws")),
    )
    brev_hb = HeartbeatReporter.from_config(brev_cfg)  # type: ignore[arg-type]
    assert brev_hb.enabled is True
    assert brev_hb.path == tmp_path / "remote_ws" / ".heartbeat"
    assert brev_hb.touch(note="brev_ok", force=True) is True
    assert brev_hb.path.exists()

    env_path = tmp_path / "env_hb"
    monkeypatch.setenv("BREV_HEARTBEAT_FILE", str(env_path))
    forced_local_hb = HeartbeatReporter.from_config(local_cfg)  # type: ignore[arg-type]
    assert forced_local_hb.enabled is True
    assert forced_local_hb.path == env_path


def test_unwritable_path_fails_safely(tmp_path):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x", encoding="utf-8")
    reporter = HeartbeatReporter(path=blocker / "nested" / ".heartbeat", enabled=True)
    assert reporter.touch(note="should_not_raise", force=True) is False
