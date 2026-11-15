import os
from pathlib import Path
import subprocess
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
WATCHDOG_SCRIPT = REPO_ROOT / "scripts" / "brev" / "brev-idle-watchdog.sh"


def _make_fake_env(
    tmp_path: Path,
    *,
    gpu_util: str = "0",
    who_output: str = "",
    pgrep_exit: int = 1,
    max_loops: int = 20,
    idle_threshold: int = 15,
) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    workspace = tmp_path / "workspace"
    bin_dir.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)

    fake_nvidia_smi = bin_dir / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        'if echo "$*" | grep -q "memory.used"; then echo "38000"; exit 0; fi\n'
        f'echo "{gpu_util}"\n',
        encoding="utf-8",
    )
    fake_who = bin_dir / "who"
    fake_who.write_text(f"#!/bin/sh\nprintf '%s' {who_output!r}\n", encoding="utf-8")
    fake_pgrep = bin_dir / "pgrep"
    fake_pgrep.write_text(f"#!/bin/sh\nexit {pgrep_exit}\n", encoding="utf-8")

    for binary in (fake_nvidia_smi, fake_who, fake_pgrep):
        binary.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "WORKSPACE_DIR": str(workspace),
            "HEARTBEAT_FILE": str(workspace / ".heartbeat"),
            "PAUSE_SENTINEL": str(workspace / ".watchdog_pause"),
            "LOG_FILE": str(workspace / "watchdog.log"),
            "IDLE_THRESHOLD_MINUTES": str(idle_threshold),
            "CHECK_INTERVAL_SECONDS": "0",
            "BOOT_GRACE_PERIOD_SECONDS": "0",
            "NET_RX_SAMPLE_SECONDS": "0",
            "HEARTBEAT_MAX_AGE_SECONDS": "1200",
            "BREV_WATCHDOG_DRY_RUN": "1",
            "BREV_WATCHDOG_MAX_LOOPS": str(max_loops),
        }
    )
    return env


def test_watchdog_triggers_dry_run_poweroff_after_15_idle_ticks(tmp_path):
    env = _make_fake_env(tmp_path, gpu_util="0", pgrep_exit=1, max_loops=20)
    # Even a fresh leftover .heartbeat file must not delay idle shutdown after process exits
    Path(env["HEARTBEAT_FILE"]).write_text('{"note": "done"}', encoding="utf-8")

    res = subprocess.run(
        ["bash", str(WATCHDOG_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "15/15 min" in res.stdout
    assert "[DRY-RUN] Would execute poweroff now" in res.stdout


def test_watchdog_stays_active_with_gpu_utilization(tmp_path):
    env = _make_fake_env(tmp_path, gpu_util="42", pgrep_exit=1, max_loops=5)
    res = subprocess.run(
        ["bash", str(WATCHDOG_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "[DRY-RUN] Would execute poweroff now" not in res.stdout
    assert "idle_counter=0" in res.stdout


def test_watchdog_respects_pause_sentinel(tmp_path):
    env = _make_fake_env(tmp_path, gpu_util="0", pgrep_exit=1, max_loops=20)
    Path(env["PAUSE_SENTINEL"]).touch()
    res = subprocess.run(
        ["bash", str(WATCHDOG_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "Pause sentinel detected" in res.stdout
    assert "[DRY-RUN] Would execute poweroff now" not in res.stdout


def test_watchdog_cpu_stage_kept_alive_by_fresh_heartbeat(tmp_path):
    env = _make_fake_env(tmp_path, gpu_util="0", pgrep_exit=0, max_loops=5)
    Path(env["HEARTBEAT_FILE"]).write_text('{"note": "plots:ch_1"}', encoding="utf-8")
    res = subprocess.run(
        ["bash", str(WATCHDOG_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "idle_counter=0" in res.stdout
    assert "Deadlock suspected" not in res.stdout


def test_watchdog_detects_deadlocked_process_with_stale_heartbeat(tmp_path):
    env = _make_fake_env(tmp_path, gpu_util="0", pgrep_exit=0, max_loops=20)
    hb = Path(env["HEARTBEAT_FILE"])
    hb.write_text('{"note": "stalled"}', encoding="utf-8")
    stale_ts = time.time() - 2500.0
    os.utime(hb, (stale_ts, stale_ts))

    res = subprocess.run(
        ["bash", str(WATCHDOG_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "Deadlock suspected" in res.stdout
    assert "[DRY-RUN] Would execute poweroff now" in res.stdout
