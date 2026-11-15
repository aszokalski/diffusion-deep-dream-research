from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Iterator, Optional

from loguru import logger

if TYPE_CHECKING:
    from diffusion_deep_dream_research.config.config_schema import ExperimentConfig


class HeartbeatReporter:
    """Non-blocking throttled heartbeat writer for Brev deadlock protection."""

    def __init__(
        self,
        path: Optional[Path] = None,
        enabled: bool = True,
        default_min_interval_sec: float = 30.0,
    ) -> None:
        if path is not None:
            resolved_path = Path(path)
        elif "BREV_HEARTBEAT_FILE" in os.environ and os.environ["BREV_HEARTBEAT_FILE"].strip():
            resolved_path = Path(os.environ["BREV_HEARTBEAT_FILE"].strip())
        else:
            workspace_dir = os.environ.get("WORKSPACE_DIR", "/home/ubuntu/workspace")
            resolved_path = Path(workspace_dir) / ".heartbeat"

        self.path: Path = resolved_path
        self.enabled: bool = enabled
        self.default_min_interval_sec: float = default_min_interval_sec
        self._last_touch: float = 0.0

    @classmethod
    def from_config(cls, config: "ExperimentConfig") -> "HeartbeatReporter":
        """Build a reporter that is active on Brev or when `BREV_HEARTBEAT_FILE` is set."""
        env_heartbeat = os.environ.get("BREV_HEARTBEAT_FILE", "").strip()
        infra_name = getattr(config, "infrastructure_name", "")
        enabled = bool(env_heartbeat) or infra_name == "brev"

        if env_heartbeat:
            path = Path(env_heartbeat)
        else:
            brev_cfg = getattr(config, "brev", None)
            workspace_root = (
                brev_cfg.remote_workspace_root
                if brev_cfg is not None
                else os.environ.get("WORKSPACE_DIR", "/home/ubuntu/workspace")
            )
            path = Path(workspace_root) / ".heartbeat"

        return cls(path=path, enabled=enabled)

    def touch(
        self,
        note: str = "",
        *,
        force: bool = False,
        min_interval_sec: Optional[float] = None,
    ) -> bool:
        """Atomically update the heartbeat file if enabled and past the throttle interval."""
        if not self.enabled:
            return False

        interval = (
            self.default_min_interval_sec if min_interval_sec is None else min_interval_sec
        )
        now_monotonic = time.monotonic()
        if not force and self._last_touch > 0.0 and (now_monotonic - self._last_touch) < interval:
            return False

        payload = {
            "pid": os.getpid(),
            "timestamp": time.time(),
            "cwd": os.getcwd(),
            "note": note,
        }
        tmp_path = self.path.parent / f"{self.path.name}.tmp.{os.getpid()}"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, self.path)
            self._last_touch = now_monotonic
            return True
        except OSError as exc:
            logger.debug(f"Unable to write heartbeat file {self.path}: {exc}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    @contextmanager
    def guard(self, stage_name: str) -> Iterator["HeartbeatReporter"]:
        """Emit forced start and completion heartbeats around a stage execution."""
        self.touch(note=f"start:{stage_name}", force=True)
        try:
            yield self
        finally:
            self.touch(note=f"done:{stage_name}", force=True)
