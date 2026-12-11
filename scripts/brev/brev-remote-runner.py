#!/usr/bin/env python3
"""Local-to-NVIDIA-Brev dispatcher for setup, rsync, baseline execution, and stop."""

import argparse
import glob
import ipaddress
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
RSYNC_RULES = REPO_ROOT / "scripts" / "brev" / "rsync-rules.txt"
DEFAULT_INSTANCE_NAME = "flux2-interpretability"
DEFAULT_REMOTE_WORKSPACE = "/home/ubuntu/workspace"
DEFAULT_REMOTE_REPO = f"{DEFAULT_REMOTE_WORKSPACE}/diffusion-deep-dream-research"
DEFAULT_REMOTE_USER = "ubuntu"


def discover_ssh_hosts(ssh_config_path: Optional[Path] = None) -> list[str]:
    """Read Host aliases from `~/.ssh/config` (following `Include`) and `~/.brev/ssh_config`."""
    candidates = (
        [ssh_config_path]
        if ssh_config_path is not None
        else [Path.home() / ".ssh" / "config", Path.home() / ".brev" / "ssh_config"]
    )
    hosts: list[str] = []
    seen_hosts: set[str] = set()
    visited_files: set[Path] = set()

    def _scan_config(cfg_path: Path) -> None:
        try:
            resolved = cfg_path.resolve()
        except OSError:
            return
        if resolved in visited_files or not cfg_path.is_file():
            return
        visited_files.add(resolved)

        try:
            lines = cfg_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            inc_match = re.match(r"(?i)^Include\s+(.+)$", stripped)
            if inc_match:
                for raw_pat in shlex.split(inc_match.group(1)):
                    expanded = os.path.expanduser(raw_pat.strip("\"'"))
                    pat_path = Path(expanded)
                    if not pat_path.is_absolute():
                        expanded = str(cfg_path.parent / expanded)
                    for inc_file in sorted(glob.glob(expanded)):
                        _scan_config(Path(inc_file))
                continue

            host_match = re.match(r"(?i)^Host\s+(.+)$", stripped)
            if host_match:
                for token in host_match.group(1).split():
                    if "*" not in token and "?" not in token and not token.startswith("!"):
                        if token not in seen_hosts:
                            seen_hosts.add(token)
                            hosts.append(token)

    for path in candidates:
        _scan_config(path)
    return hosts


def _is_ipv4(value: str) -> bool:
    """Return True if `value` parses as a bare IPv4 address."""
    try:
        return isinstance(ipaddress.ip_address(value), ipaddress.IPv4Address)
    except ValueError:
        return False


def _format_ssh_target(target: str, remote_user: Optional[str]) -> str:
    """Prefix `<user>@` only when explicitly requested or targeting a bare IPv4 host."""
    if "@" in target:
        return target
    if remote_user and remote_user.strip():
        return f"{remote_user.strip()}@{target}"
    if _is_ipv4(target):
        return f"{DEFAULT_REMOTE_USER}@{target}"
    return target


def resolve_remote_target(
    host: Optional[str],
    instance_name: str,
    remote_user: Optional[str] = None,
) -> Optional[str]:
    """Determine the SSH target from `--host`, env `BREV_SSH_HOST`, or `~/.ssh/config`."""
    if host:
        return _format_ssh_target(host.strip(), remote_user)

    env_host = os.environ.get("BREV_SSH_HOST", "").strip()
    if env_host:
        return _format_ssh_target(env_host, remote_user)

    aliases = discover_ssh_hosts()
    for alias in aliases:
        if alias == instance_name or alias == f"{instance_name}-ssh" or instance_name in alias:
            return _format_ssh_target(alias, remote_user)
    return None


def _run_cmd(cmd: list[str], *, dry_run: bool = False, check: bool = True) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"[brev-runner] $ {printable}", flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {printable}")
    return proc.returncode


def build_ssh_base(target: str) -> list[str]:
    """Construct SSH command with keepalive options."""
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "ConnectTimeout=15",
        target,
    ]


def build_rsync_cmd(target: str, remote_repo: str) -> list[str]:
    """Construct fast rsync command using `scripts/brev/rsync-rules.txt`."""
    return [
        "rsync",
        "-az",
        "--delete",
        "--filter",
        f"merge {RSYNC_RULES}",
        f"{REPO_ROOT}/",
        f"{target}:{remote_repo}/",
    ]


def cmd_preflight(instance_name: str, host: Optional[str], remote_user: Optional[str]) -> int:
    """Verify local tools, SSH aliases, and `brev ls` reachability."""
    print("=== Brev Preflight Diagnostics ===")
    for binary in ("brev", "ssh", "rsync"):
        resolved = shutil.which(binary)
        print(f"  binary {binary:6s}: {resolved or 'MISSING'}")

    aliases = discover_ssh_hosts()
    print(f"  ~/.ssh/config hosts: {aliases if aliases else 'none / unreadable'}")
    target = resolve_remote_target(host, instance_name, remote_user)
    print(f"  resolved SSH target: {target or 'UNRESOLVED (pass --host or run brev open --ssh-config)'}")

    brev_bin = shutil.which("brev")
    if brev_bin:
        try:
            proc = subprocess.run(
                [brev_bin, "ls"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
            print(f"  brev ls (rc={proc.returncode}):")
            output = (proc.stdout or "") + (proc.stderr or "")
            for line in output.strip().splitlines()[:15]:
                print(f"    {line}")
            if "logged out" in output.lower():
                print("  ACTION REQUIRED: Run 'brev login' to authenticate Brev CLI.")
                return 1
        except subprocess.TimeoutExpired as exc:
            partial = ((exc.stdout or "") + (exc.stderr or "")).strip()
            print(f"  brev ls timed out after 25s: {partial or 'no output'}")
            return 1
    else:
        print("  brev CLI not found on PATH.")
        return 1

    if target:
        ssh_cmd = build_ssh_base(target) + ["echo", "BREV_SSH_OK"]
        try:
            ssh_proc = subprocess.run(
                ssh_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  SSH probe `{target}` timed out after 25s.")
            return 1
        msg = (ssh_proc.stdout or ssh_proc.stderr).strip()
        print(f"  SSH probe `{target}` (rc={ssh_proc.returncode}): {msg}")
        if ssh_proc.returncode == 0:
            return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dispatch and manage NVIDIA Brev jobs for diffusion-deep-dream-research."
    )
    parser.add_argument("--host", default=None, help="SSH host or ~/.ssh/config alias.")
    parser.add_argument("--instance-name", default=DEFAULT_INSTANCE_NAME)
    parser.add_argument(
        "--remote-user",
        default=None,
        help="Optional SSH username override (defaults to 'ubuntu' only for bare IPv4 hosts).",
    )
    parser.add_argument("--remote-workspace", default=DEFAULT_REMOTE_WORKSPACE)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    parser.add_argument("--experiment-name", default="stage1_baseline")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--run", default=None, help="Extra Hydra args passed to `main.py`.")
    parser.add_argument("--run-stage1-baseline", action="store_true")
    parser.add_argument("--baseline-args", default="", help="Extra args for run-stage1-baseline.py")
    parser.add_argument("--run-stage2-evolution", action="store_true")
    parser.add_argument(
        "--stage2-args", default="", help="Extra args for run-stage2-evolution.py"
    )
    parser.add_argument(
        "--stage2-outputs",
        action="store_true",
        help="Pull Stage 2 verification report & artifacts bundle instead of Stage 1 outputs.",
    )
    parser.add_argument("--watchdog-dry-run", action="store_true")
    parser.add_argument("--pull-outputs", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--auto-stop", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        return cmd_preflight(args.instance_name, args.host, args.remote_user)

    actions_requested = any(
        [
            args.setup,
            args.sync,
            args.run is not None,
            args.run_stage1_baseline,
            args.run_stage2_evolution,
            args.watchdog_dry_run,
            args.pull_outputs,
            args.stop,
        ]
    )
    if not actions_requested:
        parser.print_help()
        return 2

    needs_ssh = any(
        [
            args.setup,
            args.sync,
            args.run is not None,
            args.run_stage1_baseline,
            args.run_stage2_evolution,
            args.watchdog_dry_run,
            args.pull_outputs,
        ]
    )
    target = resolve_remote_target(args.host, args.instance_name, args.remote_user)
    if target is None:
        if args.dry_run:
            target = args.instance_name
        elif needs_ssh:
            print(
                f"ERROR: Could not resolve SSH host for instance `{args.instance_name}`.\n"
                "Run `brev launch ...` + `brev open --ssh-config`, or pass `--host <ssh-alias>`.",
                file=sys.stderr,
            )
            if args.stop or args.auto_stop:
                _run_cmd(["brev", "stop", args.instance_name], dry_run=args.dry_run, check=False)
            return 1

    ssh_base = build_ssh_base(target) if target is not None else None

    def sync_code() -> None:
        assert ssh_base is not None and target is not None
        parent_dir = str(Path(args.remote_workspace).parent)
        chown_target = parent_dir if parent_dir != "/" else args.remote_workspace
        mkdir_cmd = (
            f"mkdir -p {shlex.quote(args.remote_repo)} 2>/dev/null || "
            f"(sudo mkdir -p {shlex.quote(args.remote_repo)} && "
            f'sudo chown -R "$(id -u):$(id -g)" {shlex.quote(chown_target)})'
        )
        _run_cmd(ssh_base + [mkdir_cmd], dry_run=args.dry_run)
        _run_cmd(build_rsync_cmd(target, args.remote_repo), dry_run=args.dry_run)

    try:
        if (
            args.sync
            or args.setup
            or args.run is not None
            or args.run_stage1_baseline
            or args.run_stage2_evolution
        ):
            sync_code()

        if args.setup:
            assert ssh_base is not None
            setup_cmd = (
                f"WORKSPACE_DIR={shlex.quote(args.remote_workspace)} "
                f"BREV_REPO_DIR={shlex.quote(args.remote_repo)} "
                f"bash {shlex.quote(args.remote_repo)}/scripts/brev/setup-brev-env.sh"
            )
            _run_cmd(ssh_base + [setup_cmd], dry_run=args.dry_run)

        if args.run is not None:
            assert ssh_base is not None
            wrapper = f"{args.remote_repo}/scripts/brev/entrypoint-wrapper.sh"
            remote_cmd = (
                f"bash {shlex.quote(wrapper)} python main.py infrastructure=brev {args.run}"
            )
            _run_cmd(ssh_base + [remote_cmd], dry_run=args.dry_run)

        if args.run_stage1_baseline:
            assert ssh_base is not None
            wrapper = f"{args.remote_repo}/scripts/brev/entrypoint-wrapper.sh"
            remote_cmd = (
                f"bash {shlex.quote(wrapper)} python scripts/brev/run-stage1-baseline.py "
                f"--experiment-name {shlex.quote(args.experiment_name)} "
                f"--data-root {shlex.quote(args.remote_workspace + '/data')} "
                f"{args.baseline_args}".strip()
            )
            _run_cmd(ssh_base + [remote_cmd], dry_run=args.dry_run)

        if args.run_stage2_evolution:
            assert ssh_base is not None
            wrapper = f"{args.remote_repo}/scripts/brev/entrypoint-wrapper.sh"
            remote_cmd = (
                f"bash {shlex.quote(wrapper)} python scripts/brev/run-stage2-evolution.py "
                f"--experiment-name {shlex.quote(args.experiment_name)} "
                f"--data-root {shlex.quote(args.remote_workspace + '/data')} "
                f"{args.stage2_args}".strip()
            )
            _run_cmd(ssh_base + [remote_cmd], dry_run=args.dry_run)

        if args.watchdog_dry_run:
            assert ssh_base is not None
            remote_cmd = (
                "TMP_WD=$(mktemp -d) && mkdir -p \"$TMP_WD/bin\" && "
                "printf '#!/usr/bin/env bash\\necho 0\\n' > \"$TMP_WD/bin/nvidia-smi\" && "
                "printf '#!/usr/bin/env bash\\nexit 0\\n' > \"$TMP_WD/bin/who\" && "
                "printf '#!/usr/bin/env bash\\nexit 1\\n' > \"$TMP_WD/bin/pgrep\" && "
                "chmod +x \"$TMP_WD/bin/\"* && "
                "PATH=\"$TMP_WD/bin:$PATH\" WORKSPACE_DIR=\"$TMP_WD\" "
                "IDLE_THRESHOLD_MINUTES=15 CHECK_INTERVAL_SECONDS=0 "
                "BOOT_GRACE_PERIOD_SECONDS=0 NET_RX_SAMPLE_SECONDS=0 "
                "BREV_WATCHDOG_DRY_RUN=1 BREV_WATCHDOG_MAX_LOOPS=20 "
                f"bash {shlex.quote(args.remote_repo)}/scripts/brev/brev-idle-watchdog.sh && "
                "rm -rf \"$TMP_WD\""
            )
            _run_cmd(ssh_base + [remote_cmd], dry_run=args.dry_run)

        if args.pull_outputs:
            assert target is not None
            local_dest = REPO_ROOT / "outputs" / args.experiment_name
            if not args.dry_run:
                local_dest.mkdir(parents=True, exist_ok=True)
            remote_exp = f"{args.remote_workspace}/data/outputs/{args.experiment_name}"
            pull_stage2 = bool(args.run_stage2_evolution or args.stage2_outputs)
            pull_stage1 = bool(args.run_stage1_baseline or not pull_stage2)

            artifact_pairs: list[tuple[str, str]] = []
            if pull_stage1:
                artifact_pairs.append(
                    ("stage1_verification_report.json", "stage1_artifacts_bundle.tar.gz")
                )
            if pull_stage2:
                artifact_pairs.append(
                    ("stage2_verification_report.json", "stage2_artifacts_bundle.tar.gz")
                )

            for report_name, bundle_name in artifact_pairs:
                _run_cmd(
                    [
                        "rsync",
                        "-az",
                        f"{target}:{remote_exp}/{report_name}",
                        f"{target}:{remote_exp}/{bundle_name}",
                        f"{local_dest}/",
                    ],
                    dry_run=args.dry_run,
                )
                bundle = local_dest / bundle_name
                if not args.dry_run and bundle.exists():
                    extract_dir = REPO_ROOT / "outputs"
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    _run_cmd(
                        ["tar", "-xzf", str(bundle), "-C", str(extract_dir)],
                        dry_run=args.dry_run,
                    )
    finally:
        if args.stop or args.auto_stop:
            if ssh_base is not None:
                try:
                    _run_cmd(ssh_base + ["sync"], dry_run=args.dry_run, check=False)
                except Exception:
                    pass
            _run_cmd(["brev", "stop", args.instance_name], dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    sys.exit(main())
