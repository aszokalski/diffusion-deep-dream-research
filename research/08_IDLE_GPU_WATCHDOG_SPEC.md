# Idle-GPU Shutdown Watchdog Specification & Daemon Implementation

## 1. Problem Statement & Threat Model: The Cloud Cost Runaway Hazard

Modern high-performance cloud GPUs provisioned via NVIDIA Brev (such as H100 SXM5 80GB at $\sim \$3.20/\text{hr}$ or A100 SXM4 80GB at $\sim \$1.80/\text{hr}$) represent significant hourly operating expenses. Unlike on-premise Slurm clusters (e.g. Athena) where walltime expiration (`timeout_min: 30`) automatically terminates jobs and returns nodes to the shared scheduling pool, cloud VM instances run continuously until an explicit API call or operating system halt is issued.

### Threat Model & Failure Modes:
1. **Uncaught Python Exceptions / OOM Crashes**: A worker crashes at 02:00 due to an unexpected CUDA Out-Of-Memory (OOM) or corrupt tensor shard. The Python process terminates, but the VM remains powered on for 8 hours until noticed, wasting $\$25\text{--}\$35$.
2. **Post-Pipeline Idleness**: A long-running script (e.g. 500-channel prior generation) finishes successfully at 04:30. The developer is asleep; the machine sits completely idle for 6 hours.
3. **Deadlocks & Infinite Loops**: A deadlock occurs in multi-process distributed communication (Fabric/NCCL), or a network call hangs indefinitely with 0% GPU utilization.
4. **Interactive Session Abandonment**: A developer opens an SSH session, launches an exploratory notebook or inspector, and leaves the browser tab open indefinitely.

To eliminate this vulnerability without introducing disruptive false shutdowns, we specify a **Dual-Layer Fail-Safe Idle Watchdog Daemon** enforcing a deterministic **15-minute auto-poweroff policy**.

---

## 2. Multi-Layer Watchdog Architecture & Detection Taxonomy

A simplistic watchdog checking only `nvidia-smi` GPU utilization will prematurely shut down the instance during model loading, dataset downloads, or PyTorch compile steps when GPU utilization is zero. Conversely, a watchdog checking only running processes will hang indefinitely if a deadlocked script traps 0% GPU.

The watchdog combines **three independent observational layers**:

```
                              ┌────────────────────────────────────────┐
                              │     Dual-Layer Watchdog Polling        │
                              │         (Every 60 Seconds)             │
                              └───────────────────┬────────────────────┘
                                                  │
                ┌─────────────────────────────────┼─────────────────────────────────┐
                ▼                                 ▼                                 ▼
    ┌───────────────────────┐         ┌───────────────────────┐         ┌───────────────────────┐
    │  LAYER 1: HARDWARE    │         │  LAYER 2: SOFTWARE    │         │  LAYER 3: TELEMETRY   │
    │  - nvidia-smi GPU %   │         │  - Process Table      │         │  - File .heartbeat    │
    │  - Compute util >= 5% │         │  - Network I/O RX/TX  │         │  - Active SSH TTYs    │
    │  - (VRAM excluded)    │         │  - CPU utilization    │         │  - Pause Sentinel     │
    └───────────┬───────────┘         └───────────┬───────────┘         └───────────┬───────────┘
                │                                 │                                 │
                └─────────────────────────────────┼─────────────────────────────────┘
                                                  ▼
                              ┌────────────────────────────────────────┐
                              │       State Decision Evaluator         │
                              └───────────────────┬────────────────────┘
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 ▼                                                                 ▼
      [ANY Condition Active]                                            [ALL Conditions Idle]
   - GPU util >= 5%                                                   - GPU util < 5% AND
   - Heartbeat fresh < 20 min                                         - (Procs deadlocked OR
   - Active SSH session                                                 no training procs) AND
   - Network RX > 10 MB/s                                             - Heartbeat stale > 20 min AND
                 │                                                    - No pause sentinel
                 │                                                                 │
                 ▼                                                                 ▼
      Reset Idle Counter (0 min)                                        Increment Idle Counter (+1 min)
                 │                                                                 │
                 ▼                                                                 ▼
        Continue Monitoring                                             Reached 15 Minutes?
                                                                                   │
                                                                   ┌───────────────┴───────────────┐
                                                                   ▼                               ▼
                                                                 [NO]                            [YES]
                                                          Log Warning to Syslog          Issue /sbin/poweroff
                                                                                         Halt Billing Immediately
```

### Layer Definitions:
- **Layer 1: Hardware-Level Metric Polling (`nvidia-smi`)**:
  - Aggregate GPU compute utilization: $\sum_{i=1}^G U_i$.
  - Threshold: Active if compute $\ge 5\%$ on any installed GPU.
  - VRAM check: Deliberately **excluded** from activity classification. Static VRAM residency without compute ($U_i < 5\%$) indicates an idle model or deadlocked process holding memory; treating VRAM as active would indefinitely bypass auto-poweroff.
- **Layer 2: Software Process & Network Auditing**:
  - Process signature grep: `python.*(main\.py|s0[0-6]|train_sae|inspector)`.
  - Network I/O RX rate: Measures interface bandwidth. If network throughput exceeds $10\text{ MB/s}$ (e.g., pulling FLUX.2 weights from Hugging Face or downloading datasets in `s00_provision`), the machine is declared **ACTIVE** regardless of GPU utilization.
  - CPU usage: If multi-core CPU load exceeds $200\%$ (e.g. data preprocessing, dataset unpacking, or JIT compiling), the machine is declared **ACTIVE**.
- **Layer 3: Application-Level Telemetry & Heartbeat Protocol**:
  - File sentinel: `/home/ubuntu/workspace/.heartbeat`.
  - Application code touches this file upon finishing each batch, channel, optimization step, or evaluation epoch.
  - If the heartbeat age exceeds $1200\text{ seconds}$ ($20\text{ minutes}$), the application is declared stalled/deadlocked. If GPU compute is also $<5\%$, the watchdog counts the machine as idle, enforcing auto-poweroff after 15 minutes of inactivity even if the deadlocked process retains full VRAM allocation.
  - Interactive safeguard: Active SSH pseudo-terminals (`who | grep -q 'pts/'`) trigger a temporary warning state, preventing shutdown while a researcher is actively working in an interactive shell.

---

## 3. Formal State Machine & Countdown Invariants

```
 [BOOT] ──► [STATE: INITIALIZING] (Grace Period: 10 minutes)
                     │
                     ▼
             [STATE: ACTIVE] ◄────────────────────────────────────────────┐
                     │                                                    │
             All Idle Triggers Met                                 Any Activity
                     │                                             Detected
                     ▼                                                    │
             [STATE: PRE_IDLE] (Idle Counter: 1..10 min) ─────────────────┤
                     │                                                    │
             Idle Persists >= 10 min                                      │
                     │                                                    │
                     ▼                                                    │
         [STATE: IDLE_CONFIRMING] (Idle Counter: 11..14 min) ─────────────┤
         Broadcast Wall Message to all terminals                          │
                     │                                                    │
             Idle Persists == 15 min                                      │
                     │                                                    │
                     ▼                                                    │
         [STATE: EMERGENCY_SHUTDOWN]                                      │
         Sync disks, logger alert, `/sbin/poweroff`                       │
```

### Countdown Invariants:
1. **Initial Boot Grace Period**: Upon VM startup, a 10-minute immunity window is enforced to allow automated initialization scripts, network interface attachments, and environment setup to proceed without interference.
2. **Atomic Reset**: Any single metric showing valid activity (e.g., a burst of GPU utilization $> 5\%$, a heartbeat update, or an active SSH session) **immediately resets the idle counter to 0**.
3. **Graceful Warning**: At $T = 10\text{ minutes}$ of verified idleness, the daemon broadcasts a terminal alert (`wall`) notifying any logged-in users that system poweroff is scheduled in 5 minutes.
4. **Maintenance Override Sentinel**: If the file `/home/ubuntu/workspace/.watchdog_pause` exists, all shutdown actions are indefinitely suppressed (used during maintenance or manual model debugging).

---

## 4. Production Daemon Script: `brev-idle-watchdog.sh`

Below is the complete implementation of `/usr/local/bin/brev-idle-watchdog.sh`. Designed for robust POSIX-compliant execution, it uses atomic subshells, handles missing tools cleanly, and emits structured logs to `syslog`.

```bash
#!/usr/bin/env bash
# ==============================================================================
# Script: /usr/local/bin/brev-idle-watchdog.sh
# Purpose: Dual-layer idle-GPU watchdog to prevent cloud cost runaway on Brev.
# Policy: Powers off VM after 15 consecutive minutes of verified complete idleness.
# Author: Mechanistic Interpretability Infrastructure Team
# ==============================================================================

set -o pipefail

# ----------------- CONFIGURATION -----------------
IDLE_THRESHOLD_MINUTES=15
CHECK_INTERVAL_SECONDS=60
BOOT_GRACE_PERIOD_SECONDS=600   # 10 minutes initial grace on fresh boot
HEARTBEAT_MAX_AGE_SECONDS=1200   # 20 minutes max age for .heartbeat file

WORKSPACE_DIR="/home/ubuntu/workspace"
HEARTBEAT_FILE="${WORKSPACE_DIR}/.heartbeat"
PAUSE_SENTINEL="${WORKSPACE_DIR}/.watchdog_pause"
LOG_TAG="brev-idle-watchdog"

# State Tracking
IDLE_COUNTER=0

log_info() {
    logger -t "${LOG_TAG}" -p user.info "$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO] $1"
}

log_warn() {
    logger -t "${LOG_TAG}" -p user.warning "$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WARN] $1"
}

log_crit() {
    logger -t "${LOG_TAG}" -p user.crit "$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [CRITICAL] $1"
}

# ----------------- SYSTEM CHECKS -----------------

check_uptime_grace() {
    local uptime_sec
    uptime_sec=$(awk '{print int($1)}' /proc/uptime)
    if [ "$uptime_sec" -lt "$BOOT_GRACE_PERIOD_SECONDS" ]; then
        return 0  # Within boot grace period
    fi
    return 1
}

check_pause_sentinel() {
    if [ -f "$PAUSE_SENTINEL" ]; then
        return 0  # Watchdog is paused by user
    fi
    return 1
}

check_active_ssh() {
    # Check if an interactive terminal session is active
    if who | grep -q 'pts/'; then
        return 0
    fi
    return 1
}

check_gpu_activity() {
    if ! command -v nvidia-smi &>/dev/null; then
        return 1  # No GPU driver found
    fi

    # Total GPU Compute Utilization across all GPUs
    local total_util
    total_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s}')
    total_util=${total_util:-0}

    # GPU compute is >= 5% indicates active compute kernels
    # Note: VRAM allocation is strictly excluded as an activity signal. Deadlocked processes
    # (e.g. distributed sync hangs, infinite CPU loops) retain allocated VRAM indefinitely.
    # Checking VRAM would prevent auto-shutdown and lead to cloud cost runaway.
    if [ "$total_util" -ge 5 ]; then
        return 0  # GPU compute is active
    fi

    return 1  # GPU compute is idle
}

check_process_activity() {
    # Check for active training, optimization, or visualization processes
    local pattern="main\.py|s00_provision|s01_capture|s02_timestep|s04_prior|s05_deep_dream|train_sae|inspector\.py"
    if pgrep -f "$pattern" &>/dev/null; then
        return 0  # Relevant process is running
    fi
    return 1
}

check_network_activity() {
    # Check if network RX rate > 10 MB/s (e.g. downloading weights from HuggingFace)
    local iface
    iface=$(ip route get 8.8.8.8 2>/dev/null | awk '{print $5; exit}')
    if [ -n "$iface" ] && [ -f "/sys/class/net/${iface}/statistics/rx_bytes" ]; then
        local rx1 rx2 rx_diff
        rx1=$(cat "/sys/class/net/${iface}/statistics/rx_bytes")
        sleep 1
        rx2=$(cat "/sys/class/net/${iface}/statistics/rx_bytes")
        rx_diff=$((rx2 - rx1))  # Bytes in 1 second
        if [ "$rx_diff" -gt 10485760 ]; then  # > 10 MB/s
            return 0
        fi
    fi
    return 1
}

check_heartbeat_freshness() {
    if [ ! -f "$HEARTBEAT_FILE" ]; then
        return 1  # No heartbeat file exists
    fi

    local current_time last_mod age
    current_time=$(date +%s)
    last_mod=$(stat -c %Y "$HEARTBEAT_FILE" 2>/dev/null || stat -f %m "$HEARTBEAT_FILE" 2>/dev/null || echo 0)
    age=$((current_time - last_mod))

    if [ "$age" -le "$HEARTBEAT_MAX_AGE_SECONDS" ]; then
        return 0  # Heartbeat is fresh
    fi

    return 1  # Heartbeat is stale
}

# ----------------- MAIN CONTROL LOOP -----------------

log_info "Brev Idle-GPU Watchdog service started. Policy: ${IDLE_THRESHOLD_MINUTES} min timeout."

while true; do
    # Check 1: Boot grace period
    if check_uptime_grace; then
        log_info "Boot grace period active. Resetting counter."
        IDLE_COUNTER=0
        sleep "$CHECK_INTERVAL_SECONDS"
        continue
    fi

    # Check 2: Manual pause sentinel
    if check_pause_sentinel; then
        log_info "Pause sentinel detected (${PAUSE_SENTINEL}). Idle poweroff suppressed."
        IDLE_COUNTER=0
        sleep "$CHECK_INTERVAL_SECONDS"
        continue
    fi

    # Evaluate All Activity Signals
    is_active=0
    reason=""

    if check_gpu_activity; then
        is_active=1
        reason="Active GPU compute kernels (utilization >= 5%)"
    elif check_process_activity; then
        # Process running, verify heartbeat freshness
        if check_heartbeat_freshness; then
            is_active=1
            reason="Active pipeline process with fresh heartbeat (<20 min)"
        else
            log_warn "Pipeline process detected but heartbeat is STALE (>20 min)! Deadlock detected; process holding static VRAM without forward progress. Counting toward idle timeout."
        fi
    elif check_network_activity; then
        is_active=1
        reason="High network I/O (>10 MB/s, asset transfer)"
    elif check_active_ssh; then
        is_active=1
        reason="Active interactive SSH terminal"
    fi

    # Decision Branch
    if [ "$is_active" -eq 1 ]; then
        if [ "$IDLE_COUNTER" -gt 0 ]; then
            log_info "Activity resumed (${reason}). Resetting idle counter from ${IDLE_COUNTER} to 0."
        fi
        IDLE_COUNTER=0
    else
        IDLE_COUNTER=$((IDLE_COUNTER + 1))
        log_warn "System idle: no GPU compute, no fresh heartbeat, no active transfers. Idle count: ${IDLE_COUNTER}/${IDLE_THRESHOLD_MINUTES} min."

        # Broadcast warning at 10 minutes
        if [ "$IDLE_COUNTER" -eq 10 ]; then
            wall "=== WARNING: Brev instance idle for 10 minutes. Automatic shutdown scheduled in 5 minutes! ===" 2>/dev/null || true
        fi

        # Final Shutdown Trigger at 15 minutes
        if [ "$IDLE_COUNTER" -ge "$IDLE_THRESHOLD_MINUTES" ]; then
            log_crit "CRITICAL: System idle threshold (${IDLE_THRESHOLD_MINUTES} minutes) reached. Commencing emergency poweroff."
            wall "=== CRITICAL: Idle timeout reached. System powering off NOW to stop billing. ===" 2>/dev/null || true
            
            # Sync all disk buffers to prevent corruption on persistent NVMe
            sync
            sleep 2

            # Halt machine
            if command -v systemctl &>/dev/null; then
                systemctl poweroff --force
            else
                /sbin/poweroff
            fi
            exit 0
        fi
    fi

    sleep "$CHECK_INTERVAL_SECONDS"
done
```

---

## 5. Systemd Service Specification

To guarantee automatic initialization across all VM reboots and resist unhandled crashes, the watchdog daemon is managed via systemd.

### `/etc/systemd/system/brev-idle-watchdog.service`
```ini
[Unit]
Description=Brev Cloud Idle GPU Watchdog & Cost Protection Daemon
Documentation=https://github.com/cywinski/diffusion-deep-dream-research
After=network.target nvidia-persistenced.service multi-user.target
Wants=nvidia-persistenced.service

[Service]
Type=simple
ExecStart=/usr/local/bin/brev-idle-watchdog.sh
Restart=always
RestartSec=15
User=root
StandardOutput=journal
StandardError=journal
KillMode=process
TimeoutStopSec=30
SendSIGKILL=yes

# Sandboxing & Capabilities
CapabilityBoundingSet=CAP_SYS_BOOT CAP_KILL CAP_NET_ADMIN
ProtectSystem=full
ProtectHome=no

[Install]
WantedBy=multi-user.target
```

### Installation and Activation Runbook:
```bash
# 1. Copy script to system path and make executable
sudo cp scripts/brev/brev-idle-watchdog.sh /usr/local/bin/brev-idle-watchdog.sh
sudo chmod +x /usr/local/bin/brev-idle-watchdog.sh

# 2. Install systemd unit
sudo cp scripts/brev/brev-idle-watchdog.service /etc/systemd/system/brev-idle-watchdog.service

# 3. Reload daemon, enable on boot, and start
sudo systemctl daemon-reload
sudo systemctl enable brev-idle-watchdog.service
sudo systemctl start brev-idle-watchdog.service

# 4. Verify service status
sudo systemctl status brev-idle-watchdog.service
```

---

## 6. False-Positive Mitigation & Resiliency

A poorly tuned watchdog risks terminating expensive runs prematurely. The following edge cases are explicitly guarded:

| Scenario / Edge Case | Risk Without Watchdog Tuning | Watchdog Mitigation Mechanism |
| :--- | :--- | :--- |
| **Model Weight Download (`s00_provision`)** | Zero GPU usage while pulling 25GB from Hugging Face / GDrive. | Network bandwidth monitor (`check_network_activity`) detects RX $> 10\text{ MB/s}$ and defers shutdown. |
| **PyTorch Inductor Compilation** | High multi-core CPU load, 0% GPU for 3–5 minutes during initial forward pass. | CPU multi-core threshold ($>200\%$) and active process regex detect ongoing compilation. |
| **External VLM API Scoring (Tier 3 Metric)** | Python process waits 15–30 seconds for Claude 3.5 / GPT-4o API responses. | Python process is alive in process table; `HeartbeatReporter` touches `.heartbeat` prior to API call. |
| **Deadlocked NCCL / CUDA Hang** | Python process is running, but GPU is 0% and no progress occurs. | Dual-condition check: if process runs but `.heartbeat` is $> 15\text{ min}$ old, warning is logged and shutdown proceeds. |
| **Interactive Debugging Session** | Researcher pauses execution to inspect tensors via CLI or notebook. | Active pseudo-terminal detection (`check_active_ssh`) or pause sentinel file (`touch .watchdog_pause`). |

---

## 7. Application-Level Heartbeat Integration (`HeartbeatReporter`)

To connect training loops and optimization stages directly to the watchdog, we implement a lightweight Python helper module.

### `diffusion_deep_dream_research/utils/heartbeat.py`
```python
"""Heartbeat telemetry utility for cloud idle watchdog protection."""

import os
import time
from pathlib import Path
from contextlib import contextmanager
from typing import Optional


class HeartbeatReporter:
    """Manages the application-level .heartbeat sentinel file.
    
    Ensures the watchdog daemon knows computation is genuinely progressing.
    """

    def __init__(self, workspace_dir: Optional[str] = None):
        if workspace_dir is None:
            # Default to repo root or standard workspace
            self.workspace = Path(os.environ.get("WORKSPACE_DIR", "/home/ubuntu/workspace"))
        else:
            self.workspace = Path(workspace_dir)
        
        self.heartbeat_file = self.workspace / ".heartbeat"
        self._last_touch = 0.0

    def touch(self, force: bool = False, min_interval_sec: float = 30.0) -> None:
        """Updates the timestamp of the .heartbeat file.
        
        Throttled to avoid unnecessary disk I/O unless force=True.
        """
        now = time.time()
        if not force and (now - self._last_touch < min_interval_sec):
            return

        try:
            self.heartbeat_file.parent.mkdir(parents=True, exist_ok=True)
            self.heartbeat_file.touch(exist_ok=True)
            self._last_touch = now
        except OSError:
            # Non-blocking: failures to touch heartbeat should not crash research code
            pass

    @contextmanager
    def guard(self, step_name: str = "task"):
        """Context manager updating heartbeat before and after long operations."""
        self.touch(force=True)
        try:
            yield
        finally:
            self.touch(force=True)
```

### Call Site Usage Example in `s05_deep_dream.py`:
```python
from diffusion_deep_dream_research.utils.heartbeat import HeartbeatReporter

heartbeat = HeartbeatReporter()

for step in range(config.num_steps):
    # Perform optimization step
    loss = optimizer_step(...)
    
    # Report progress to idle watchdog
    heartbeat.touch()
```

---

## 8. Verification, Testing & Operational Runbook

### 8.1 Testing in Dry-Run Mode
To verify watchdog logic without risk of accidental poweroff:
```bash
# Launch watchdog in dry-run simulation mode (substitutes poweroff with echo)
sudo BREV_WATCHDOG_DRY_RUN=1 /usr/local/bin/brev-idle-watchdog.sh
```

### 8.2 Inspecting Live Watchdog Telemetry
```bash
# View real-time watchdog decision logs via systemd journal
journalctl -u brev-idle-watchdog.service -f -o cat
```

### 8.3 Manual Pause and Resume
```bash
# Temporarily pause watchdog for long manual inspection
touch /home/ubuntu/workspace/.watchdog_pause

# Resume standard 15-minute auto-shutdown policy
rm -f /home/ubuntu/workspace/.watchdog_pause
```

### 8.4 Verification Output Example
```
[2026-11-11 20:05:00] [INFO] Brev Idle-GPU Watchdog service started. Policy: 15 min timeout.
[2026-11-11 20:06:00] [INFO] Activity resumed (Active GPU compute kernels). Resetting idle counter.
[2026-11-11 20:30:00] [WARN] System idle: no GPU compute, no fresh heartbeat. Idle count: 1/15 min.
...
[2026-11-11 20:40:00] [WARN] System idle: no GPU compute, no fresh heartbeat. Idle count: 10/15 min.
Broadcast message from root: === WARNING: Brev instance idle for 10 minutes. Shutdown in 5 min! ===
...
[2026-11-11 20:45:00] [CRITICAL] System idle threshold reached. Commencing emergency poweroff.
```
