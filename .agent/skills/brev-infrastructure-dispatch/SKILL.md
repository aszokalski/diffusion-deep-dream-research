---
name: brev-infrastructure-dispatch
description: Configuring, dispatching, and monitoring cloud training and evaluation runs on NVIDIA Brev instances with Hydra integration and automated idle-GPU shutdown watchdog protection.
---

# NVIDIA Brev Infrastructure Dispatch & Cost Protection Workflow

## 1. Overview
NVIDIA Brev provides cloud GPU virtual machines with fast persistent NVMe storage and flexible hardware profiles. This skill outlines configuring `conf/infrastructure/brev.yaml`, synchronizing workspace code, dispatching multi-GPU or single-GPU jobs, and deploying an automated dual-layer idle watchdog daemon to eliminate billing runaway.

---

## 2. Hardware Profiles & Cost Economics

| Profile | GPU Model | VRAM / Bandwidth | Role in Pipeline | Typical Rate |
| :--- | :--- | :--- | :--- | :--- |
| **Profile Alpha** | NVIDIA H100 SXM5 | 80 GB HBM3 (3.35 TB/s) | SAE training on ~70k dataset; fast evolutionary sweeps | ~\$2.80–\$3.50/hr |
| **Profile Beta** | NVIDIA A100 SXM4 | 80 GB HBM2e (2.0 TB/s) | Full-pipeline baselines (SD 1.4 & FLUX.2), prior steering | ~\$1.60–\$2.20/hr |
| **Profile Gamma** | NVIDIA L40S | 48 GB GDDR6 (864 GB/s) | Evolutionary population evaluation, agentic metric scoring | ~\$0.90–\$1.25/hr |

---

## 3. Hydra Configuration Architecture (`conf/infrastructure/brev.yaml`)

```yaml
# @package _global_
defaults:
  - override /hydra/launcher: brev_remote
  - _self_

infrastructure_name: "brev"
data_root: "/home/ubuntu/workspace/data"
outputs_dir: "/home/ubuntu/workspace/outputs"

fabric:
  accelerator: "cuda"
  strategy: "auto"
  devices: 1

brev:
  gpu_name: "A100"          # "H100", "A100", "L40S"
  num_gpus: 1
  min_disk_gb: 300
  stoppable: true           # Retains persistent NVMe disk volume upon stop
  auto_stop: true           # Automatically powers off instance on job completion
  idle_timeout_min: 15      # Hard shutdown after 15 minutes of inactivity
  workspace_remote_path: "/home/ubuntu/workspace/diffusion-deep-dream-research"
  sync_paths:
    - "conf"
    - "diffusion_deep_dream_research"
    - "scripts"
    - "pyproject.toml"
  exclude_paths:
    - ".git"
    - "outputs"
    - ".venv"

hydra:
  launcher:
    timeout_min: 240
    poll_interval_sec: 15
    stream_logs: true
    requeue_on_preempt: true
```

---

## 4. Dual-Layer Idle-GPU Shutdown Watchdog

To prevent cloud billing runaway if an instance sits idle following job completion, crashes, or SSH disconnection, deploy the dual-layer watchdog:

### 4.1 Watchdog Architecture
1. **Heartbeat File (`.heartbeat`)**:
   - The worker script touches `/home/ubuntu/workspace/.heartbeat` after every batch, step, or evaluation individual.
2. **Watchdog Daemon Script (`brev-idle-watchdog.sh`)**:
   - Checks aggregate GPU utilization via `nvidia-smi`.
   - Checks active Python processes matching pipeline entrypoints.
   - Checks heartbeat file age.
   - If (GPU < 5% AND no procs) OR (GPU < 5% AND heartbeat stale > 20 min) continuously for 15 minutes $\rightarrow$ issues `sudo poweroff`.

### 4.2 Installing and Activating the Watchdog Daemon
```bash
# Deploy watchdog script to /usr/local/bin
sudo tee /usr/local/bin/brev-idle-watchdog.sh << 'EOF'
#!/usr/bin/env bash
IDLE_TIMEOUT_MIN=15
CHECK_INTERVAL_SEC=60
HEARTBEAT_FILE="/home/ubuntu/workspace/.heartbeat"
MAX_HEARTBEAT_AGE_SEC=1200
idle_counter=0

while true; do
    gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
    active_procs=$(pgrep -f "diffusion_deep_dream_research|train_sae|main.py" | wc -l)
    
    heartbeat_stale=0
    if [ -f "$HEARTBEAT_FILE" ]; then
        last_mod=$(stat -c %Y "$HEARTBEAT_FILE" 2>/dev/null || stat -f %m "$HEARTBEAT_FILE")
        age=$(($(date +%s) - last_mod))
        if [ "$age" -gt "$MAX_HEARTBEAT_AGE_SEC" ]; then heartbeat_stale=1; fi
    else
        heartbeat_stale=1
    fi
    
    if [ "$gpu_util" -lt 5 ] && { [ "$active_procs" -eq 0 ] || [ "$heartbeat_stale" -eq 1 ]; }; then
        idle_counter=$((idle_counter + 1))
        echo "GPU idle detected (${idle_counter}/${IDLE_TIMEOUT_MIN} min). GPU: ${gpu_util}%, Procs: ${active_procs}."
        if [ "$idle_counter" -ge "$IDLE_TIMEOUT_MIN" ]; then
            echo "CRITICAL: Idle timeout reached. Halting instance to prevent billing runaway."
            sync
            sudo poweroff
        fi
    else
        idle_counter=0
    fi
    sleep "$CHECK_INTERVAL_SEC"
done
EOF

sudo chmod +x /usr/local/bin/brev-idle-watchdog.sh

# Deploy and start systemd service
sudo tee /etc/systemd/system/brev-idle-watchdog.service << 'EOF'
[Unit]
Description=Brev GPU Idle Watchdog & Cost Protection
After=network.target nvidia-persistenced.service

[Service]
Type=simple
ExecStart=/usr/local/bin/brev-idle-watchdog.sh
Restart=always
RestartSec=30
User=root

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now brev-idle-watchdog.service
```

---

## 5. Step-by-Step Remote Execution Workflow

### Step 1: Pre-Flight Configuration Check
```bash
# Validate Brev configuration syntax locally
python main.py stage=deep_dream infrastructure=brev --cfg job
```

### Step 2: Remote Code Synchronization & Instance Spin-Up
```bash
# Provision or resume stoppable instance
brev start flux2-sae-worker --gpu A100

# Push local workspace diffs
rsync -avz --exclude-from='.gitignore' ./ ubuntu@flux2-sae-worker:/home/ubuntu/workspace/diffusion-deep-dream-research/
```

### Step 3: Launch Multi-Run Stage on Remote Instance
```bash
# Execute via Hydra with remote launcher
python main.py stage=prior infrastructure=brev --multirun \
  stages.prior.start_channel=0 stages.prior.end_channel=50
```

### Step 4: Stream Logs and Verify Termination
```bash
# Tail remote logs
ssh ubuntu@flux2-sae-worker "tail -f /home/ubuntu/workspace/diffusion-deep-dream-research/outputs/.../main.log"

# Confirm watchdog is running
ssh ubuntu@flux2-sae-worker "systemctl status brev-idle-watchdog.service"
```

---

## 6. Safety & Verification Rules
- **No Manual Compute Execution**: Agents must never launch unapproved billable instances.
- **Heartbeat Verification**: In long-running Python jobs, verify that `touch .heartbeat` occurs at least every 5 minutes.
- **Resumability**: Fabric `.done` files ensure that preempted or stopped runs can resume seamlessly.
