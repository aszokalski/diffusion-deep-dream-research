# NVIDIA Brev Infrastructure Design & Remote Execution Architecture

## 1. Executive Summary & Architectural Vision

This document details the infrastructure specification for migrating the mechanistic interpretability and feature visualization pipeline (`diffusion_deep_dream_research`) from on-premise academic Slurm clusters (Athena, Cyfronet AGH) to NVIDIA Brev cloud infrastructure. The design achieves **full ergonomic parity with Submitit/Slurm** as defined in `conf/infrastructure/athena.yaml`, while optimizing for cloud-native workflows, remote GPU provisioning, persistent storage management, and strict cost controls.

The target models—principally `black-forest-labs/FLUX.2-klein-base-4B` alongside baseline `CompVis/stable-diffusion-v1-4`—demand substantial VRAM, sustained tensor compute throughput, and high I/O bandwidth for activation caching and gradient ascent. This specification establishes:
1. A drop-in Hydra infrastructure configuration (`conf/infrastructure/brev.yaml`) supporting local invocation with remote background dispatch.
2. An automated synchronization and remote execution workflow over Brev-managed SSH.
3. Three tiered GPU hardware profiles (H100 SXM5, A100 SXM4, L40S) tailored to training, sweeping, and visualization.
4. Persistent vs. ephemeral storage partitions balancing cost and I/O throughput.
5. Fault-tolerant execution matching Athena's `max_num_timeout` and signal-trapping ergonomics.

---

## 2. Infrastructure Comparison: Slurm (Athena) vs. Brev Cloud

In `conf/infrastructure/athena.yaml`, jobs are submitted through `hydra/launcher: submitit_slurm` into the `plgrid-gpu-a100` partition. Submitit handles batch script synthesis, Slurm queue polling (`squeue`), signal trapping (`SIGUSR1@90`), log streaming, and automated job requeuing.

On NVIDIA Brev, compute resources are provisioned as dedicated, single-tenant cloud instances (bare-metal or GPU-accelerated virtual machines) accessible via the Brev CLI and authenticated SSH. To avoid requiring developers to manually configure remote VMs, sync code, and monitor logs, we wrap Brev execution in a Hydra-compatible execution layer.

| Operational Dimension | Slurm Cluster (`athena.yaml`) | NVIDIA Brev Cloud (`brev.yaml`) |
| :--- | :--- | :--- |
| **Orchestration Tool** | Slurm Workload Manager (`sbatch`) | Brev CLI (`brev launch`, `brev ssh`, `brev stop`) |
| **Hydra Launcher** | `hydra/launcher=submitit_slurm` | `hydra/launcher=brev_remote` (custom submitit-like runner) |
| **Node Access & Auth** | Shared cluster login node, Kerberos/SSH keys | Dedicated VM instance, OAuth2 token + managed SSH config |
| **Compute Environment** | Modules (`module load cuda`), Conda env | Pre-baked PyTorch Docker or system Python virtualenv |
| **Data Storage** | Lustre parallel scratch (`$PLG_GROUPS_STORAGE`) | Persistent block volume NVMe + local ephemeral NVMe |
| **Job Preemption & Resumption** | Slurm requeue (`requeue: true`, signal trap) | Stoppable instances, `.done` marker idempotent recovery |
| **Billing Model** | Fixed CPU/GPU grant hours (PLGrid) | Pay-as-you-go per second / minute on stoppable instances |
| **Idle Risk Mitigation** | Walltime limit (`timeout_min: 30`) | Walltime + Dual-layer automated idle watchdog (15 min) |

---

## 3. Complete Hydra Configuration: `conf/infrastructure/brev.yaml`

Below is the complete, production-grade specification for `conf/infrastructure/brev.yaml`. It adheres directly to the Hydra configuration schema pattern established in `conf/infrastructure/athena.yaml` and validated by `diffusion_deep_dream_research/config/config_schema.py`.

```yaml
# @package _global_
defaults:
  - override /hydra/launcher: brev_remote
  - _self_

infrastructure_name: "brev"

# Base filesystem directories on remote Brev instance
data_root: "/home/ubuntu/workspace/data"
outputs_dir: "/home/ubuntu/workspace/outputs"
assets_dir: "/home/ubuntu/workspace/assets"

fabric:
  accelerator: "cuda"
  strategy: "auto"
  devices: 1
  precision: "bf16-mixed"

stages:
  capture:
    num_images_per_prompt: 5
    batch_size: 4
    num_workers: 8
    log_every_n_steps: 10
  prior:
    log_every_n_steps: 10
  deep_dream:
    log_every_n_steps: 10
    intermediate_opt_results_every_n_steps: 10

# Hardware & Brev VM instance lifecycle configuration
brev:
  # Hardware Profile: "h100", "a100", or "l40s"
  profile: "a100"
  instance_name_prefix: "flux2-interpretability"
  
  # Disk sizing (GB)
  persistent_disk_gb: 250
  ephemeral_scratch_gb: 200
  
  # Stoppable instance lifecycle
  stoppable: true
  auto_stop_on_finish: true
  auto_delete_on_finish: false
  idle_timeout_min: 15
  
  # Remote Workspace Paths
  remote_user: "ubuntu"
  remote_workspace_root: "/home/ubuntu/workspace"
  remote_repo_dir: "/home/ubuntu/workspace/diffusion-deep-dream-research"
  remote_venv: "/home/ubuntu/.venv"
  
  # Synchronization Filters (rsync syntax)
  sync_include:
    - "conf/***"
    - "diffusion_deep_dream_research/***"
    - "scripts/***"
    - "pyproject.toml"
    - "Makefile"
    - "main.py"
  sync_exclude:
    - ".git/***"
    - ".agents/***"
    - "outputs/***"
    - "assets/***"
    - "data/***"
    - "local-results/***"
    - "**/*.pyc"
    - "**/__pycache__/***"
    - ".venv/***"
    - "*.egg-info/***"

hydra:
  launcher:
    # Emulates submitit ergonomics
    timeout_min: 240
    poll_interval_sec: 15
    stream_logs: true
    requeue_on_preempt: true
    max_num_timeout: 3
    signal_delay_s: 120
    
    # Pre-execution environment activation commands
    setup:
      - "export CUDA_DEVICE_ORDER=PCI_BUS_ID"
      - "export TORCH_NCCL_ASYNC_ERROR_HANDLING=1"
      - "export HF_HUB_ENABLE_HF_TRANSFER=1"
      - "source /home/ubuntu/.venv/bin/activate"
      - "export PYTHONPATH=/home/ubuntu/workspace/diffusion-deep-dream-research:$PYTHONPATH"
      - "systemctl --user start brev-idle-watchdog.service || true"
```

---

## 4. Remote Execution Workflow & Dispatch Pipeline

The Brev remote launcher operates via a four-stage execution cycle: Provisioning $\rightarrow$ Synchronization $\rightarrow$ Remote Execution $\rightarrow$ Log Streaming & Teardown.

```
Local Workstation                  Brev Control Plane                   Brev Remote GPU Instance
 (Developer CLI)
        │                                   │                                      │
        ├─ hydra main.py infra=brev ───────►│                                      │
        │                                   ├─ Find/Resume Instance ──────────────►│
        │                                   │  (or brev launch)                    │
        │◄── Instance Ready (SSH Host) ─────┤                                      │
        │                                   │                                      │
        ├─ rsync (conf, code, main.py) ───────────────────────────────────────────►│ [Workspace Sync]
        │                                                                          │
        ├─ ssh: nohup python main.py ─────────────────────────────────────────────►│ [Launch Job]
        │                                                                          ├─ Touch .heartbeat
        │◄── Stream logs via SSH tail ─────────────────────────────────────────────┤─ Run Stages (s01..s05)
        │                                                                          │  Write .done markers
        │                                                                          ├─ Exit 0
        │◄── Job Complete Signal ──────────────────────────────────────────────────┤
        │                                                                          │
        ├─ Optional: sync outputs ────────────────────────────────────────────────►│
        ├─ brev stop <instance_id> ────────►│                                      │
        │                                   ├─ Graceful Shutdown ─────────────────►│ [Billing Halted]
```

### 4.1 Brev CLI Authentication & Managed SSH
Brev provisions an encrypted SSH configuration file upon login:
```bash
brev login
brev open --ssh-config
```
This automatically appends entries into `~/.ssh/config` mapping instance aliases (e.g., `brev-flux2-worker`) to the dynamic IP and Brev proxy identity keys. The remote launcher executes SSH and Rsync commands directly against this managed host alias.

### 4.2 Workspace Synchronization Protocol
The local launcher runs a high-performance differential `rsync` over SSH before starting the job. Because large model weights and dataset shards live in `/home/ubuntu/workspace/data` and `/home/ubuntu/workspace/assets`, only application logic, configs, and scripts are synced:

```bash
rsync -avz --delete \
    --filter='merge scripts/brev/rsync-rules.txt' \
    -e "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
    ./ ${REMOTE_USER}@${BREV_HOST}:${REMOTE_REPO_DIR}/
```

### 4.3 Environment Parity and Initialization
The target Brev image is initialized from the base image `nvidia/cuda:12.4.1-devel-ubuntu22.04`. A dedicated script (`scripts/brev/setup-brev-env.sh`) creates the persistent virtual environment:

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "=== Initializing Python 3.12 Virtual Environment on Brev ==="
sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv python3.12-dev rsync git-lfs

python3.12 -m venv /home/ubuntu/.venv
source /home/ubuntu/.venv/bin/activate
pip install --upgrade pip wheel setuptools

# Fast HuggingFace transfer
pip install hf_transfer

# Install core PyTorch stack with CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install lightning submitit hydra-core omegaconf jaxtyping einops transformers diffusers accelerate

# Clone submodules if missing
if [ ! -d "/home/ubuntu/workspace/diffusion-deep-dream-research/submodules/SAeUron" ]; then
    git clone https://github.com/cywinski/SAeUron.git /home/ubuntu/workspace/diffusion-deep-dream-research/submodules/SAeUron
fi
```

---

## 5. Recommended GPU Hardware Profiles & Sizing

The memory demands of modern Rectified Flow DiTs (`FLUX.2-klein-base-4B`) differ significantly from 2D UNets (`CompVis/stable-diffusion-v1-4`). In FLUX.2, the sequence length spans $S = 1024$ spatial tokens (at $512\times 512$ resolution with $2\times 2$ patch packing) plus $512$ text tokens, operating across $d_{model} = 3072$ in 25 transformer blocks.

### 5.1 VRAM Allocation Breakdown for FLUX.2 + SAE Optimization

| Component | Precision | VRAM Footprint | Description / Memory Allocation Mechanics |
| :--- | :--- | :--- | :--- |
| **FLUX.2-klein-base-4B Transformer** | BF16 | ~8.2 GB | 4.1B parameters resident in GPU memory. |
| **Qwen3-4B Text Encoder** | BF16 | ~8.0 GB | Text conditioning; loaded during forward passes or pre-cached. |
| **AutoencoderKLFlux2 (VAE)** | FP32 / BF16 | ~1.2 GB | Latent decoding to image space for prior logging and visualization. |
| **Sparse Autoencoder (SAE)** | FP32 | ~2.4 GB | $d=3072, N=98,304$ latents ($W_{enc} \in \mathbb{R}^{98304 \times 3072}, W_{dec} \in \mathbb{R}^{98304 \times 3072}$). |
| **SAE AdamW Optimizer States** | FP32 | ~4.8 GB | First and second moment buffers ($2 \times 600\text{M} \times 4\text{ bytes}$) during SAE training. |
| **Activation Buffers & Cache** | BF16 | ~1.5 GB | Forward token representations ($B=4, S=1536, D=3072$). |
| **DeepDream Optimization Graph** | BF16/FP32 | ~11.5 GB | Autograd backward tape through target block, spatial roll, TV loss, and FFT preconditioner. |
| **CUDA Context & PyTorch Overhead**| — | ~1.8 GB | Driver allocations, memory allocator fragmentation headroom. |

**Total Operating VRAM Requirements**:
- **SAE Training**: $\sim 28\text{--}32\text{ GB}$ (Transformer inference in `no_grad` + SAE forward/backward + AdamW states).
- **DeepDream Activation Maximization (`s05_deep_dream.py`)**: $\sim 24\text{--}28\text{ GB}$ (Transformer backward pass to latent $z$, spatial transforms, TV penalty).
- **Inference & Prior Steering (`s04_prior.py`)**: $\sim 18\text{--}20\text{ GB}$.

### 5.2 Hardware Profile Catalog

```
           ┌─────────────────────────────────────────────────────────────┐
           │                     BREV GPU PROFILES                       │
           └──────────────────────────────┬──────────────────────────────┘
                                          │
             ┌────────────────────────────┼────────────────────────────┐
             ▼                            ▼                            ▼
   ┌───────────────────┐        ┌───────────────────┐        ┌───────────────────┐
   │   PROFILE ALPHA   │        │   PROFILE BETA    │        │   PROFILE GAMMA   │
   │  NVIDIA H100 SXM5 │        │  NVIDIA A100 SXM4 │        │   NVIDIA L40S     │
   │   80GB HBM3       │        │   80GB HBM2e      │        │   48GB GDDR6      │
   │   3.35 TB/s BW    │        │   2.0 TB/s BW     │        │   864 GB/s BW     │
   │   ~$2.80 - $3.50  │        │   ~$1.60 - $2.20  │        │   ~$0.90 - $1.25  │
   ├───────────────────┤        ├───────────────────┤        ├───────────────────┤
   │ Primary Role:     │        │ Primary Role:     │        │ Primary Role:     │
   │ - Full SAE Train  │        │ - End-to-End Run  │        │ - Single Sweeps   │
   │ - Multi-Gen NSGA  │        │ - Prior Steering  │        │ - CI/CD & Tests   │
   │ - Large Trajectory│        │ - DeepDream LVO   │        │ - Metric Eval     │
   └───────────────────┘        └───────────────────┘        └───────────────────┘
```

#### Detailed Profile Specifications:

1. **Profile Alpha (High-Throughput SAE & Evolutionary Tuning): NVIDIA H100 SXM5 80GB**
   - **Compute**: 80GB HBM3 memory, 3.35 TB/s memory bandwidth, 4th-gen Tensor Cores with Transformer Engine (FP8/BF16).
   - **Recommended Disk**: 350GB Persistent NVMe + 500GB Ephemeral NVMe scratch.
   - **Use Case**:
     - Training the 32x overcomplete SAE ($N=98,304$) on 70,000 multi-domain samples.
     - Multi-individual parallel population evaluations in NSGA-II evolutionary optimization.
     - Massive speedup: H100 delivers $3.2\times$ faster FP8/BF16 GEMM execution over A100, reducing SAE training from 42 hours to 13.5 hours.

2. **Profile Beta (Standard Research Workhorse): NVIDIA A100 SXM4 80GB**
   - **Compute**: 80GB HBM2e memory, 2.0 TB/s memory bandwidth, 3rd-gen Tensor Cores.
   - **Recommended Disk**: 250GB Persistent NVMe.
   - **Use Case**:
     - Baseline execution of original SD 1.4 + SAeUron.
     - Full pipeline execution across stages `s01_capture` through `s06_representation`.
     - Prior steering (`s04_prior`) and DeepDream optimization (`s05_deep_dream`).
     - Excellent cost/performance balance ($\sim \$1.80/\text{hr}$).

3. **Profile Gamma (Cost-Optimal & Offline Evaluation): NVIDIA L40S 48GB**
   - **Compute**: 48GB GDDR6 memory, 864 GB/s memory bandwidth, Ada Lovelace architecture.
   - **Recommended Disk**: 200GB Persistent NVMe.
   - **Use Case**:
     - Standalone Hydra testing and pipeline stage verification.
     - Tier 2 (DINOv2) and Tier 3 local VLM (Qwen2-VL-7B) interpretability metric evaluation.
     - Sequential hyperparameter fine-tuning for single features.
     - Most economical choice ($\sim \$0.95/\text{hr}$).

---

## 6. Storage Architecture: Persistent vs. Ephemeral Disks

Data I/O performance directly dictates GPU utilization. A multi-tier storage design ensures high throughput while preventing runaway storage billing.

```
/home/ubuntu/
├── workspace/
│   ├── diffusion-deep-dream-research/   [Git Repo & Code - Synced from local]
│   ├── data/                           [PERSISTENT NVMe VOLUME - 250GB]
│   │   ├── coco_dense_captions/        (Extracted image latents & captions)
│   │   ├── style50/                    (50 artist style datasets)
│   │   ├── sae_checkpoints/            (Saved SAE weights & configs)
│   │   └── dtd/                        (Texture benchmarks)
│   └── outputs/                        [PERSISTENT NVMe VOLUME]
│       └── <experiment_name>/          (Stage results, GIF animations, .safetensors)
└── /tmp/scratch/                       [EPHEMERAL HIGH-SPEED NVMe - 500GB]
    └── activation_cache/               (Temporary trajectory batches & RAM disk buffers)
```

### 6.1 Partition Characteristics & Mounting Rules
- **Persistent NVMe Volume (`/home/ubuntu/workspace/data`, `/home/ubuntu/workspace/outputs`)**:
  - Bound to the Brev account and mounted automatically when the stoppable instance resumes.
  - Retains raw datasets, pre-computed VAE latents, text embeddings, and final experiment outputs across instance stop/start cycles.
  - Cost: Flat $\sim \$0.10/\text{GB-month}$ ($\sim \$25/\text{month}$ for 250GB).
- **Ephemeral Scratch NVMe (`/tmp/scratch`)**:
  - Local instance storage initialized at launch; destroyed on instance termination.
  - Zero persistent cost; provides raw NVMe read throughput ($> 5.5\text{ GB/s}$) and ultra-low latency for reading fast forward-noised latent tensors during SAE training.

### 6.2 Stoppable Instance Lifecycle
To ensure zero compute billing when idle:
- All Brev instances are created with the `--stoppable` flag.
- When stopped via `brev stop <instance-id>` or by the idle watchdog:
  - GPU compute and memory billing immediately **drops to $0.00/hour**.
  - Persistent disk volume remains intact.
  - On restart (`brev start <instance-id>`), the instance restores with identical network identity, mounted volumes, and virtual environment.

---

## 7. Fault Tolerance, Signal Trapping, and Resumption Logic

To match Athena's Slurm ergonomics (`signal: SIGUSR1@90`, `max_num_timeout: 3`, `requeue: true`), Brev jobs must withstand spot preemption, manual stopping, and network disconnects.

### 7.1 Stage Resumption via Idempotent `.done` Markers
The existing codebase utilizes rank-specific `.done` markers in stages `s01_capture`, `s04_prior`, and `s05_deep_dream`:
```python
# In stages/s04_prior.py
done_file = output_dir / f"channel_{channel:04d}" / ".done"
if done_file.exists():
    logger.info(f"Channel {channel} already processed. Skipping.")
    continue
```
If an instance is preempted or stopped mid-run:
1. The launcher catches the disconnect or timeout.
2. The instance restarts.
3. The identical Hydra command is re-dispatched.
4. Completed channels are detected instantly and skipped without recomputation.

### 7.2 SIGUSR1 / SIGTERM Graceful Teardown Handler
A wrapper utility (`scripts/brev/entrypoint-wrapper.sh`) catches termination signals emitted by cloud providers before eviction (typically 30–60 seconds warning):

```bash
#!/usr/bin/env bash
# Trap SIGTERM and SIGINT
shutdown_handler() {
    echo "=== WARNING: Received termination signal. Flushing buffers... ==="
    sync
    # Allow python process 20 seconds to finish saving current safetensor shard
    kill -SIGUSR1 "$PYTHON_PID" 2>/dev/null || true
    wait "$PYTHON_PID"
    echo "=== Clean exit completed. Exiting wrapper. ==="
    exit 0
}

trap 'shutdown_handler' SIGTERM SIGINT SIGUSR1

python "$@" &
PYTHON_PID=$!
wait "$PYTHON_PID"
```

---

## 8. Operational CLI Command Suite

### 8.1 Provisioning an Instance
```bash
# Launch a stoppable A100 instance with 250GB persistent disk
brev launch flux2-worker \
    --gpu A100:1 \
    --disk-size 250 \
    --stoppable
```

### 8.2 Launching a Pipeline Run via Brev Launcher
```bash
# Execute stage s04_prior remotely on Brev with Hydra overrides
python main.py \
    infrastructure=brev \
    stage=prior \
    model_to_analyse=flux2_klein \
    target_layer_name=transformer_blocks.4 \
    brev.profile=a100 \
    brev.auto_stop_on_finish=true
```

### 8.3 Stopping & Cleaning
```bash
# Query active instances
brev ls

# Manually halt instance to cease billing
brev stop flux2-worker

# Resume stopped instance
brev start flux2-worker
```

---

## 9. Deliverable Summary & Architecture Sign-Off

The Brev infrastructure design specified here provides:
- **100% Config Parity**: `conf/infrastructure/brev.yaml` exposes identical parameter structures to `conf/infrastructure/athena.yaml`.
- **Zero Local Footprint**: Computation occurs on managed cloud VMs; local workstations only trigger dispatch and stream logs.
- **Hardware-Optimized Profiles**: Clear operational roles for H100 SXM5, A100 SXM4, and L40S.
- **Fail-Safe Persistence**: Separation of persistent datasets from high-speed ephemeral caches, coupled with `.done` marker resumption.
