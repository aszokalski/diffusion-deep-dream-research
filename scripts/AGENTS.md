# Scripts Operational Guide (`scripts/`)

## 1. Directory Purpose
`scripts/` provides command-line utilities, cluster initialization shell scripts, interactive visualization tools (`inspector.py`), and daemon specifications for environment setup and monitoring.

## 2. Key Components and Files
- `inspector.py`:
  - Interactive Streamlit application (`streamlit run scripts/inspector.py -- --base_dir <path>`).
  - Displays per-channel activation frequency curves, Altair peak activity charts, DeepDream visual results, step-by-step optimization scrubbers, and prior comparisons.
- `setup-plg.sh`:
  - Cluster setup script for PL-Grid Athena environment: loads modules (`CUDA/12.1.1`, `cuDNN`), sets proxy variables, and activates conda environments.
- `start-interactive-session.sh`:
  - Launches interactive Slurm GPU session via `salloc` for debugging.
- Target additions:
  - `brev-idle-watchdog.sh`: GPU idle monitoring and automatic instance shutdown watchdog for NVIDIA Brev.
  - `brev-setup.sh`: Automated environment provisioning script for Brev cloud instances.

## 3. Dependencies and Relationships
- `inspector.py` consumes sharded representation artifacts created by `s06_representation` (`index_metadata.pkl`, `channel_*.pkl`).
- Relies on `streamlit`, `altair`, `pandas`, `hydra-core`, and `diffusion_deep_dream_research.utils`.
- Shell scripts interact with Slurm (`salloc`, `sbatch`) and Linux systemd / nvidia-smi.

## 4. Interfaces and Contracts
- **Streamlit Launch Contract**:
  `streamlit run scripts/inspector.py -- --base_dir <outputs_dir>/<experiment_name>/representation/...`
- **Watchdog Contract**: Touches `/home/ubuntu/workspace/.heartbeat` and monitors `nvidia-smi` utilization. Powers off when idle for > 15 minutes.

## 5. Operational Instructions for AI Agents
- **Do Not Start GUI Daemons in CI**: Do not launch `streamlit run` during non-interactive automated test runs.
- **Environment Isolation**: Always review environment variables in `setup-plg.sh` before adapting for Brev cloud instances.
- **Verification**: Verify `inspector.py` syntax with `python -m py_compile scripts/inspector.py`.
