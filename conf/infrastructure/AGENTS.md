# Infrastructure Configuration Operational Guide (`conf/infrastructure/`)

## 1. Directory Purpose
`conf/infrastructure/` defines hardware acceleration targets, cluster execution backends (Submitit Slurm vs Local vs NVIDIA Brev), directory pathing (`data_root`), and distributed Fabric parameters.

## 2. Key Components and Files
- `conf/infrastructure/athena.yaml`: Configuration for Academic Slurm Cluster (Athena / PL-Grid):
  - Launcher: `submitit_slurm`
  - Slurm partition: `plgrid-gpu-a100`, account: `plgmusicxai01-gpu-a100`
  - Resources: `nodes: 1`, `cpus_per_task: 16`, `mem_gb: 125`, `timeout_min: 30`
  - Requeue and fault-tolerance: `signal: SIGUSR1@90`, `requeue: true`, `max_num_timeout: 3`
  - Storage: `${oc.env:PLG_GROUPS_STORAGE}/plggailpwmm/aszokalski/${project_name}`
- `conf/infrastructure/local.yaml`: Lightweight CPU configuration for local testing:
  - Launcher: `submitit_local`
  - Accelerator: `cpu`
  - Minimal batch sizing for offline validation
- Target addition:
  - `conf/infrastructure/brev.yaml`: Configuration for NVIDIA Brev cloud GPU instances (A100/H100/L40S) with idle watchdog poweroff protection.

## 3. Dependencies and Relationships
- Bound via Hydra defaults in `conf/config.yaml` (`infrastructure: athena` by default).
- Overrides Hydra's `/hydra/launcher` package to route jobs through Submitit or remote dispatchers.
- Dictates `FabricConfig` (`accelerator: cuda` or `cpu`) passed to Lightning Fabric across stages.

## 4. Interfaces and Contracts
- Must declare `# @package _global_` at the top of the YAML file.
- Must configure:
  - `infrastructure_name`: string identifier (`athena`, `local`, `brev`).
  - `data_root`: root directory for `assets/` and `outputs/`.
  - `fabric.accelerator`: `cuda`, `cpu`, or `auto`.
  - Launcher parameters under `hydra.launcher`.

## 5. Operational Instructions for AI Agents
- **Local Testing**: Always test pipeline logic with `infrastructure=local` to avoid attempting remote Slurm or Brev connections.
- **Never Run Mutating Cluster Commands**: AI agents must not submit actual live compute jobs or spin up billable cloud instances without explicit mandate.
- **Validating Brev Config**: Ensure `conf/infrastructure/brev.yaml` specifies `idle_timeout_min: 15` and references the systemd watchdog daemon.
