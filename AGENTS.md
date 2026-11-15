# Root Operational Guide for AI Agents

## 1. Directory Purpose
This is the root workspace directory for the `diffusion-deep-dream-research` project. It contains top-level project governance (`PROJECT.md`, `README.md`, `LICENSE`), configuration manifests (`pyproject.toml`, `Makefile`, `.gitmodules`), and the primary entrypoint `main.py` orchestrating all pipeline stages via Hydra.

## 2. Key Components and Files
- `main.py`: Primary CLI entrypoint decorated with `@hydra.main(config_path="conf", config_name="config")`. Dispatches configured `stage` (`s00_provision` through `s06_representation`).
- `pyproject.toml`: Project metadata, flit_core build backend, Python ~=3.12 dependencies (`torch`, `diffusers`, `hydra-core`, `lightning`, `submitit`).
- `Makefile`: Convenient development targets (`lint`, `test`, `format`, `clean`).
- `PROJECT.md`: System architecture, module boundaries, milestone roadmap (M1–M6), and interface contracts.
- `conf/`: Hierarchical Hydra YAML configuration tree.
- `diffusion_deep_dream_research/`: Core Python package containing models, hooks, regularisation, stages, and utilities.
- `research/`: Architectural research notes, layer discovery protocols, and implementation plans.
- `scripts/`: Diagnostic tools (`inspector.py`) and cluster environment scripts.
- `tests/`: Automated pytest test suite.

## 3. Dependencies and Relationships
- Consumes configuration tree from `conf/`.
- Imports pipeline stage runners from `diffusion_deep_dream_research.stages`.
- Leverages `submitit` for Slurm/Local job clustering and `pytorch_lightning.Fabric` for distributed training/capture.
- Communicates with `research/` for ongoing experimental specs and `.agent/skills/` for execution workflows.

## 4. Interfaces and Contracts
- **CLI Invocations**:
  - Direct execution: `python main.py stage=<stage_name> infrastructure=local`
  - Slurm cluster sweep: `python main.py stage=<stage_name> infrastructure=athena --multirun`
  - Cloud Brev dispatch: `python main.py stage=<stage_name> infrastructure=brev --multirun`
- **Output Hierarchy**:
  - Single run: `${outputs_dir}/${experiment_name}/${stage}/${now:%Y-%m-%d}/${now:%H-%M-%S}`
  - Multirun sweep: `${outputs_dir}/${experiment_name}/${stage}/multirun/${now:%Y-%m-%d}/${now:%H-%M-%S}/${hydra.job.num}`

## 5. Operational Instructions for AI Agents
- **Strict Immutability**: Do NOT edit or delete existing tracked repository files (`main.py`, `pyproject.toml`, etc.) during survey or planning phases.
- **Verification**: Run `python main.py --help` or `pytest tests/` to confirm syntax and dependency integrity.
- **Sandboxed Execution**: Keep local build, lint, and test commands sandboxed (`BypassSandbox=false`); `BypassSandbox=true` is permitted only for `./scripts/brev/brev-remote-runner.py`, `brev`, and `git` CLI commands.
- **Agent Artifacts**: Store all agent state, briefing, and handoff reports strictly within `.agents/teamwork/<agent_state_folder>/`.
