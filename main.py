import os
from pathlib import Path
import sys
import traceback
from typing import Any, Callable

import hydra
from loguru import logger
from omegaconf import OmegaConf
import submitit

from diffusion_deep_dream_research.config.config_schema import (
    ExperimentConfig,
    Stage,
    register_configs,
)
from diffusion_deep_dream_research.stages.s00_provision import run_provision
from diffusion_deep_dream_research.stages.s01_capture import run_capture
from diffusion_deep_dream_research.stages.s02_timestep_analysis import run_timestep_analysis
from diffusion_deep_dream_research.stages.s03_plots import run_plots
from diffusion_deep_dream_research.stages.s04_prior import run_prior
from diffusion_deep_dream_research.stages.s05_deep_dream import run_deep_dream
from diffusion_deep_dream_research.stages.s06_representation import run_representation
from diffusion_deep_dream_research.stages.s08_evolution import run_evolution
from diffusion_deep_dream_research.utils.heartbeat import HeartbeatReporter
from diffusion_deep_dream_research.utils.logging import setup_distributed_logging

register_configs()

stages: dict[Stage, Callable[[ExperimentConfig], Any]] = {
    Stage.provision: run_provision,
    Stage.capture: run_capture,
    Stage.timestep_analysis: run_timestep_analysis,
    Stage.plots: run_plots,
    Stage.prior: run_prior,
    Stage.deep_dream: run_deep_dream,
    Stage.representation: run_representation,
    Stage.evolution: run_evolution,
}


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: ExperimentConfig) -> None:
    try:
        env = submitit.JobEnvironment()
    except RuntimeError:
        logger.warning(
            "Submitit env not found. If you want to run on Submitit make sure to use the --multirun flag."
        )
        env = None

    if env is not None:
        setup_distributed_logging(env.global_rank)
        logger.info(f"Submitit Job Environment: {env}")

    config: ExperimentConfig = OmegaConf.to_object(cfg)
    heartbeat = HeartbeatReporter.from_config(config)
    logger.info(f"Running with config: {OmegaConf.to_yaml(cfg)}")
    logger.info(f"Executing stage: {config.stage}...")

    try:
        with heartbeat.guard(str(config.stage)):
            stages[config.stage](config)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        sys.stdout.flush()
        sys.stderr.flush()

    cwd = Path(os.getcwd())
    try:
        rel_dir = str(cwd.relative_to(Path(config.outputs_dir)))
    except ValueError:
        rel_dir = str(cwd)

    logger.info(
        f"Done! Results at: \n [absolute] {cwd} \n [relative to outputs] {rel_dir}"
    )


if __name__ == "__main__":
    main()
