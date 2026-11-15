PROJECT_NAME := diffusion-deep-dream-research
BREV_RUNNER := python scripts/brev/brev-remote-runner.py
.PHONY: help env remove-env submodules install clean test brev-preflight brev-setup brev-baseline brev-pull brev-stop

# Default target: lists commands
help:
	@echo "Available commands:"
	@echo "  make env		  - Set up conda environment"
	@echo "  make remove-env  - Remove the conda environment"
	@echo "  make install     - Install all dependencies"
	@echo "  make clean       - Remove Python cache files"
	@echo "  make submodules  - Initialize/update git submodules"
	@echo "  make test        - Run the test suite"
	@echo "  make brev-preflight - Verify local Brev CLI & SSH readiness"
	@echo "  make brev-setup  - Sync code & provision Brev instance"
	@echo "  make brev-baseline - Run Stage 1 s00->s06 baseline on Brev"
	@echo "  make brev-pull   - Pull Stage 1 report and artifact bundle"
	@echo "  make brev-stop   - Stop Brev instance to halt GPU billing"

env:
	conda create -n $(PROJECT_NAME)-env python=3.12 -y -vv
	@echo "Conda environment '$(PROJECT_NAME)-env' created."
	@echo "To activate the environment, run: conda activate $(PROJECT_NAME)-env"


remove-env:
	conda env remove -n $(PROJECT_NAME)-env -vv || true

submodules:
	git submodule update --init --recursive

install: submodules
	@echo "Installing packages"
	pip install -e .

clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

test:
	pytest tests/

brev-preflight:
	$(BREV_RUNNER) --preflight

brev-setup:
	$(BREV_RUNNER) --setup

brev-baseline:
	$(BREV_RUNNER) --run-stage1-baseline

brev-pull:
	$(BREV_RUNNER) --pull-outputs

brev-stop:
	$(BREV_RUNNER) --stop