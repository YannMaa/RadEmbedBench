# RadEmbedBench developer Makefile.
# Targets are thin wrappers around uv + hydra + pytest. They work locally on
# Mac (CPU/MPS) and inside the Apptainer image on HPC.

SHELL := /usr/bin/env bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON ?= python
UV ?= uv

# Auto-pick the right uv extras based on the host OS. Override on the CLI
# if needed: `make env EXTRAS="--extra gpu --extra tracking"`.
ifeq ($(shell uname -s),Darwin)
    # faiss-cpu is included for local unit-test coverage of the retrieval benchmark.
    DEFAULT_EXTRAS := --extra cpu --extra dev --extra tracking --extra stats --extra retrieval
else
    DEFAULT_EXTRAS := --extra gpu --extra dev --extra tracking --extra stats --extra medvlm --extra retrieval
endif
EXTRAS ?= $(DEFAULT_EXTRAS)

# Hydra overrides forwarded to entry points: `make embed ARGS="model=dummy"`.
ARGS ?=

.PHONY: help env env-min lock sync upgrade clean lint format type test test-cov \
        embed probe retrieve report smoke slurm-smoke docker-build docker-smoke \
        apptainer-build precommit-install precommit

help:  ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

env:  ## Create the local virtualenv and install all dev extras.
	$(UV) sync $(EXTRAS)

env-min:  ## Minimal env: core deps only (no torch, no tracking).
	$(UV) sync

lock:  ## Refresh uv.lock from pyproject.toml.
	$(UV) lock

sync:  ## Sync the venv to uv.lock without resolving.
	$(UV) sync --frozen $(EXTRAS)

upgrade:  ## Upgrade dependencies and refresh the lockfile.
	$(UV) lock --upgrade

clean:  ## Remove caches, build artifacts, and Hydra outputs.
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -rf results/runs results/embeddings outputs multirun .hydra
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

lint:  ## Run ruff + black --check.
	$(UV) run ruff check radembedbench scripts tests
	$(UV) run black --check radembedbench scripts tests

format:  ## Auto-format with ruff + black.
	$(UV) run ruff check --fix radembedbench scripts tests
	$(UV) run black radembedbench scripts tests

type:  ## Run mypy.
	$(UV) run mypy radembedbench

test:  ## Run pytest (unit tests + integration tests, sequentially to avoid faiss/torch conflict).
	WANDB_MODE=disabled $(UV) run pytest -q tests/unit/
	WANDB_MODE=disabled $(UV) run pytest -q tests/test_configs.py tests/test_smoke.py tests/test_cbmir_pipeline.py tests/test_medfmc_pipeline.py

test-unit:  ## Run unit tests only (no torch, fast).
	WANDB_MODE=disabled $(UV) run pytest -q tests/unit/

test-integration:  ## Run integration tests only (smoke + config + CBMIR/MedFMC pipeline).
	WANDB_MODE=disabled $(UV) run pytest -q tests/test_configs.py tests/test_smoke.py tests/test_cbmir_pipeline.py tests/test_medfmc_pipeline.py

test-cov:  ## Run pytest with coverage (unit tests only to avoid faiss/torch segfault on macOS).
	WANDB_MODE=disabled $(UV) run pytest --cov=radembedbench --cov-report=term-missing tests/unit/

precommit-install:  ## Install pre-commit hooks.
	$(UV) run pre-commit install

precommit:  ## Run pre-commit on all files.
	$(UV) run pre-commit run --all-files

embed:  ## Run scripts/embed.py with $(ARGS).
	$(UV) run $(PYTHON) scripts/embed.py $(ARGS)

probe:  ## Run scripts/probe.py with $(ARGS).
	$(UV) run $(PYTHON) scripts/probe.py $(ARGS)

retrieve:  ## Run scripts/retrieve.py with $(ARGS).
	$(UV) run $(PYTHON) scripts/retrieve.py $(ARGS)

report:  ## Run scripts/report.py with $(ARGS).
	$(UV) run $(PYTHON) scripts/report.py $(ARGS)

smoke:  ## End-to-end smoke run (dummy model + dummy data, no W&B).
	WANDB_MODE=disabled $(UV) run $(PYTHON) scripts/embed.py +experiment=smoke

slurm-smoke:  ## Submit the 5-min HPC smoke job.
	sbatch scripts/slurm/smoke.sbatch

docker-build:  ## Build the local Docker image.
	docker build -t radembedbench:0.0.1 .

docker-smoke:  ## Run the smoke test inside the Docker image.
	docker run --rm -v "$$PWD":/workspace radembedbench:0.0.1 \
		python scripts/embed.py +experiment=smoke

apptainer-build:  ## Build the Apptainer .sif image (requires apptainer).
	apptainer build radembedbench.sif apptainer.def
