# Developer entry points. Everything runs through uv so the locked environment is used.
# `make help` lists the targets.

UV ?= uv
SYNTHETIC := data/processed/synthetic
PORT ?= 8000
# Checkpoint for `make serve`; falls back to the PROSOPO_CHECKPOINT environment variable.
CKPT ?= $(PROSOPO_CHECKPOINT)
IMAGE ?= prosopo:dev

.DEFAULT_GOAL := help
.PHONY: help install hooks lint format test typecheck smoke serve docker-build check clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv from uv.lock with all extras and dev tools
	$(UV) sync --all-extras

hooks: ## Install the git pre-commit hooks
	$(UV) run pre-commit install

lint: ## Ruff lint and format check (no changes)
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Apply ruff fixes and formatting
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test: ## Run the test suite with coverage
	$(UV) run pytest --cov=prosopo --cov-report=term-missing

typecheck: ## Run mypy on the package
	$(UV) run mypy src

smoke: ## Train the tiny model for a few steps on synthetic data (CPU, ~1 min)
	$(UV) run python scripts/make_synthetic_dataset.py --out $(SYNTHETIC)
	$(UV) run prosopo-train model=tiny trainer=smoke data=ferplus \
		data.manifest=$(SYNTHETIC)/manifest.csv data.num_workers=0

serve: ## Serve the API: make serve CKPT=path/to/best.ckpt
	@test -n "$(CKPT)" || { echo "Set CKPT=path/to/best.ckpt (or PROSOPO_CHECKPOINT)"; exit 1; }
	PROSOPO_CHECKPOINT="$(CKPT)" $(UV) run uvicorn prosopo.serve.api:app --host 127.0.0.1 --port $(PORT)

docker-build: ## Build the CPU inference image
	docker build -t $(IMAGE) .

check: lint typecheck test ## Everything CI checks, plus mypy

clean: ## Remove caches and the synthetic dataset (keeps outputs/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov coverage.xml $(SYNTHETIC)
