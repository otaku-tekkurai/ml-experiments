.PHONY: help install sync lock lint format check test clean \
        new-exp run mlflow jupyter

# Default target
help:
	@echo "ML Experiments Monorepo"
	@echo ""
	@echo "Setup:"
	@echo "  make install     Install all dependencies"
	@echo "  make sync        Sync dependencies (after adding new ones)"
	@echo "  make lock        Update lock file"
	@echo ""
	@echo "Development:"
	@echo "  make lint        Run ruff linter"
	@echo "  make format      Format code with ruff"
	@echo "  make check       Run lint + format check"
	@echo "  make test        Run tests"
	@echo ""
	@echo "Experiments:"
	@echo "  make new-exp NAME=\"my experiment\"    Create new experiment"
	@echo "  make run EXP=exp-001-example         Run experiment's train.py"
	@echo "  make run-pkg PKG=exp-001-example CMD=\"python train.py\"  Run command in package"
	@echo ""
	@echo "Tools:"
	@echo "  make mlflow      Start MLflow UI (http://localhost:5000)"
	@echo "  make jupyter     Start Jupyter Lab"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean       Remove caches and build artifacts"
	@echo "  make clean-all   Remove everything including .venv"

# =============================================================================
# Setup
# =============================================================================

install:
	uv sync

sync:
	uv sync

lock:
	uv lock

# =============================================================================
# Code Quality
# =============================================================================

lint:
	uv run ruff check .

format:
	uv run ruff format .

check:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

# =============================================================================
# Experiments
# =============================================================================

# Create a new experiment: make new-exp NAME="my experiment"
new-exp:
ifndef NAME
	$(error NAME is required. Usage: make new-exp NAME="my experiment")
endif
	uv run python scripts/new_experiment.py "$(NAME)"
	@echo ""
	@echo "Don't forget to run 'make sync' to install dependencies!"

# Run an experiment: make run EXP=exp-001-example
run:
ifndef EXP
	$(error EXP is required. Usage: make run EXP=exp-001-example)
endif
	uv run --package $(EXP) python experiments/$(EXP)/train.py

# Run arbitrary command in a package context: make run-pkg PKG=exp-001-example CMD="python train.py"
run-pkg:
ifndef PKG
	$(error PKG is required. Usage: make run-pkg PKG=exp-001-example CMD="python script.py")
endif
ifndef CMD
	$(error CMD is required. Usage: make run-pkg PKG=exp-001-example CMD="python script.py")
endif
	cd experiments/$(PKG) && uv run --package $(PKG) $(CMD)

# List all experiments
list-exp:
	@echo "Experiments:"
	@ls -1 experiments/ 2>/dev/null || echo "  (none)"

# =============================================================================
# Tools
# =============================================================================

mlflow:
	uv run mlflow ui

jupyter:
	uv run jupyter lab

# =============================================================================
# Cleanup
# =============================================================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

clean-all: clean
	rm -rf .venv
	rm -rf mlruns
