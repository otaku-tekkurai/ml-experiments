#!/usr/bin/env python3
"""Script to create a new experiment from template."""

import argparse
import re
import sys
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).parent.parent / "experiments"


def get_next_experiment_number() -> int:
    """Get the next experiment number based on existing experiments."""
    existing = list(EXPERIMENTS_DIR.glob("exp-*"))
    if not existing:
        return 1

    numbers = []
    for exp_dir in existing:
        match = re.match(r"exp-(\d+)", exp_dir.name)
        if match:
            numbers.append(int(match.group(1)))

    return max(numbers) + 1 if numbers else 1


def create_experiment(name: str, exp_num: int | None = None) -> Path:
    """Create a new experiment directory with template files."""
    if exp_num is None:
        exp_num = get_next_experiment_number()

    # Sanitize name for directory
    safe_name = re.sub(r"[^a-z0-9-]", "-", name.lower())
    safe_name = re.sub(r"-+", "-", safe_name).strip("-")

    exp_dir_name = f"exp-{exp_num:03d}-{safe_name}"
    exp_dir = EXPERIMENTS_DIR / exp_dir_name

    if exp_dir.exists():
        print(f"Error: {exp_dir} already exists", file=sys.stderr)
        sys.exit(1)

    # Create directory structure
    exp_dir.mkdir(parents=True)
    (exp_dir / "notebooks").mkdir()

    # Create pyproject.toml
    pyproject = f'''[project]
name = "{exp_dir_name}"
version = "0.1.0"
description = "{name}"
requires-python = ">=3.12"
dependencies = [
    "common",
    "numpy>=1.26",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.uv.sources]
common = {{ workspace = true }}
'''
    (exp_dir / "pyproject.toml").write_text(pyproject)

    # Create train.py
    train_py = f'''"""Training script for {name}."""

from common import ExperimentTracker, set_seed


def main():
    set_seed(42)
    tracker = ExperimentTracker("{exp_dir_name}")

    with tracker.run(run_name="initial"):
        # TODO: Implement training logic
        tracker.log_params({{"placeholder": True}})
        tracker.log_metrics({{"placeholder_metric": 0.0}})
        print("Training complete!")


if __name__ == "__main__":
    main()
'''
    (exp_dir / "train.py").write_text(train_py)

    # Create notebook
    notebook = f'''{{
 "cells": [
  {{
   "cell_type": "markdown",
   "metadata": {{}},
   "source": [
    "# {name}\\n",
    "\\n",
    "Exploratory notebook."
   ]
  }},
  {{
   "cell_type": "code",
   "execution_count": null,
   "metadata": {{}},
   "outputs": [],
   "source": [
    "from common import set_seed\\n",
    "\\n",
    "set_seed(42)"
   ]
  }}
 ],
 "metadata": {{
  "kernelspec": {{
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }},
  "language_info": {{
   "name": "python",
   "version": "3.12"
  }}
 }},
 "nbformat": 4,
 "nbformat_minor": 4
}}
'''
    (exp_dir / "notebooks" / "explore.ipynb").write_text(notebook)

    return exp_dir


def main():
    parser = argparse.ArgumentParser(description="Create a new experiment")
    parser.add_argument("name", help="Name of the experiment")
    parser.add_argument(
        "--number", "-n", type=int, help="Experiment number (auto-increments if not specified)"
    )
    args = parser.parse_args()

    exp_dir = create_experiment(args.name, args.number)
    print(f"Created experiment: {exp_dir}")
    print(f"\nNext steps:")
    print(f"  1. cd {exp_dir}")
    print(f"  2. Add dependencies to pyproject.toml")
    print(f"  3. Run: uv sync")


if __name__ == "__main__":
    main()
