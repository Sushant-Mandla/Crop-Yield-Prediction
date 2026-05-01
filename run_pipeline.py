#!/usr/bin/env python
"""Run the full crop yield ML pipeline with one command."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full crop yield training pipeline end-to-end."
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue running remaining steps even if a step fails.",
    )
    return parser.parse_args()


def run_step(python_executable: str, script_path: Path) -> int:
    print("\n" + "=" * 80)
    print(f"Running: {script_path.name}")
    print("=" * 80)
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    completed = subprocess.run([python_executable, str(script_path)], check=False, env=env)
    return completed.returncode


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    pipeline_scripts = [
        "crop_analysis.py",
        "data_preprocessing.py",
        "visualizations.py",
        "train_models.py",
        "compare_models.py",
        "hyperparameter_tuning.py",
        "save_load_model.py",
    ]

    failed_steps: list[tuple[str, int]] = []

    for script_name in pipeline_scripts:
        script_path = project_root / script_name
        if not script_path.exists():
            print(f"ERROR: Missing script: {script_path}")
            failed_steps.append((script_name, 1))
            if not args.continue_on_error:
                break
            continue

        code = run_step(sys.executable, script_path)
        if code != 0:
            failed_steps.append((script_name, code))
            print(f"Step failed: {script_name} (exit code: {code})")
            if not args.continue_on_error:
                break

    print("\n" + "-" * 80)
    if failed_steps:
        print("Pipeline finished with failures:")
        for step_name, exit_code in failed_steps:
            print(f" - {step_name}: exit code {exit_code}")
        return 1

    print("Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
