"""reinforcetactics/experiments stays importable without the training stack.

The analysis notebook imports ``run_summary`` on a Colab runtime with no
torch, and the launcher imports ``seed_runs`` before any trainer starts.
``reinforcetactics.rl`` pulls in torch and ``reinforcetactics.utils`` numpy
and pandas, so no experiments module may import either (``rl`` imports
``experiments``, never the reverse); ``yaml`` is imported only inside the
functions that read a YAML file.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO_ROOT / "reinforcetactics" / "experiments"
MODULES = sorted(p.stem for p in EXPERIMENTS.glob("*.py") if p.stem != "__init__")
FORBIDDEN = ("torch", "numpy", "pandas", "matplotlib", "yaml", "reinforcetactics.rl", "reinforcetactics.utils")
PROBE = """
import importlib, json, sys
importlib.import_module(sys.argv[1])
names = sys.argv[2:]
print(json.dumps([n for n in names if n in sys.modules or any(m.startswith(n + ".") for m in sys.modules)]))
"""


def test_the_new_modules_are_covered():
    covered = {"artifacts", "curriculum_fields", "run_state", "run_summary", "seed_runs", "stats", "retired_config"}
    assert covered <= set(MODULES)


@pytest.mark.parametrize("module", MODULES)
def test_import_pulls_in_no_training_stack(module):
    result = subprocess.run(
        [sys.executable, "-c", PROBE, f"reinforcetactics.experiments.{module}", *FORBIDDEN],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_the_probe_sees_a_forbidden_import():
    """The guard itself: a module that does import one of them is reported."""
    result = subprocess.run(
        [sys.executable, "-c", PROBE, "reinforcetactics.utils.run_config", *FORBIDDEN],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "reinforcetactics.utils" in json.loads(result.stdout.strip().splitlines()[-1])
