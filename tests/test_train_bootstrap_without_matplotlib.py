"""train_bootstrap.py needs matplotlib only for the charts.

The README's base install (``pip install -e .``) could not run the trainer:
the script imported ``matplotlib.pyplot`` before anything else, whatever
--skip-plots or --check-only said, and matplotlib was only in the ``gui``
extra. It is a core dependency now (a default run writes charts), and the
import happens only when a run will plot, with a message that names
--skip-plots when it fails.
"""

import ast
import importlib.util
import signal
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_bootstrap.py"
MAP = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")
_CONFIG = {
    "env": {"n_envs": 1, "use_subprocess": False, "action_space_type": "flat_discrete"},
    "curriculum": {"stages": [{"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}]},
}
_COMMON = ["--device", "cpu", "--no-gcs", "--skip-videos", "--sanity-episodes", "0"]


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # the script setdefaults these two at import
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("train_bootstrap_without_matplotlib", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = signal.getsignal(signal.SIGTERM)  # main() installs a process-wide handler
    yield module
    signal.signal(signal.SIGTERM, original)


@pytest.fixture
def no_matplotlib(monkeypatch):
    """As on an installation without matplotlib: importing it (or the chart module) fails."""
    import reinforcetactics.rl as rl

    for name in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.delitem(sys.modules, "reinforcetactics.rl.viz", raising=False)
    monkeypatch.delattr(rl, "viz", raising=False)
    with pytest.raises(ImportError):
        import matplotlib.pyplot  # noqa: F401


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(_CONFIG), encoding="utf-8")
    return path


@pytest.fixture
def curriculum_calls(monkeypatch):
    import reinforcetactics.rl.bootstrap as bootstrap

    calls: list[Path] = []

    def fake_run(cfg, output_dir, **kwargs):
        calls.append(Path(output_dir))
        return {"history": [], "final_model_path": None}

    monkeypatch.setattr(bootstrap, "run_curriculum", fake_run)
    return calls


def test_check_only_runs_without_matplotlib(cli, no_matplotlib, config, tmp_path, capsys):
    assert cli.main(["--config", str(config), "--output-dir", str(tmp_path / "run"), "--check-only"]) == 0
    assert "Config OK" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()


def test_skip_plots_trains_without_matplotlib(cli, no_matplotlib, config, tmp_path, curriculum_calls):
    out = tmp_path / "run"
    assert cli.main(["--config", str(config), "--output-dir", str(out), "--skip-plots", *_COMMON]) == 0
    assert curriculum_calls == [out]
    assert sys.modules["matplotlib"] is None and "reinforcetactics.rl.viz" not in sys.modules


def test_a_run_that_plots_says_what_is_missing_before_it_trains(cli, no_matplotlib, config, tmp_path, curriculum_calls):
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--config", str(config), "--output-dir", str(out), *_COMMON])
    message = str(exit_info.value.code)
    assert "matplotlib" in message and "--skip-plots" in message
    assert curriculum_calls == [] and not out.exists()  # refused before anything was written or trained


def test_with_matplotlib_the_default_run_plots(cli, config, tmp_path, curriculum_calls, monkeypatch):
    plotted = []
    monkeypatch.setattr(cli, "_curriculum_plots", lambda result, cfg, charts_dir, plt: plotted.append(plt.__name__))
    assert cli.main(["--config", str(config), "--output-dir", str(tmp_path / "run"), *_COMMON]) == 0
    assert plotted == ["matplotlib.pyplot"]


def test_matplotlib_is_a_core_dependency():
    """A default run writes charts, so ``pip install -e .`` must bring matplotlib."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "matplotlib" in project["dependencies"]


def _top_level_imports(path: Path) -> set[str]:
    """Modules imported when ``path`` is imported: its module-level statements, ``if``/``try`` blocks included."""
    names: set[str] = set()
    package = list(path.relative_to(REPO_ROOT).with_suffix("").parts[:-1])
    pending = list(ast.parse(path.read_text(encoding="utf-8")).body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # ``from .viz import x`` in reinforcetactics/rl/ is reinforcetactics.rl.viz.
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody"):
                pending.extend(getattr(node, field, []))
            for handler in getattr(node, "handlers", []):
                pending.extend(handler.body)
    return names


def test_only_the_chart_module_imports_matplotlib_at_import_time():
    """--skip-plots works without matplotlib only while nothing on the training path imports it (or rl.viz) eagerly."""
    eager = []
    for path in sorted((REPO_ROOT / "reinforcetactics").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        for name in _top_level_imports(path):
            if rel != "reinforcetactics/rl/viz.py" and (name == "matplotlib" or name.startswith("matplotlib.")):
                eager.append(f"{rel} imports {name}")
            if name == "reinforcetactics.rl.viz" or name.startswith("reinforcetactics.rl.viz."):
                eager.append(f"{rel} imports {name}")
    assert not eager, eager
