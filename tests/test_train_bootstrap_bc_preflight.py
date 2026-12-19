"""scripts/train/train_bootstrap.py reads what the run reads before it trains, before anything is written.

Two findings from the BC review:

* bc-1: ``--build-bc`` first read ``--bc-scenarios`` inside the build, once the
  run directory and its record existed. Scenarios whose roster, fog setting or
  grid the first stage's env cannot use failed the run (and every
  ``--resume-if-exists`` relaunch) with a traceback, while ``--check-only``
  said "Config OK".
* bc-2: a ``warm_start_path`` that does not load into the network the config
  builds (another grid, action space or ``net_arch``) failed at
  ``set_parameters`` after the run directory was written, and passed
  ``--check-only``.

And bc-4: ``--build-bc --skip-plots`` dropped the BC statistics (held-out and
per-seat numbers, the sanity eval against the bot ladder) with the charts.

The curriculum is stubbed out; the BC build is real where a test says so.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from reinforcetactics.rl import bootstrap, imitation

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_bootstrap.py"
BEGINNER = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")  # 6x6
SKIRMISH = str(REPO_ROOT / "maps" / "1v1" / "skirmish.csv")  # 8x8
_COMMON = ["--device", "cpu", "--no-gcs", "--skip-plots", "--skip-videos", "--sanity-episodes", "0"]
BC_CONFIG_KEYS = {
    "curriculum_config",
    "scenarios",
    "n_epochs",
    "batch_size",
    "learning_rate",
    "seed",
    "end_turn_weight",
    "val_fraction",
}


@pytest.fixture(autouse=True)
def _one_torch_thread():
    import torch

    torch.set_num_threads(1)


@pytest.fixture
def train_bootstrap(monkeypatch):
    """The script as a module, its import-time side effects and SIGTERM handler contained."""
    monkeypatch.setenv("SDL_VIDEODRIVER", os.environ.get("SDL_VIDEODRIVER", "dummy"))
    monkeypatch.setenv("MPLBACKEND", os.environ.get("MPLBACKEND", "Agg"))
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("train_bootstrap_bc_preflight", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = signal.getsignal(signal.SIGTERM)  # main() installs a process-wide handler
    yield module
    signal.signal(signal.SIGTERM, original)


@pytest.fixture
def curriculum(train_bootstrap, monkeypatch) -> list[dict[str, Any]]:
    """run_curriculum replaced by a recorder, the upload by nothing."""
    calls: list[dict[str, Any]] = []

    def fake_run(cfg, output_dir, **kwargs):
        calls.append({"warm_start_path": cfg.warm_start_path, **kwargs})
        return {"history": [], "final_model_path": None}

    monkeypatch.setattr(bootstrap, "run_curriculum", fake_run)
    monkeypatch.setattr(train_bootstrap, "_maybe_upload", lambda output_dir, args: None)
    return calls


def _no_episode(*args, **kwargs):
    raise AssertionError("an episode was played")


def _config_data(action_space_type: str = "multi_discrete", map_file: str = BEGINNER, **ppo: Any) -> dict[str, Any]:
    return {
        "seed": 1,
        "env": {"n_envs": 1, "use_subprocess": False, "action_space_type": action_space_type, "max_turns": 12},
        "ppo": {"device": "cpu", "n_steps": 16, "batch_size": 16, **ppo},
        "curriculum": {"stages": [{"name": "s", "map_file": map_file, "opponent": "noop", "max_timesteps": 100}]},
    }


def _write(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _scenario_file(path: Path, map_file: str = BEGINNER, **keys: Any) -> Path:
    scenario = {
        "name": "tiny",
        "map_file": map_file,
        "demonstrator": "medium",
        "opponent": "random",
        "n_episodes": 2,
        "max_turns": 4,
        "stochastic_tiebreak": True,
        **keys,
    }
    return _write(path, {"scenarios": [scenario]})


def _listing(path: Path) -> list[str]:
    """Every path under ``path`` but the run lock (taken, and left, whenever an existing directory is read)."""
    return sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.name != ".train_bootstrap.lock")


def _refused(train_bootstrap, argv: list[str]) -> str:
    """main() ends with exit 1: SystemExit carrying the one-line message."""
    with pytest.raises(SystemExit) as excinfo:
        train_bootstrap.main(argv)
    code = excinfo.value.code
    assert isinstance(code, str), f"exit code {code!r}, not a message (exit 1)"
    assert len(code.splitlines()) == 1 and "Traceback" not in code
    return code


def _usage(train_bootstrap, argv: list[str], capsys) -> str:
    """main() ends with a usage error: exit 2 and one line on stderr."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as excinfo:
        train_bootstrap.main(argv)
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("train_bootstrap.py: error: ") and len(err.splitlines()) == 1
    return err


# ----------------------------------------------------------------------------- bc-1: the --bc-scenarios preflight


class TestBuildBcPreflight:
    def test_a_roster_the_flat_env_cannot_use_is_refused_before_any_output(
        self, train_bootstrap, curriculum, tmp_path, monkeypatch
    ):
        """The reviewer's repro: a flat config with every unit, and the ability-focused scenario file."""
        monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
        config = _write(tmp_path / "flat.yaml", _config_data("flat_discrete"))
        out = tmp_path / "run"
        scenarios = REPO_ROOT / "configs" / "imitation" / "bc_scenarios.yaml"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        for extra in (["--check-only"], [], ["--resume-if-exists"]):
            message = _refused(train_bootstrap, [*argv, *extra])
            assert message.startswith(f"--bc-scenarios {scenarios}: Scenario 'sorcerer_buffs' enables units")
        assert not out.exists() and curriculum == []

    def test_scenarios_on_another_grid_are_refused_before_any_output(self, train_bootstrap, curriculum, tmp_path, monkeypatch):
        """An 8x8 curriculum with 6x6 scenarios (the default file is 6x6)."""
        monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
        config = _write(tmp_path / "skirmish.yaml", _config_data(map_file=SKIRMISH))
        scenarios = _scenario_file(tmp_path / "beginner_scenarios.yaml")
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        for extra in (["--check-only"], []):
            assert "yield 6x6 observations" in _refused(train_bootstrap, [*argv, *extra])
        assert not out.exists() and curriculum == []
        # The same scenarios on the curriculum's grid check out.
        _scenario_file(scenarios, map_file=SKIRMISH)
        assert train_bootstrap.main([*argv, "--check-only"]) == 0
        assert not out.exists()

    def test_a_scenario_file_that_is_not_there_or_does_not_load_is_a_usage_error(
        self, train_bootstrap, curriculum, tmp_path, capsys
    ):
        config = _write(tmp_path / "c.yaml", _config_data())
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", *_COMMON]
        missing = tmp_path / "nope.yaml"
        for extra in (["--check-only"], []):
            err = _usage(train_bootstrap, [*argv, "--bc-scenarios", str(missing), *extra], capsys)
            assert f"--bc-scenarios {missing} does not exist" in err
        unknown = _scenario_file(tmp_path / "unknown.yaml", episodes=3)
        assert "has unknown keys: ['episodes']" in _usage(
            train_bootstrap, [*argv, "--bc-scenarios", str(unknown), "--check-only"], capsys
        )
        not_a_mapping = tmp_path / "list.yaml"
        not_a_mapping.write_text("- name: tiny\n", encoding="utf-8")
        err = _usage(train_bootstrap, [*argv, "--bc-scenarios", str(not_a_mapping), "--check-only"], capsys)
        assert str(not_a_mapping) in err and "expected a mapping" in err
        assert not out.exists() and curriculum == []

    @pytest.mark.parametrize(
        ("keys", "message"),
        [
            ({"demonstrator": "mediumm"}, "scenarios[0] ('tiny'): demonstrator 'mediumm' is not a scripted bot"),
            ({"opponent": "randomm"}, "scenarios[0] ('tiny'): opponent 'randomm' is not a scripted bot"),
            ({"n_episodes": 0}, "scenarios[0] ('tiny'): n_episodes must be a positive integer, got 0"),
            ({"n_episodes": "abc"}, "scenarios[0] ('tiny'): n_episodes must be a positive integer, got 'abc'"),
            ({"max_turns": "four"}, "scenarios[0] ('tiny'): max_turns must be a positive integer, got 'four'"),
            # A type the loader does not check, which the env check trips over.
            ({"enabled_units": 5}, "'int' object is not iterable"),
        ],
        ids=["demonstrator", "opponent", "no_episodes", "episodes_not_a_number", "max_turns_not_a_number", "wrong_type"],
    )
    def test_a_scenario_value_no_episode_can_be_played_with_is_a_usage_error(
        self, train_bootstrap, curriculum, tmp_path, monkeypatch, capsys, keys, message
    ):
        """removal-verify-m1: --check-only said "Config OK" (or ended in a TypeError traceback); the run then failed.

        The real run wrote the run directory, its record and the pending
        --build-bc marker first, and failed in the first episode (an unknown
        bot) or after all of them (no demonstrations).
        """
        monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
        config = _write(tmp_path / "c.yaml", _config_data())
        scenarios = _scenario_file(tmp_path / "bad.yaml", **keys)
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios), *_COMMON]
        for extra in (["--check-only"], [], ["--resume-if-exists"]):
            err = _usage(train_bootstrap, [*argv, *extra], capsys)
            assert f"{scenarios}: " in err and message in err
        assert not out.exists() and curriculum == []

    def test_a_relaunch_refuses_the_bad_file_and_rebuilds_once_it_is_fixed(
        self, train_bootstrap, curriculum, tmp_path, monkeypatch, capsys
    ):
        """A run stopped during its build: the launcher's --resume-if-exists --build-bc relaunch."""
        config = _write(tmp_path / "skirmish.yaml", _config_data(map_file=SKIRMISH))
        scenarios = _scenario_file(tmp_path / "scenarios.yaml", map_file=SKIRMISH)
        out = tmp_path / "benchmarks" / "bootstrap" / "run_s0"
        command = [
            "--config", str(config), "--output-dir", str(out), "--resume-if-exists", "--build-bc",
            "--bc-scenarios", str(scenarios), *_COMMON,
        ]  # fmt: skip
        builds: list[str] = []

        def preempted(cfg, output_dir, args):
            raise RuntimeError("preempted while building the BC warm start")

        monkeypatch.setattr(train_bootstrap, "_bc_build", preempted)
        with pytest.raises(RuntimeError, match="building the BC warm start"):
            train_bootstrap.main(command)
        assert (out / train_bootstrap.BC_PENDING_MARKER).exists()
        before = _listing(out)

        _scenario_file(scenarios, map_file=BEGINNER)  # edited by mistake, and relaunched
        for extra in (["--check-only"], []):
            assert "yield 6x6 observations" in _refused(train_bootstrap, [*command, *extra])
        assert _listing(out) == before and curriculum == []

        def build(cfg, output_dir, args):
            builds.append(args.bc_scenarios)
            checkpoint = Path(output_dir) / "bc_warmstart.zip"
            checkpoint.write_bytes(b"bc")
            cfg.warm_start_path = str(checkpoint)
            return None, None, None

        monkeypatch.setattr(train_bootstrap, "_bc_build", build)
        monkeypatch.setattr(train_bootstrap, "_bc_sanity_eval", lambda cfg, bc_model, charts_dir, bc_config: None)
        _scenario_file(scenarios, map_file=SKIRMISH)
        capsys.readouterr()
        assert train_bootstrap.main(command) == 0
        assert "stopped before its --build-bc warm start was built; building it again" in capsys.readouterr().out
        assert builds == [str(scenarios)] and len(curriculum) == 1


# ----------------------------------------------------------------------------- bc-2: the warm start the model loads


def _checkpoint(tmp_path: Path, data: dict[str, Any], name: str) -> Path:
    """A real checkpoint of the model ``data``'s first stage trains: the run's own build and save."""
    from reinforcetactics.rl.config import config_from_dict
    from reinforcetactics.rl.runtime import build_ppo

    cfg = bootstrap.resolve_config(config_from_dict(data))
    env = bootstrap.make_stage_env(cfg.curriculum.stages[0], cfg.env, seed=cfg.seed, gamma=cfg.ppo.gamma)
    try:
        model = build_ppo(cfg.ppo, env, seed=cfg.seed, device="cpu")
        path = tmp_path / name
        model.save(str(path))
    finally:
        env.close()
    return path


@pytest.fixture(scope="class")
def six_by_six(tmp_path_factory) -> Path:
    return _checkpoint(tmp_path_factory.mktemp("ckpt"), _config_data(), "beginner_multi.zip")


class TestWarmStartPreflight:
    @pytest.mark.parametrize(
        ("data", "detail"),
        [
            # Another grid: the checkpoint is a 6x6 one, the curriculum 8x8.
            (_config_data(map_file=SKIRMISH), "size mismatch"),
            # Another network on the same env.
            (_config_data(policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}}), "size mismatch"),
        ],
    )
    def test_a_warm_start_that_does_not_load_is_refused_before_any_output(
        self, train_bootstrap, curriculum, tmp_path, six_by_six, data, detail
    ):
        config = _write(tmp_path / "c.yaml", {**data, "warm_start_path": str(six_by_six)})
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), *_COMMON]
        for extra in (["--check-only"], [], ["--resume-if-exists"]):
            message = _refused(train_bootstrap, [*argv, *extra])
            assert message.startswith(f"{config}: warm_start_path '{six_by_six}' does not load into the network")
            assert "stage 's'" in message and detail in message
        assert not out.exists() and curriculum == []

    def test_a_warm_start_that_loads_checks_out_and_trains(self, train_bootstrap, curriculum, tmp_path, six_by_six):
        config = _write(tmp_path / "c.yaml", {**_config_data(), "warm_start_path": str(six_by_six)})
        out = tmp_path / "run"
        argv = ["--config", str(config), "--output-dir", str(out), *_COMMON]
        assert train_bootstrap.main([*argv, "--check-only"]) == 0
        assert not out.exists()
        assert train_bootstrap.main(argv) == 0
        assert [c["warm_start_path"] for c in curriculum] == [str(six_by_six)]

    def test_a_resume_loads_it_only_when_stage_1_starts_over(
        self, train_bootstrap, curriculum, tmp_path, six_by_six, monkeypatch
    ):
        """A resume continues from the run's checkpoint and never reads the warm start (review boot-v2)."""
        warm = tmp_path / "warm.zip"
        warm.write_bytes(six_by_six.read_bytes())
        config = _write(tmp_path / "c.yaml", {**_config_data(), "warm_start_path": str(warm)})
        out = tmp_path / "run"
        assert train_bootstrap.main(["--config", str(config), "--output-dir", str(out), *_COMMON]) == 0
        warm.write_bytes(b"not a checkpoint any more")
        plans: list[bootstrap._ResumePlan] = []

        def plan_resume(cfg, output_dir, *, force=False):
            return plans[-1]

        monkeypatch.setattr(bootstrap, "_plan_resume", plan_resume)
        resume = ["--resume", str(out), *_COMMON]

        continuing = bootstrap._ResumePlan(start_index=0, history=[], manifest=None)
        continuing.model_path = out / "s" / "latest.zip"
        plans.append(continuing)
        assert train_bootstrap.main([*resume, "--check-only"]) == 0

        plans.append(bootstrap._ResumePlan(start_index=0, history=[], manifest=None))  # no checkpoint yet
        before = _listing(out)
        for extra in (["--check-only"], []):
            message = _refused(train_bootstrap, [*resume, *extra])
            assert f"warm_start_path '{warm}' does not load into the network" in message
        assert _listing(out) == before and len(curriculum) == 1


# ----------------------------------------------------------------------------- bc-4: the BC statistics under --skip-plots


def _ladder_metrics(model, cfg, *, n_episodes, opponents, deterministic) -> dict[str, dict[str, Any]]:
    seat = {"wins": 0, "losses": 1, "draws": 0, "episodes": 1, "win_rate": 0.0}
    return {
        opp: {
            "win_rate": 0.0,
            "avg_reward": -1.0,
            "avg_length": 10.0,
            "avg_turns": 3.0,
            "wins": 0,
            "losses": 2,
            "draws": 0,
            "end_reasons": {"hq_capture": 2},
            "by_seat": {1: dict(seat), 2: dict(seat)},
        }
        for opp in opponents
    }


def test_build_bc_records_its_statistics_and_sanity_eval_without_plots(train_bootstrap, curriculum, tmp_path, monkeypatch):
    """The BC JSON is written whether or not the charts are; only the PNGs follow --skip-plots."""
    monkeypatch.setattr(imitation, "evaluate_bc_against_bot_ladder", _ladder_metrics)
    data = _config_data()
    data["env"]["agent_seat"] = "random"
    config = _write(tmp_path / "c.yaml", data)
    scenarios = _scenario_file(tmp_path / "scenarios.yaml", n_episodes=4)
    out = tmp_path / "run"
    argv = [
        "--config", str(config), "--output-dir", str(out), "--build-bc", "--bc-scenarios", str(scenarios),
        "--bc-epochs", "1", "--bc-batch-size", "16", *_COMMON,
    ]  # fmt: skip
    assert train_bootstrap.main(argv) == 0

    charts = out / "charts" / "bc"
    names = sorted(p.name for p in charts.iterdir())
    assert {"bc_training_stats.json", "scenario_stats.json", "bc_sanity_eval.json", "bc_sanity_eval_sampling.json"} <= set(
        names
    )
    assert not [n for n in names if n.endswith(".png")]
    training = json.loads((charts / "bc_training_stats.json").read_text(encoding="utf-8"))
    assert set(training["bc_config"]) == BC_CONFIG_KEYS
    assert training["bc_config"]["curriculum_config"] == str(config)
    assert training["bc_config"]["scenarios"] == str(scenarios) and training["bc_config"]["n_epochs"] == 1
    (epoch,) = training["epochs"]
    assert {"val_end_turn_recall", "val_end_turn_precision", "val_end_turn_predicted_share"} <= set(epoch)
    for name in ("bc_sanity_eval.json", "bc_sanity_eval_sampling.json"):
        sanity = json.loads((charts / name).read_text(encoding="utf-8"))
        assert sanity["bc_config"] == training["bc_config"]
        assert sorted(sanity["results"]) == ["advanced", "medium", "simple"]
    assert [c["warm_start_path"] for c in curriculum] == [str(out / "bc_warmstart.zip")]
