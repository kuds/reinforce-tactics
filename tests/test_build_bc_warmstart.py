"""scripts/build_bc_warmstart.py builds the checkpoint its --curriculum-config can load.

The script used to rebuild the template env from its own flags, whose
defaults (beginner.csv, max_turns 75, the beginner scenario mix) belonged to
one archived config. Given only ``--curriculum-config
configs/ppo/skirmish_bc_selfplay.yaml`` it wrote a 6x6 checkpoint for an 8x8
curriculum, with exit code 0. It is now a front for
``imitation.build_bc_warmstart_for_config``, which takes the env from the
config's first stage and refuses scenarios recorded on another grid.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from reinforcetactics.rl import bootstrap, imitation
from reinforcetactics.rl.config import config_from_dict, load_config
from reinforcetactics.rl.imitation import (
    DemonstrationScenario,
    build_bc_warmstart_for_config,
    collect_demonstrations_multi,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")  # 6x6
SKIRMISH = str(REPO_ROOT / "maps" / "1v1" / "skirmish.csv")  # 8x8


def _load(relative: str, name: str, monkeypatch):
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch):
    return _load("scripts/build_bc_warmstart.py", "build_bc_warmstart_under_test", monkeypatch)


def _stage(name: str, map_file: str) -> dict:
    return {"name": name, "map_file": map_file, "opponent": "random", "max_timesteps": 1000}


def _config(tmp_path: Path, *stages: dict, **env) -> Path:
    data = {
        "seed": 1,
        "env": {"enabled_units": ["W", "M", "C", "A", "K"], "max_turns": 12, **env},
        "ppo": {"device": "cpu"},
        "curriculum": {"stages": list(stages)},
    }
    path = tmp_path / "curriculum.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _scenarios(tmp_path: Path, map_file: str) -> Path:
    scenario = {
        "name": "tiny",
        "map_file": map_file,
        # No enabled_units, as in the shipped scenario files: the curriculum's roster is recorded.
        "demonstrator": "medium",
        "opponent": "random",
        "n_episodes": 2,
        "max_turns": 4,
        "stochastic_tiebreak": True,
    }
    path = tmp_path / "scenarios.yaml"
    path.write_text(yaml.safe_dump({"scenarios": [scenario]}), encoding="utf-8")
    return path


def _argv(config: Path, scenarios: Path, output: Path) -> list[str]:
    return ["--curriculum-config", str(config), "--scenarios", str(scenarios), "--epochs", "1", "--output", str(output)]


def _usage_error(script, argv: list[str], capsys) -> str:
    """The message of the usage error ``argv`` ends in: exit 2, one ``build_bc_warmstart.py: error:`` line, no traceback.

    These were a ValueError / TypeError traceback (exit 1) or an ``Error:`` line with exit 1;
    train_bootstrap.py --build-bc reports the same checks as usage errors.
    """
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        script.main(argv)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    prefix = f"{script.build_parser().prog}: error: "
    assert err.startswith(prefix) and len(err.splitlines()) == 1 and "Traceback" not in err, err
    return err.removeprefix(prefix)


def _no_episode(monkeypatch) -> None:
    def no_episode(*args, **kwargs):
        raise AssertionError("an episode was played")

    monkeypatch.setattr(imitation, "collect_demonstrations", no_episode)


def _stage_spaces(config: Path):
    """The spaces of the env the curriculum trains its first stage on."""
    resolved = bootstrap.resolve_config(load_config(config))
    env = bootstrap.make_stage_env(resolved.curriculum.stages[0], resolved.env, seed=0)
    try:
        return env.observation_space, env.action_space
    finally:
        env.close()


@pytest.mark.parametrize(
    ("env", "stages", "scenario_map", "grid"),
    [
        # The shipped skirmish track's shape: multi_discrete on an 8x8 map.
        ({"action_space_type": "multi_discrete"}, [("skirmish", SKIRMISH)], SKIRMISH, (8, 8)),
        # A padded flat curriculum: 6x6 demonstrations fit the padding its stages resolve to.
        ({"action_space_type": "flat_discrete"}, [("beginner", BEGINNER), ("skirmish", SKIRMISH)], BEGINNER, (8, 8)),
    ],
    ids=["multi_discrete", "flat_discrete_padded"],
)
def test_the_checkpoint_has_the_spaces_of_the_configs_first_stage(script, tmp_path, env, stages, scenario_map, grid):
    from sb3_contrib import MaskablePPO

    config = _config(tmp_path, *(_stage(name, map_file) for name, map_file in stages), **env)
    output = tmp_path / "out" / "my_bc.zip"

    assert script.main(_argv(config, _scenarios(tmp_path, scenario_map), output)) == 0

    model = MaskablePPO.load(str(output), device="cpu")
    observation_space, action_space = _stage_spaces(config)
    assert model.observation_space == observation_space
    assert model.action_space == action_space
    assert model.observation_space["grid"].shape[:2] == grid
    # The checkpoint has the name asked for, written whole, and the build's arguments are recorded beside it.
    assert sorted(p.name for p in output.parent.iterdir()) == ["charts", "my_bc.zip"]
    recorded = json.loads((output.parent / "charts" / "bc" / "bc_training_stats.json").read_text(encoding="utf-8"))
    assert recorded["bc_config"]["curriculum_config"] == str(config)
    assert recorded["bc_config"]["n_epochs"] == 1 and len(recorded["epochs"]) == 1


def test_scenarios_on_another_grid_are_refused_before_any_episode(script, tmp_path, monkeypatch, capsys):
    """Exit 1 in one line, train_bootstrap.py --build-bc's code for scenarios the first stage's env cannot use."""
    config = _config(tmp_path, _stage("skirmish", SKIRMISH), action_space_type="multi_discrete")
    output = tmp_path / "out" / "bc.zip"
    scenarios = _scenarios(tmp_path, BEGINNER)
    _no_episode(monkeypatch)
    assert script.main(_argv(config, scenarios, output)) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"Error: {scenarios}: The scenarios yield 6x6 observations") and "built for a 8x8 grid" in err
    assert len(err.splitlines()) == 1 and not output.exists()


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ({"demonstrator": "mediumm"}, r"scenarios\[0\] \('tiny'\): demonstrator 'mediumm' is not a scripted bot"),
        ({"n_episodes": 0}, r"scenarios\[0\] \('tiny'\): n_episodes must be a positive integer, got 0"),
        ({"enabled_units": 5}, r": .*'int' object is not iterable"),  # a type the loader does not check
        ({"no_such_key": 1}, r"no_such_key"),
    ],
)
def test_a_scenario_value_no_episode_can_be_played_with_is_refused_before_any_episode(
    script, tmp_path, monkeypatch, capsys, keys, message
):
    """The builder reads the file through the loader train_bootstrap.py --build-bc checks (removal-verify-m1)."""
    config = _config(tmp_path, _stage("beginner", BEGINNER), action_space_type="multi_discrete")
    scenarios = _scenarios(tmp_path, BEGINNER)
    data = yaml.safe_load(scenarios.read_text(encoding="utf-8"))
    data["scenarios"][0].update(keys)
    scenarios.write_text(yaml.safe_dump(data), encoding="utf-8")
    output = tmp_path / "out" / "bc.zip"
    _no_episode(monkeypatch)
    error = _usage_error(script, _argv(config, scenarios, output), capsys)
    assert error.startswith(str(scenarios)) and re.search(message, error), error
    assert not output.exists()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- just\n- a list\n", "expected a mapping with a top-level 'scenarios' list"),
        ("scenarios: [unclosed\n", "while parsing"),
    ],
    ids=["not-a-mapping", "not-yaml"],
)
def test_a_scenario_file_that_does_not_load_is_a_usage_error(script, tmp_path, monkeypatch, capsys, text, message):
    config = _config(tmp_path, _stage("beginner", BEGINNER), action_space_type="multi_discrete")
    scenarios = tmp_path / "scenarios.yaml"
    scenarios.write_text(text, encoding="utf-8")
    _no_episode(monkeypatch)
    error = _usage_error(script, _argv(config, scenarios, tmp_path / "bc.zip"), capsys)
    assert str(scenarios) in error and message in error


def test_a_scenario_map_that_does_not_exist_is_a_usage_error(script, tmp_path, monkeypatch, capsys):
    """Exit 2 before any episode, as train_bootstrap.py --build-bc gives; it was an ``Error:`` line with exit 1."""
    config = _config(tmp_path, _stage("beginner", BEGINNER), action_space_type="multi_discrete")
    scenarios = _scenarios(tmp_path, "maps/1v1/no_such_map.csv")
    output = tmp_path / "out" / "bc.zip"
    _no_episode(monkeypatch)
    error = _usage_error(script, _argv(config, scenarios, output), capsys)
    assert error.startswith(f"{scenarios}: scenarios[0] ('tiny'): map file not found: maps/1v1/no_such_map.csv (looked in "), (
        error
    )
    assert not output.exists()


def test_a_stage_map_that_does_not_exist_is_the_curriculum_configs_error(script, tmp_path, monkeypatch, capsys):
    """The message named the scenario file: the config was first resolved while the scenarios were loaded."""
    config = _config(tmp_path, _stage("gone", str(tmp_path / "no_such_stage.csv")), action_space_type="multi_discrete")
    _no_episode(monkeypatch)
    error = _usage_error(script, _argv(config, _scenarios(tmp_path, BEGINNER), tmp_path / "bc.zip"), capsys)
    assert error.startswith(f"{config}: ") and "no_such_stage.csv" in error, error


def test_a_config_without_stages_is_refused(script, tmp_path, capsys):
    config = _config(tmp_path)
    error = _usage_error(script, _argv(config, _scenarios(tmp_path, SKIRMISH), tmp_path / "bc.zip"), capsys)
    assert error == f"{config}: has no curriculum stages; the template env is its first stage\n"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"ppo": {"gamma": 1.5}}, "ppo.gamma must be in [0, 1]"),
        ({"ppo": {"no_such_key": 1}}, "Unknown keys in section 'ppo'"),
        ({"ppo": {"policy": "MlpPolicy"}}, "cannot read the game's dict observation space"),  # train_bootstrap.py's preflight
    ],
    ids=["bad-value", "unknown-key", "unusable-policy"],
)
def test_a_curriculum_config_that_does_not_load_or_validate_is_a_usage_error(script, tmp_path, capsys, data, message):
    config = _config(tmp_path, _stage("skirmish", SKIRMISH))
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    for section, values in data.items():
        raw[section].update(values)
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    error = _usage_error(script, _argv(config, _scenarios(tmp_path, SKIRMISH), tmp_path / "bc.zip"), capsys)
    assert error.startswith(f"{config}: ") and message in error


@pytest.mark.parametrize("missing", ["--curriculum-config", "--scenarios"])
def test_a_missing_input_file_is_refused(script, tmp_path, capsys, missing):
    config = _config(tmp_path, _stage("skirmish", SKIRMISH))
    argv = _argv(config, _scenarios(tmp_path, SKIRMISH), tmp_path / "bc.zip")
    argv[argv.index(missing) + 1] = str(tmp_path / "absent.yaml")
    assert _usage_error(script, argv, capsys) == f"{missing} {tmp_path / 'absent.yaml'} does not exist\n"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--output", "bc.pt"], "--output must end in .zip, got bc.pt"),
        (["--epochs", "0"], "--epochs and --batch-size must be >= 1, got 0 and 128"),
        (["--learning-rate", "0"], "--learning-rate must be > 0, got 0.0"),
        (["--val-fraction", "1"], "--val-fraction must be in [0, 1), got 1.0"),
    ],
)
def test_an_argument_the_build_cannot_use_is_a_usage_error(script, tmp_path, capsys, extra, message):
    config = _config(tmp_path, _stage("skirmish", SKIRMISH))
    argv = [*_argv(config, _scenarios(tmp_path, SKIRMISH), tmp_path / "bc.zip"), *extra]
    assert _usage_error(script, argv, capsys) == message + "\n"


def test_a_failure_during_the_build_is_not_a_usage_error(script, tmp_path, monkeypatch):
    """Exit 1 with its traceback: only the checks made before the build are usage errors."""
    config = _config(tmp_path, _stage("beginner", BEGINNER), action_space_type="multi_discrete")

    def failing_build(*args, **kwargs):
        raise ValueError("the build failed")

    monkeypatch.setattr(imitation, "build_bc_warmstart_for_config", failing_build)
    with pytest.raises(ValueError, match="the build failed"):
        script.main(_argv(config, _scenarios(tmp_path, BEGINNER), tmp_path / "bc.zip"))


def test_the_config_and_the_scenarios_are_required(script):
    """Neither has a default: the two must describe the same grid, and no single pair fits every config."""
    for argv in ([], ["--curriculum-config", "c.yaml"], ["--scenarios", "s.yaml"]):
        with pytest.raises(SystemExit) as stop:
            script.build_parser().parse_args(argv)
        assert stop.value.code == 2


def test_the_template_env_cannot_be_overridden_from_the_command_line(script):
    """--map-file, --enabled-units and --max-turns are gone: they let the checkpoint differ from the config."""
    options = {option for action in script.build_parser()._actions for option in action.option_strings}
    assert not options & {"--map-file", "--enabled-units", "--max-turns"}


def test_end_turn_weight_takes_a_number_or_auto(script):
    def parse(*extra):
        return script.build_parser().parse_args(["--curriculum-config", "c", "--scenarios", "s", *extra]).end_turn_weight

    assert parse("--end-turn-weight", "auto") is None
    assert parse("--end-turn-weight", "2.5") == 2.5
    with pytest.raises(SystemExit):
        parse("--end-turn-weight", "heavy")


def test_the_bc_defaults_are_the_builders_and_train_bootstraps(script, monkeypatch):
    """One BC build, three ways to ask for it: a different default in one of them is a different checkpoint."""
    builder = {name: p.default for name, p in inspect.signature(build_bc_warmstart_for_config).parameters.items()}
    args = script.build_parser().parse_args(["--curriculum-config", "c", "--scenarios", "s"])
    train_bootstrap = _load("scripts/train/train_bootstrap.py", "train_bootstrap_bc_defaults", monkeypatch)
    bootstrap_args = train_bootstrap.build_parser().parse_args([])
    for parameter, flag in [
        ("n_epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("learning_rate", "learning_rate"),
        ("seed", "seed"),
        ("end_turn_weight", "end_turn_weight"),
    ]:
        assert getattr(args, flag) == builder[parameter], flag
        assert getattr(bootstrap_args, f"bc_{flag}") == builder[parameter], flag
    # train_bootstrap.py has no flag for the held-out share: it takes the builder's.
    assert args.val_fraction == builder["val_fraction"] == 0.1


@pytest.mark.parametrize(("val_fraction", "held_out"), [(None, True), ("0", False)])
def test_the_script_holds_episodes_out_and_records_what_it_measured(script, tmp_path, capsys, val_fraction, held_out):
    config = _config(tmp_path, _stage("beginner", BEGINNER), action_space_type="flat_discrete", agent_seat="random")
    output = tmp_path / "out" / "bc.zip"
    # Two episodes per seat: a seat's only episode is never held out.
    scenarios_path = _scenarios(tmp_path, BEGINNER)
    raw = yaml.safe_load(scenarios_path.read_text(encoding="utf-8"))
    raw["scenarios"][0]["n_episodes"] = 4
    scenarios_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    argv = _argv(config, scenarios_path, output)
    if val_fraction is not None:
        argv += ["--val-fraction", val_fraction]

    assert script.main(argv) == 0

    charts = output.parent / "charts" / "bc"
    recorded = json.loads((charts / "bc_training_stats.json").read_text(encoding="utf-8"))
    scenarios = json.loads((charts / "scenario_stats.json").read_text(encoding="utf-8"))
    assert recorded["bc_config"]["val_fraction"] == (0.1 if val_fraction is None else 0.0)
    # The names train_bootstrap.py --build-bc records its build under too (bc-4: imitation.bc_config_record).
    names = {"curriculum_config", "scenarios", "n_epochs", "batch_size", "learning_rate", "seed", "end_turn_weight"}
    assert set(recorded["bc_config"]) == set(scenarios["bc_config"]) == {*names, "val_fraction"}
    (epoch,) = recorded["epochs"]
    # Both seats of the random-seat curriculum are in the data whether or not any of it is held out.
    assert sorted(scenarios["dataset"]["rows_by_seat"]) == ["1", "2"]
    assert (scenarios["dataset"]["heldout_rows"] > 0) is held_out
    assert (epoch["val_loss"] is not None) is held_out
    printed = capsys.readouterr().out
    assert ("BC: held out" in printed) is held_out
    assert "uniq" in printed and "lost" in printed  # the per-scenario table, with the unique-game and lost-action columns


# ----------------------------------------------------------------------------- the library pieces the script relies on


def test_collect_demonstrations_multi_checks_the_expected_grid_before_playing(monkeypatch):
    def no_episode(*args, **kwargs):
        raise AssertionError("an episode was played")

    monkeypatch.setattr(imitation, "collect_demonstrations", no_episode)
    scenarios = [DemonstrationScenario(map_file=BEGINNER, n_episodes=1)]
    with pytest.raises(ValueError, match="yield 6x6 observations"):
        collect_demonstrations_multi(scenarios, expected_grid=(8, 8))
    with pytest.raises(ValueError, match="yield 8x8 observations .* built for a 10x12 grid"):
        collect_demonstrations_multi(scenarios, action_space_type="flat_discrete", pad_to_size=(8, 8), expected_grid=(10, 12))
    # A matching grid gets as far as playing.
    with pytest.raises(AssertionError, match="an episode was played"):
        collect_demonstrations_multi(scenarios, expected_grid=(6, 6))


def test_the_builder_names_the_checkpoint_and_points_the_config_at_it(tmp_path):
    cfg = config_from_dict(
        {
            "env": {"action_space_type": "multi_discrete", "enabled_units": ["W", "M"], "max_turns": 12},
            "ppo": {"device": "cpu"},
            "curriculum": {"stages": [_stage("beginner", BEGINNER)]},
        }
    )
    _model, dataset, stats, checkpoint = build_bc_warmstart_for_config(
        cfg, tmp_path / "run", scenarios_path=_scenarios(tmp_path, BEGINNER), n_epochs=1, checkpoint_name="named.zip"
    )
    assert checkpoint == tmp_path / "run" / "named.zip" and checkpoint.is_file()
    assert cfg.warm_start_path == str(checkpoint)
    assert len(dataset) > 0 and len(stats) == 1
    assert [p.name for p in (tmp_path / "run").iterdir()] == ["named.zip"]  # no .partial left behind
