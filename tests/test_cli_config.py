"""reinforcetactics.rl.cli_config: one path from a trainer's command line to its validated config.

The trainers each wrote this block themselves and stated their defaults
twice (argparse and the dataclasses). The two had drifted, so ``--config``
with a file that left a field out changed that setting.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pytest

from reinforcetactics.rl.cli_config import (
    ResolvedCli,
    add_config_arguments,
    check_cli_mapping,
    config_error_message,
    explicit_dests,
    file_sets,
    load_trainer_config,
    parse_set_items,
    resolve_cli_config,
    usage_error,
)
from reinforcetactics.rl.config import IgnoredConfigFieldWarning, TrainingConfig, apply_overrides

MAPPING = {
    "n_envs": "env.n_envs",
    "max_steps": "env.max_steps",
    "total_timesteps": "total_timesteps",
    "seed": "seed",
    "gamma": "ppo.gamma",
    "use_pool": "self_play.use_opponent_pool",
    "pool_size": "self_play.pool_size",
    "enabled_units": "env.enabled_units",
}
CONSUMED = frozenset(MAPPING.values()) - {"self_play.pool_size"}
BASE = {"total_timesteps": 5_000_000, "env.n_envs": 8}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_test.py")
    add_config_arguments(parser)
    parser.add_argument("--mode", default="plain", choices=["plain", "pooled"])
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--use-pool", action=argparse.BooleanOptionalAction)
    parser.add_argument("--pool-size", type=int)
    parser.add_argument("--enabled-units", type=str)
    parser.add_argument("--resume-from", default=None)
    return parser


def _resolve(argv, **kwargs) -> ResolvedCli:
    kwargs.setdefault("arg_to_config", MAPPING)
    kwargs.setdefault("entry_point", "train_test.py")
    kwargs.setdefault("consumed", CONSUMED)
    return resolve_cli_config(_parser(), argv, **kwargs)


def _file(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _usage_error(capsys, argv, **kwargs) -> str:
    """The message of the usage error ``argv`` ends in: exit 2, one ``train_test.py: error:`` report, no usage text."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        _resolve(argv, **kwargs)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("train_test.py: error: ") and err.endswith("\n"), err
    assert "usage:" not in err and "Traceback" not in err
    return err.removeprefix("train_test.py: error: ")


def _mapped(args: argparse.Namespace) -> dict:
    return {dest: getattr(args, dest) for dest in MAPPING}


# ----------------------------------------------------------------------------- one source of defaults


class TestDefaults:
    def test_without_a_config_the_defaults_are_the_dataclasses(self):
        resolved = _resolve([])
        defaults = TrainingConfig()
        assert resolved.args.n_envs == defaults.env.n_envs
        assert resolved.args.total_timesteps == defaults.total_timesteps
        assert resolved.args.gamma == defaults.ppo.gamma
        assert resolved.args.use_pool is defaults.self_play.use_opponent_pool
        assert resolved.config == defaults
        assert (resolved.config_path, resolved.raw, resolved.ignored) == (None, None, ())

    def test_an_empty_config_changes_nothing(self, tmp_path):
        """--config used to swap every argparse default for the dataclass one, even with an empty file."""
        for base in (None, BASE):
            bare = _resolve([], base_defaults=base)
            empty = _resolve(["--config", _file(tmp_path / "empty.json", {})], base_defaults=base)
            about_other_things = _resolve(
                ["--config", _file(tmp_path / "other.json", {"ppo": {"gamma": 0.9}})], base_defaults=base
            )
            assert _mapped(empty.args) == _mapped(bare.args)
            assert empty.config == bare.config
            assert {**_mapped(about_other_things.args), "gamma": bare.args.gamma} == _mapped(bare.args)

    def test_the_trainers_base_defaults_lie_over_the_dataclasses(self):
        resolved = _resolve([], base_defaults=BASE)
        assert (resolved.args.total_timesteps, resolved.args.n_envs) == (5_000_000, 8)
        assert (resolved.config.total_timesteps, resolved.config.env.n_envs) == (5_000_000, 8)
        assert resolved.args.max_steps == TrainingConfig().env.max_steps

    def test_the_file_wins_over_a_base_default_and_a_flag_over_the_file(self, tmp_path):
        config = _file(tmp_path / "c.json", {"total_timesteps": 1000, "env": {"max_steps": 77}})
        resolved = _resolve(["--config", config], base_defaults=BASE)
        assert (resolved.args.total_timesteps, resolved.args.n_envs, resolved.args.max_steps) == (1000, 8, 77)
        resolved = _resolve(["--config", config, "--total-timesteps", "2000", "--n-envs", "2"], base_defaults=BASE)
        assert (resolved.args.total_timesteps, resolved.args.n_envs, resolved.args.max_steps) == (2000, 2, 77)
        assert (resolved.config.total_timesteps, resolved.config.env.n_envs) == (2000, 2)
        # What the trainers read about the file (given(), file_sets()) is the file alone: no base default, no flag.
        assert resolved.raw == {"total_timesteps": 1000, "env": {"max_steps": 77}}

    def test_a_field_named_through_extends_counts_as_set_by_the_file(self, tmp_path):
        _file(tmp_path / "base.json", {"env": {"n_envs": 3}})
        child = _file(tmp_path / "child.json", {"extends": "base.json", "seed": 5})
        resolved = _resolve(["--config", child], base_defaults=BASE)
        assert (resolved.args.n_envs, resolved.args.seed, resolved.args.total_timesteps) == (3, 5, 5_000_000)

    def test_a_boolean_a_config_turned_on_can_be_turned_off(self, tmp_path):
        """A store_true flag could not: the shipped self-play config's pool was on for good."""
        config = _file(tmp_path / "c.json", {"self_play": {"use_opponent_pool": True}})
        assert _resolve(["--config", config]).args.use_pool is True
        resolved = _resolve(["--config", config, "--no-use-pool"])
        assert resolved.args.use_pool is False and resolved.config.self_play.use_opponent_pool is False

    def test_a_none_base_default_leaves_the_flag_unset(self, tmp_path):
        """For an option whose absence means something (AlphaZero's --seed: a fresh seed per game)."""
        base = {"seed": None}
        assert _resolve([], base_defaults=base).args.seed is None
        assert _resolve(["--config", _file(tmp_path / "e.json", {})], base_defaults=base).args.seed is None
        assert _resolve(["--config", _file(tmp_path / "s.json", {"seed": 0})], base_defaults=base).args.seed == 0
        assert _resolve(["--seed", "4"], base_defaults=base).args.seed == 4

    def test_extra_defaults_come_from_the_config(self, tmp_path):
        def pick_mode(cfg):
            return {"mode": "pooled"} if cfg.self_play.use_opponent_pool else {}

        config = _file(tmp_path / "c.json", {"self_play": {"use_opponent_pool": True}})
        assert _resolve([], extra_defaults=pick_mode).args.mode == "plain"
        assert _resolve(["--config", config], extra_defaults=pick_mode).args.mode == "pooled"
        assert _resolve(["--config", config, "--mode", "plain"], extra_defaults=pick_mode).args.mode == "plain"


# ----------------------------------------------------------------------------- validation


class TestValidation:
    def test_a_flag_the_config_would_reject_is_a_usage_error(self, capsys):
        """One line: the parser's usage text in front of it was dozens of lines about other flags."""
        assert _usage_error(capsys, ["--gamma", "1.5"]) == "ppo.gamma must be in [0, 1]\n"

    def test_usage_error_is_one_line_and_exit_2(self, capsys):
        with pytest.raises(SystemExit) as stop:
            usage_error(_parser(), "--thing is wrong")
        assert stop.value.code == 2
        assert capsys.readouterr() == ("", "train_test.py: error: --thing is wrong\n")

    def test_a_config_error_message_names_the_file_once(self, tmp_path):
        import yaml

        assert config_error_message("c.yaml", ValueError("bad value")) == "c.yaml: bad value"
        assert (
            config_error_message("c.yaml", FileNotFoundError("Config file not found: c.yaml"))
            == "Config file not found: c.yaml"
        )
        assert config_error_message("c.yaml", KeyError("Unknown config key: 'x'")) == "c.yaml: Unknown config key: 'x'"
        with pytest.raises(yaml.YAMLError) as parse_error:
            yaml.safe_load("a: [1\n")
        message = config_error_message("c.yaml", parse_error.value)
        assert message.startswith("c.yaml: ") and "\n" not in message and "  " not in message

    def test_mapped_arguments_take_the_validated_value(self):
        def as_list(value):
            return [u for u in value.split(",") if u] if isinstance(value, str) else value

        resolved = _resolve(["--enabled-units", "W,M"], convert={"enabled_units": as_list})
        assert resolved.args.enabled_units == ["W", "M"] == resolved.config.env.enabled_units

    def test_a_config_file_that_does_not_load_or_validate_is_a_usage_error(self, tmp_path, capsys):
        """It was the loader's exception, a traceback and exit 1, in train_self_play.py, feudal and AlphaZero."""
        bad = _file(tmp_path / "bad.json", {"env": {"no_such_field": 1}})
        message = _usage_error(capsys, ["--config", bad])
        assert message.startswith(f"{bad}: Unknown keys in section 'env'") and message.count("\n") == 1
        missing = str(tmp_path / "missing.json")
        assert _usage_error(capsys, ["--config", missing]) == f"Config file not found: {missing}\n"
        retired = _file(tmp_path / "retired.json", {"ppo": {"purchase_explore_eps": 0.1}})
        assert "ppo.purchase_explore_eps = 0.1: this option was removed" in _usage_error(capsys, ["--config", retired])
        listed = _file(tmp_path / "list.json", [1, 2])  # type: ignore[arg-type]
        assert "must contain a mapping at the top level" in _usage_error(capsys, ["--config", listed])
        broken = tmp_path / "broken.yaml"
        broken.write_text("env:\n  n_envs: [1\n", encoding="utf-8")
        message = _usage_error(capsys, ["--config", str(broken)])
        assert message.startswith(f"{broken}: ") and message.count("\n") == 1  # the YAML parser's report, on one line
        unknown_extension = tmp_path / "c.txt"
        unknown_extension.write_text("seed: 1\n", encoding="utf-8")
        assert "Unsupported config extension '.txt'" in _usage_error(capsys, ["--config", str(unknown_extension)])

    def test_a_bad_base_default_is_still_a_programming_error(self):
        """Without --config nothing the user wrote is wrong: the trainer's own defaults raise as they did."""
        with pytest.raises(ValueError, match="env.n_envs"):
            _resolve([], base_defaults={"env.n_envs": 0})

    def test_check_args_runs_before_the_config_checks(self, tmp_path, capsys):
        def check(parser, args):
            if args.mode == "pooled" and not args.use_pool:
                parser.error("--mode pooled needs --use-pool")

        config = _file(tmp_path / "c.json", {"self_play": {"pool_size": 3}})  # not read: an error under --strict
        with pytest.raises(SystemExit):
            _resolve(["--config", config, "--strict", "--mode", "pooled"], check_args=check)
        assert "--mode pooled needs --use-pool" in capsys.readouterr().err

    def test_a_parser_without_the_config_arguments_is_refused(self):
        with pytest.raises(ValueError, match="add_config_arguments"):
            resolve_cli_config(argparse.ArgumentParser(), [], arg_to_config={}, entry_point="x", consumed=())


# ----------------------------------------------------------------------------- fields the run does not read


class TestIgnoredFields:
    def test_a_field_the_run_does_not_read_is_reported(self, tmp_path, capsys):
        config = _file(tmp_path / "c.json", {"self_play": {"pool_size": 3}, "ppo": {"lr_schedule": "linear"}})
        with pytest.warns(IgnoredConfigFieldWarning, match="train_test.py does not read 2 field"):
            resolved = _resolve(["--config", config], hints={"ppo.lr_schedule": "the rate is constant here"})
        assert resolved.ignored == ("ppo.lr_schedule", "self_play.pool_size")
        # --strict: a usage error, not an IgnoredConfigFieldError traceback; the report names the file.
        message = _usage_error(
            capsys, ["--config", config, "--strict"], hints={"ppo.lr_schedule": "the rate is constant here"}
        )
        assert message.startswith(f"{config}: train_test.py does not read 2 field(s)")
        assert "\n  ppo.lr_schedule = 'linear'  (the rate is constant here)\n" in message
        assert message.endswith("Remove them from the config, or run without --strict to only warn.\n")

    def test_what_is_read_can_depend_on_the_parsed_arguments(self, tmp_path, capsys):
        config = _file(tmp_path / "c.json", {"algorithm": "self_play", "self_play": {"pool_size": 3}})
        kwargs = {
            "consumed": lambda a: CONSUMED | ({"self_play.pool_size"} if a.mode == "pooled" else set()),
            "entry_point": lambda a: f"train_test.py --mode {a.mode}",
            "algorithms": lambda a: ("self_play",),
        }
        assert _resolve(["--config", config, "--strict", "--mode", "pooled"], **kwargs).ignored == ()
        assert "train_test.py --mode plain does not read 1 field" in _usage_error(
            capsys, ["--config", config, "--strict"], **kwargs
        )

    def test_a_base_default_is_not_something_the_file_sets(self, tmp_path):
        """The check runs on the file alone: on the merged config, --strict would reject the trainer's own defaults."""
        base = {"self_play.pool_size": 5, "ppo.lr_schedule": "linear"}  # neither is in CONSUMED
        merged, file_cfg, _ = load_trainer_config(_file(tmp_path / "e.json", {}), base)
        assert merged.self_play.pool_size == 5 and file_cfg.self_play.pool_size == TrainingConfig().self_play.pool_size

        resolved = _resolve(["--config", _file(tmp_path / "c.json", {"seed": 1}), "--strict"], base_defaults=base)
        assert resolved.ignored == ()
        assert resolved.config.self_play.pool_size == 5 and resolved.config.ppo.lr_schedule == "linear"

    def test_no_config_no_report(self, recwarn):
        assert _resolve(["--strict"], base_defaults={"self_play.pool_size": 5}).ignored == ()
        assert not [w for w in recwarn if issubclass(w.category, IgnoredConfigFieldWarning)]


# ----------------------------------------------------------------------------- what the user chose


class TestExplicit:
    def test_every_spelling_of_a_flag_is_seen(self):
        parser = _parser()
        assert explicit_dests(parser, []) == frozenset()
        assert explicit_dests(parser, ["--gamma", "0.9"]) == {"gamma"}
        assert explicit_dests(parser, ["--gamma=0.9", "--no-use-pool"]) == {"gamma", "use_pool"}
        # An abbreviation, which scanning argv for "--gamma" missed.
        assert explicit_dests(parser, ["--gam", "0.9", "--total", "5"]) == {"gamma", "total_timesteps"}

    def test_a_flag_given_its_default_value_is_still_explicit(self):
        resolved = _resolve(["--gamma", str(TrainingConfig().ppo.gamma)])
        assert "gamma" in resolved.explicit and "seed" not in resolved.explicit

    def test_accumulating_and_parser_level_defaults(self):
        parser = _parser()
        parser.add_argument("--set", action="append", default=None)
        parser.add_argument("-v", action="count", default=0)
        parser.set_defaults(derived="x")
        assert explicit_dests(parser, []) == frozenset()
        assert explicit_dests(parser, ["--set", "a=1", "--set", "b=2", "-vv"]) == {"set", "v"}

    def test_given_covers_the_command_line_and_the_file(self, tmp_path):
        config = _file(tmp_path / "c.json", {"ppo": {"gamma": 0.9}})
        resolved = _resolve(["--config", config, "--n-envs", "2", "--resume-from", "c.zip"])
        assert resolved.given("gamma") and resolved.given("n_envs") and resolved.given("resume_from")
        assert not resolved.given("seed") and not resolved.given("mode")
        assert not _resolve([]).given("gamma")

    def test_file_sets(self):
        raw = {"seed": 0, "env": {"n_envs": None}, "ppo": None}
        assert file_sets(raw, "seed") and file_sets(raw, "env.n_envs")
        assert (
            not file_sets(raw, "env.max_steps") and not file_sets(raw, "ppo.gamma") and not file_sets(raw, "total_timesteps")
        )


# ----------------------------------------------------------------------------- the mapping's own rules


class TestMappingRules:
    def test_the_test_mapping_is_valid(self):
        check_cli_mapping(_parser(), MAPPING, BASE)

    def test_a_key_that_is_not_an_option(self):
        with pytest.raises(ValueError, match="'resume' is not an option of the parser"):
            check_cli_mapping(_parser(), {**MAPPING, "resume": "seed"})

    def test_a_value_that_is_not_a_config_field(self):
        """A typo used to be silent: the default was skipped and the flag never validated."""
        with pytest.raises(ValueError, match="'resume_from' maps to 'resume', which is not a config field"):
            check_cli_mapping(_parser(), {**MAPPING, "resume_from": "resume"})
        with pytest.raises(ValueError, match="base default 'env.n_env' is not a config field"):
            check_cli_mapping(_parser(), MAPPING, {"env.n_env": 8})

    def test_a_mapped_option_with_its_own_default(self):
        parser = _parser()
        parser.add_argument("--learning-rate", type=float, default=3e-4)
        parser.add_argument("--masking", action="store_true")
        mapping = {**MAPPING, "learning_rate": "ppo.learning_rate", "masking": "ppo.turn_discounting"}
        with pytest.raises(ValueError) as error:
            check_cli_mapping(parser, mapping)
        assert "--learning-rate declares default=0.0003" in str(error.value)
        assert "--masking declares default=False" in str(error.value) and "BooleanOptionalAction" in str(error.value)
        with pytest.raises(ValueError, match="--learning-rate declares default"):
            resolve_cli_config(parser, [], arg_to_config=mapping, entry_point="x", consumed=())


# ----------------------------------------------------------------------------- the trainer says what validates


class TestValidateAs:
    """A trainer that trains one thing whatever the file's label is validated as that trainer (review cfgrun-5).

    The shaping/discount pairing rule binds the trainers that read
    ``env.per_turn_potential`` and ``ppo.turn_discounting``. It was decided
    on the file's ``algorithm`` label, so a file without one (it reads as
    ``maskable_ppo``) was rejected by train_feudal_rl.py and
    train_alphazero.py, which only ignore both settings.
    """

    UNPAIRED = [
        pytest.param({"env": {"per_turn_potential": True}}, "env.per_turn_potential", id="per-turn-potential-only"),
        pytest.param({"ppo": {"turn_discounting": True}}, "ppo.turn_discounting", id="turn-discounting-only"),
    ]

    @pytest.mark.parametrize(("data", "path"), UNPAIRED)
    def test_an_unlabelled_file_is_reported_not_rejected(self, tmp_path, capsys, data, path):
        config = _file(tmp_path / "c.json", data)
        # Judged by its label, which is the default: maskable_ppo.
        assert "must be set together" in _usage_error(capsys, ["--config", config])
        with pytest.warns(IgnoredConfigFieldWarning, match=path):
            resolved = _resolve(["--config", config], validate_as="feudal")
        assert resolved.ignored == (path,) and resolved.config.algorithm == "feudal"
        # The report alone: a pairing warning came ahead of it (written to stderr wherever pytest does not
        # capture warnings).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            message = _usage_error(capsys, ["--config", config, "--strict"], validate_as="feudal")
        assert f"\n  {path} = True" in message
        assert not [w for w in caught if "must be set together" in str(w.message)]

    def test_the_file_alone_keeps_the_label_its_author_wrote(self, tmp_path):
        config = _file(tmp_path / "c.json", {"algorithm": "self_play", "env": {"per_turn_potential": True}})
        with pytest.warns(IgnoredConfigFieldWarning, match="algorithm = 'self_play'"):
            resolved = _resolve(["--config", config], validate_as="alphazero", algorithms=("alphazero",))
        # The report above named the label from the file alone; the run carries its own.
        assert resolved.ignored == ("algorithm", "env.per_turn_potential")
        assert resolved.config.algorithm == "alphazero"

    def test_an_unknown_label_in_the_file_is_still_an_error(self, tmp_path, capsys):
        config = _file(tmp_path / "c.json", {"algorithm": "bogus"})
        assert "Unknown algorithm 'bogus'" in _usage_error(capsys, ["--config", config], validate_as="feudal")

    def test_the_label_applies_without_a_file_and_under_base_defaults(self, tmp_path):
        assert _resolve([], validate_as="feudal").config.algorithm == "feudal"
        assert _resolve([]).config.algorithm == TrainingConfig().algorithm
        config, file_config, raw = load_trainer_config(None, BASE, validate_as="alphazero")
        assert (config.algorithm, config.env.n_envs, file_config, raw) == ("alphazero", 8, None, None)
        config, file_config, _ = load_trainer_config(_file(tmp_path / "c.json", {"seed": 3}), BASE, validate_as="alphazero")
        assert (config.algorithm, config.env.n_envs, config.seed) == ("alphazero", 8, 3)
        assert file_config is not None and file_config.algorithm == TrainingConfig().algorithm

    def test_a_trainer_that_reads_the_pair_is_still_held_to_it(self, tmp_path, capsys):
        config = _file(tmp_path / "c.json", {"algorithm": "feudal", "env": {"per_turn_potential": True}})
        assert "must be set together" in _usage_error(capsys, ["--config", config], validate_as="self_play")

    @pytest.mark.parametrize(("data", "path"), UNPAIRED)
    def test_the_report_is_all_that_is_said_about_the_pairing(self, tmp_path, data, path):
        """The file is validated, then copies of it with the base defaults and with the flags.

        None of them speaks of the pairing (d13347a warned for each): the trainer reads neither
        setting, and the ignored-field report names the one the file sets.
        """
        config = _file(tmp_path / "c.json", data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = _resolve(["--config", config, "--n-envs", "2"], validate_as="alphazero", base_defaults=BASE)
        assert not [w for w in caught if "must be set together" in str(w.message)]
        (report,) = [str(w.message) for w in caught if issubclass(w.category, IgnoredConfigFieldWarning)]
        assert f"\n  {path} = True" in report and resolved.ignored == (path,)


# ----------------------------------------------------------------------------- --set


class TestParseSetItems:
    def test_values_are_yaml_and_null_is_the_unset_marker(self):
        overrides = parse_set_items(
            ["env.max_turns=null", "seed=7", "ppo.gamma=0.9", "env.enabled_units=[W, M]", " env.map_file = a.csv"]
        )
        assert overrides == {
            "env.max_turns": "null",
            "seed": 7,
            "ppo.gamma": 0.9,
            "env.enabled_units": ["W", "M"],
            "env.map_file": "a.csv",
        }
        cfg = apply_overrides(apply_overrides(TrainingConfig(), {"env.max_turns": 30}), overrides)
        assert cfg.env.max_turns is None and cfg.seed == 7 and cfg.env.enabled_units == ["W", "M"]

    def test_an_empty_value_unsets_too(self):
        assert parse_set_items(["env.max_turns=", "env.max_turns=~"]) == {"env.max_turns": "null"}

    def test_nothing_given(self):
        assert parse_set_items(None) == {} and parse_set_items([]) == {}

    @pytest.mark.parametrize("item", ["seed", "=5", "  =5"])
    def test_an_item_without_a_key_or_a_value_is_refused(self, item):
        with pytest.raises(ValueError, match="--set expects KEY=VALUE"):
            parse_set_items([item])

    def test_a_value_that_is_not_yaml_is_a_value_error_with_one_message(self):
        """It was the YAMLError, which train_bootstrap.py, train_alphazero.py and run_seeds.py each worded."""
        with pytest.raises(ValueError) as refused:
            parse_set_items(["env.enabled_units=[W,"])
        message = str(refused.value)
        assert message.startswith("--set: a value is not YAML (") and message.endswith(")") and "\n" not in message
