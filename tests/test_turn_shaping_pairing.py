"""``env.per_turn_potential`` and ``ppo.turn_discounting`` are only correct together (review env-3).

The env pays the potential-based shaping delta per step or per game turn;
the learner discounts per step (MaskablePPO) or per game turn
(TurnDiscountedMaskablePPO). Config validation accepted either flag without
the other, which adds a policy-dependent shaping return.

The rule binds the trainers that read both settings. The feudal and
AlphaZero trainers read neither, so their configs are not held to it: a
config of theirs that sets either one is reported by their ignored-field
report instead (an unpaired config always sets one of the two away from
its default, false). The scripts that train one thing whatever a config's
``algorithm`` label says judge the rule for what they train.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import os
import re
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from reinforcetactics.rl.config import (
    TrainingConfig,
    apply_overrides,
    config_from_dict,
    load_config,
    save_config,
)
from reinforcetactics.rl.gym_env import DEFAULT_REWARD_CONFIG, POTENTIAL_REWARD_KEYS, StrategyGameEnv

REPO = Path(__file__).resolve().parents[1]
MAP = "maps/1v1/beginner.csv"
STAGE = {"name": "s1", "map_file": MAP, "opponent": "random", "max_timesteps": 10_000}
NO_POTENTIAL = dict.fromkeys(POTENTIAL_REWARD_KEYS, 0.0)
UNPAIRED = [
    pytest.param(True, False, id="per-turn-potential-only"),
    pytest.param(False, True, id="turn-discounting-only"),
]
# A curriculum config labelled for a trainer that reads neither setting, with one of them set.
MISLABELLED = {"algorithm": "feudal", "env": {"per_turn_potential": True}, "curriculum": {"stages": [STAGE]}}


def _cfg(per_turn_potential: bool, turn_discounting: bool, *, reward_config=None, stages=None, algorithm=None):
    data: dict = {
        "env": {"per_turn_potential": per_turn_potential, "reward_config": reward_config},
        "ppo": {"turn_discounting": turn_discounting},
    }
    if stages is not None:
        data["curriculum"] = {"stages": stages}
    if algorithm is not None:
        data["algorithm"] = algorithm
    return config_from_dict(data)


def _pairing(caught) -> list[str]:
    """The shaping/discount pairing messages among ``caught`` warnings."""
    return [str(w.message) for w in caught if "must be set together" in str(w.message)]


class TestPairingIsValidated:
    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_one_without_the_other_is_rejected(self, per_turn_potential, turn_discounting):
        with pytest.raises(ValueError, match="must be set together") as excinfo:
            _cfg(per_turn_potential, turn_discounting)
        message = str(excinfo.value)
        assert f"env.per_turn_potential={per_turn_potential}" in message
        assert f"ppo.turn_discounting={turn_discounting}" in message

    @pytest.mark.parametrize("both", [False, True])
    def test_the_pair_is_accepted(self, both):
        cfg = _cfg(both, both, stages=[STAGE])
        assert cfg.env.per_turn_potential is both and cfg.ppo.turn_discounting is both

    @pytest.mark.parametrize("algorithm", ["maskable_ppo", "ppo", "self_play", "mixed"])
    def test_every_algorithm_that_reads_both_settings_is_checked(self, algorithm):
        with pytest.raises(ValueError, match="must be set together"):
            _cfg(True, False, algorithm=algorithm)

    @pytest.mark.parametrize("algorithm", TrainingConfig.TURN_SHAPING_IGNORED_BY)
    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_a_trainer_that_reads_neither_is_not_held_to_it(self, algorithm, per_turn_potential, turn_discounting):
        """No error and no warning: the feudal and AlphaZero trainers forward neither flag.

        d13347a warned, as often as the config was validated; their ignored-field reports already
        name either flag (TestTrainersThatReadNeitherSetting), so the warning said nothing new.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = _cfg(per_turn_potential, turn_discounting, algorithm=algorithm)
            cfg.validate()
            copy = apply_overrides(cfg, {"seed": 7})
        assert cfg.algorithm == copy.algorithm == algorithm and copy.seed == 7

    def test_it_is_judged_for_the_trainer_named(self):
        """``check_turn_shaping_pairing(algorithm=...)``: what a script that trains one thing whatever the label asks."""
        cfg = config_from_dict(MISLABELLED)
        cfg.check_turn_shaping_pairing()  # the label's trainer reads neither setting
        with pytest.raises(ValueError, match=r"must be set together.*non-zero in: stage 's1'\)"):
            cfg.check_turn_shaping_pairing(algorithm="maskable_ppo")  # the curriculum runs the stages
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config, stage 's1'\)"):
            cfg.check_turn_shaping_pairing(algorithm="self_play")  # self-play runs env.reward_config too

    def test_validating_twice_gives_the_same_answer(self):
        cfg = _cfg(True, True)
        cfg.ppo.turn_discounting = False
        for _ in range(2):
            with pytest.raises(ValueError, match="must be set together"):
                cfg.validate()


def _trainer_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_pairing_test", REPO / "scripts" / "train" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_script(script: str, *argv: str) -> subprocess.CompletedProcess[str]:
    """``scripts/<script>`` in a process of its own, as a user runs it, with every warning shown."""
    env = {k: v for k, v in os.environ.items() if k not in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_WRAPPER_SYNC")}
    env.update(PYTHONPATH=str(REPO), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    return subprocess.run(
        [sys.executable, "-W", "always", str(REPO / "scripts" / script), *argv],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


class TestTrainersThatReadNeitherSetting:
    """train_feudal_rl.py and train_alphazero.py report an unpaired flag as a field they ignore (review cfgrun-5).

    They train one thing whatever ``algorithm`` says, yet the rule was
    decided on that label: a file without one was validated as
    ``maskable_ppo`` and ended in a ValueError traceback. The report is all
    they say about it: neither flag is a field they read, and an unpaired
    config sets one of the two away from its default.
    """

    FILES = [
        pytest.param({"env": {"per_turn_potential": True}}, "env.per_turn_potential", id="per-turn-potential-only"),
        pytest.param({"ppo": {"turn_discounting": True}}, "ppo.turn_discounting", id="turn-discounting-only"),
        pytest.param(
            {"algorithm": "feudal", "env": {"per_turn_potential": True}}, "env.per_turn_potential", id="feudal-label"
        ),
        pytest.param({"algorithm": "alphazero", "ppo": {"turn_discounting": True}}, "ppo.turn_discounting", id="az-label"),
    ]

    @pytest.mark.parametrize("script", ["train_feudal_rl", "train_alphazero"])
    @pytest.mark.parametrize(("data", "path"), FILES)
    def test_the_flag_is_reported_and_no_pairing_warning_is_given(self, tmp_path, capsys, script, data, path):
        """The report names the flag; nothing else speaks of the pairing (it was a warning ahead of the report).

        train_alphazero.py showed that warning twice (the file, then each copy validated with the flags and
        --set); now there is none to show, however often the config is validated or copied.
        """
        from reinforcetactics.rl.config import IgnoredConfigFieldWarning

        config = tmp_path / "unpaired.json"
        config.write_text(json.dumps(data), encoding="utf-8")
        module = _trainer_script(script)
        extra = ["--set", "alphazero.eval_interval=1"] if script == "train_alphazero" else []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            args = module.parse_args(["--config", str(config), "--seed", "3", *extra])
            module.apply_overrides(args._cfg, {"seed": 4})  # what a trainer does with the config it carries
        assert _pairing(caught) == []
        (report,) = [str(w.message) for w in caught if issubclass(w.category, IgnoredConfigFieldWarning)]
        assert report.startswith(f"{script}.py does not read") and f"\n  {path} = True" in report
        assert args._cfg.algorithm == module.CONSUMED_ALGORITHMS[0]
        capsys.readouterr()
        # --strict: the report is the usage error (exit 2, no traceback); it was an IgnoredConfigFieldError.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SystemExit) as stop:
                module.parse_args(["--config", str(config), "--strict"])
        assert stop.value.code == 2 and _pairing(caught) == []
        err = capsys.readouterr().err
        assert err.startswith(f"{module.build_parser().prog}: error: {config}: {script}.py does not read")
        assert f"\n  {path} = True" in err and "Traceback" not in err

    @pytest.mark.parametrize("script", ["train_feudal_rl", "train_alphazero"])
    def test_in_a_process_of_its_own_too(self, tmp_path, script):
        """What a user sees on stderr: the report, then the usage error; no pairing warning before either.

        A map file that does not exist stops the run after the report (before anything is written), so
        the report shows as the warning it is without --strict.
        """
        config = tmp_path / "unpaired.json"
        config.write_text(json.dumps({**MISLABELLED, "env": {"per_turn_potential": True, "map_file": "nope.csv"}}))
        prog = f"{script}.py"
        warned = _run_script(f"train/{prog}", "--config", str(config))
        assert warned.returncode == 2, warned.stderr
        assert "must be set together" not in warned.stderr
        assert f"IgnoredConfigFieldWarning: {prog} does not read" in warned.stderr
        assert "\n  env.per_turn_potential = True" in warned.stderr
        assert warned.stderr.splitlines()[-1].startswith(f"{prog}: error: env.map_file: map file not found: nope.csv")
        strict = _run_script(f"train/{prog}", "--config", str(config), "--strict")
        assert strict.returncode == 2, strict.stderr
        assert strict.stderr.startswith(f"{prog}: error: {config}: {prog} does not read"), strict.stderr
        assert "\n  env.per_turn_potential = True" in strict.stderr and "must be set together" not in strict.stderr


class TestTrainersThatReadBothSettingsWhateverTheLabel:
    """train_bootstrap.py, run_curriculum, build_bc_warmstart.py and train_self_play.py read both settings.

    Whatever ``algorithm`` a file carries: the rule was judged on the
    label, so an unpaired config labelled ``feudal`` or ``alphazero`` trained
    anyway (MaskablePPO, or self-play), with a warning that said the run was
    not affected.
    """

    @pytest.fixture(autouse=True)
    def _keep_signal_handlers(self):
        """train_bootstrap.main installs its own SIGTERM handler; the test process gets its own back."""
        saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        yield
        for sig, handler in saved.items():
            signal.signal(sig, handler)

    VIAS = [
        pytest.param({"algorithm": "feudal", "env": {"per_turn_potential": True}}, [], False, id="feudal-label"),
        pytest.param({"algorithm": "alphazero"}, ["--set", "env.per_turn_potential=true"], False, id="alphazero-label-set"),
        pytest.param({}, ["--set", "algorithm=feudal", "--set", "env.per_turn_potential=true"], False, id="set-label"),
        # A paired run's record, resumed with what makes it unpaired under another label: what
        # --set makes of a record that passes is judged like a new config.
        pytest.param(
            {}, ["--set", "algorithm=feudal", "--set", "env.per_turn_potential=true", "--force"], True, id="resume-set-label"
        ),
    ]

    @pytest.mark.parametrize(("data", "extra", "resume"), VIAS)
    def test_train_bootstrap_refuses_it_as_a_usage_error(self, tmp_path, capsys, data, extra, resume):
        """One stderr line, the usage error: the warning validate() gave for the label came first."""
        from reinforcetactics.rl import bootstrap

        config = tmp_path / "labelled.json"
        config.write_text(json.dumps({**data, "curriculum": {"stages": [STAGE]}}), encoding="utf-8")
        named = config
        argv = ["--config", str(config)]
        if resume:
            run = tmp_path / "run"
            bootstrap.write_run_record(bootstrap.resolve_config(load_config(config)), run)
            named, argv = run / "resolved_config.yaml", ["--resume", str(run)]
        module = _trainer_script("train_bootstrap")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SystemExit) as stop:
                module.main([*argv, "--check-only", "--device", "cpu", *extra])
        assert stop.value.code == 2
        err = capsys.readouterr().err
        assert err.startswith(f"train_bootstrap.py: error: {named}: ") and "must be set together" in err
        assert err.count("\n") == 1, err
        assert "non-zero in: stage 's1')" in err  # the stages the curriculum runs, not env.reward_config
        assert _pairing(caught) == []

    @staticmethod
    def _started_that_way(tmp_path: Path) -> tuple[Path, Path]:
        """A run directory whose record is :data:`MISLABELLED`, as an earlier version (d13347a) left it; and the config."""
        from reinforcetactics.rl import bootstrap

        config = tmp_path / "labelled.json"
        config.write_text(json.dumps(MISLABELLED), encoding="utf-8")
        run = tmp_path / "run"
        bootstrap.write_run_record(bootstrap.resolve_config(load_config(config)), run)
        return run, config

    def test_a_run_started_that_way_still_resumes_with_one_note(self, tmp_path, capsys):
        """d13347a trained such a config (with a warning), so its run resumes; the note says why.

        From its record, with a --set that leaves the pairing as recorded, and with --config naming the
        config it was started with: --resume-if-exists relaunches a seed of a group that way, and
        run_curriculum resumes the same run.
        """
        run, config = self._started_that_way(tmp_path)
        module = _trainer_script("train_bootstrap")
        commands = [
            ["--resume", str(run)],
            ["--resume", str(run), "--set", "seed=4", "--force"],
            ["--resume", str(run), "--config", str(config)],
        ]
        for argv in commands:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert module.main([*argv, "--check-only", "--device", "cpu"]) == 0
            out = capsys.readouterr().out
            assert _pairing(caught) == [] and out.count("must be set together") == 1, (argv, out)
            note = next(line for line in out.splitlines() if "must be set together" in line)
            assert note.startswith(f"  [warn] {run / 'resolved_config.yaml'}: ") and "non-zero in: stage 's1')" in note
            assert "started with algorithm 'feudal'" in note and "so it resumes" in note

    def test_a_real_resume_gets_the_note_once_from_run_curriculum(self, tmp_path, capsys, monkeypatch):
        """Not printed by the script as well: run_curriculum judges the resume again and logs it.

        A stand-in for the first stage's env stops the run once every check has passed.
        """
        from reinforcetactics.rl import bootstrap

        class PastTheChecks(Exception):
            pass

        def first_stage_env(stage, cfg):
            raise PastTheChecks

        run, _ = self._started_that_way(tmp_path)
        monkeypatch.setattr(bootstrap, "_default_train_env_factory", first_stage_env)
        monkeypatch.setenv("RT_LOG_FILES", "1")  # the run log, where the note is kept (tests/conftest.py turns it off)
        module = _trainer_script("train_bootstrap")
        with pytest.raises(PastTheChecks):
            module.main(["--resume", str(run), "--device", "cpu", "--no-gcs", "--skip-plots", "--skip-videos"])
        captured = capsys.readouterr()
        (log,) = (run / "logs").glob("train.*.log")
        assert "must be set together" not in captured.out
        notes = [line for line in log.read_text(encoding="utf-8").splitlines() if "must be set together" in line]
        assert len(notes) == 1 and " WARNING reinforcetactics.rl.bootstrap " in notes[0], notes

    def test_a_paired_labelled_config_still_passes(self, tmp_path, capsys):
        config = tmp_path / "labelled.json"
        config.write_text(json.dumps({"algorithm": "feudal", "curriculum": {"stages": [STAGE]}}), encoding="utf-8")
        assert _trainer_script("train_bootstrap").main(["--config", str(config), "--check-only", "--device", "cpu"]) == 0
        assert "Config OK" in capsys.readouterr().out

    def test_run_curriculum_refuses_a_fresh_run(self, tmp_path):
        from reinforcetactics.rl.bootstrap import run_curriculum

        def first_stage_env(stage, cfg):
            raise AssertionError("got past the checks")

        with pytest.raises(ValueError, match=r"must be set together.*non-zero in: stage 's1'\)"):
            run_curriculum(config_from_dict(MISLABELLED), tmp_path / "run", train_env_factory=first_stage_env)
        assert not (tmp_path / "run").exists()

    @pytest.mark.parametrize("force", [False, True])
    def test_run_curriculum_judges_a_resume_as_trained(self, tmp_path, caplog, force):
        """A run whose own record fails resumes with one logged note; a config that fails over a record that passes is refused.

        The check was made only for a fresh run, so a forced resume took the unpaired config over a paired
        run's record and trained it.
        """
        from reinforcetactics.rl.bootstrap import resolve_config, run_curriculum, write_run_record

        class PastTheChecks(Exception):
            pass

        def first_stage_env(stage, cfg):
            raise PastTheChecks

        run, config = self._started_that_way(tmp_path)
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.bootstrap"):
            with pytest.raises(PastTheChecks):
                run_curriculum(load_config(config), run, resume=True, force=force, train_env_factory=first_stage_env)
        notes = [r.getMessage() for r in caplog.records if "must be set together" in r.getMessage()]
        assert len(notes) == 1 and notes[0].startswith(f"{run / 'resolved_config.yaml'}: "), notes

        paired = tmp_path / "paired"
        write_run_record(resolve_config(config_from_dict({**MISLABELLED, "env": {}})), paired)
        record = (paired / "resolved_config.yaml").read_bytes()
        for target in (paired, tmp_path / "no_record"):  # (forced, a record that was lost: judged as new)
            with pytest.raises(ValueError, match=r"must be set together.*non-zero in: stage 's1'\)"):
                run_curriculum(load_config(config), target, resume=True, force=force, train_env_factory=first_stage_env)
        assert (paired / "resolved_config.yaml").read_bytes() == record and not (tmp_path / "no_record").exists()

    def test_the_bc_builder_refuses_it_in_one_line(self, tmp_path, capsys, monkeypatch):
        from reinforcetactics.rl import imitation

        config = tmp_path / "labelled.json"
        config.write_text(json.dumps({**MISLABELLED, "algorithm": "alphazero"}), encoding="utf-8")
        # A scenario file the builder accepts (it got as far as building the warm start without the
        # check): the refusal is the pairing's, in one line.
        scenario = {"name": "tiny", "map_file": MAP, "demonstrator": "medium", "opponent": "random", "n_episodes": 1}
        scenarios = tmp_path / "scenarios.json"
        scenarios.write_text(json.dumps({"scenarios": [scenario]}), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("build_bc_pairing_test", REPO / "scripts" / "build_bc_warmstart.py")
        assert spec is not None and spec.loader is not None
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)

        def no_build(*args, **kwargs):
            raise AssertionError("the warm start was built")

        monkeypatch.setattr(imitation, "build_bc_warmstart_for_config", no_build)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SystemExit) as stop:
                builder.main(["--curriculum-config", str(config), "--scenarios", str(scenarios)])
        assert stop.value.code == 2
        err = capsys.readouterr().err
        assert err.startswith(f"{builder.build_parser().prog}: error: {config}: ") and len(err.splitlines()) == 1, err
        assert "must be set together" in err and "non-zero in: stage 's1')" in err
        assert _pairing(caught) == []

    def test_train_self_play_refuses_it_as_a_usage_error(self, tmp_path, capsys):
        """One stderr line, the usage error (the label is in the ignored-field report, a warning of its own)."""
        config = tmp_path / "labelled.yaml"
        config.write_text(
            json.dumps({"algorithm": "alphazero", "env": {"per_turn_potential": True, "map_file": MAP}}), encoding="utf-8"
        )
        module = _trainer_script("train_self_play")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(SystemExit) as stop:
                module.parse_args(["--config", str(config)])
        assert stop.value.code == 2
        err = capsys.readouterr().err
        assert err.startswith(f"{module.build_parser().prog}: error: {config}: ") and "must be set together" in err
        assert err.count("\n") == 1, err
        assert _pairing(caught) == []

    @pytest.mark.parametrize("label", [{}, {"algorithm": "feudal"}], ids=["unlabelled", "labelled"])
    def test_train_self_play_names_the_file_only_when_the_file_parts_them(self, tmp_path, capsys, label):
        """A flag that parts the two is the flag's error, labelled file or not; a file that does is named."""
        module = _trainer_script("train_self_play")
        prefix = f"{module.build_parser().prog}: error: "
        config = tmp_path / "c.yaml"
        config.write_text(json.dumps({**label, "env": {"map_file": MAP}}), encoding="utf-8")
        with pytest.raises(SystemExit) as stop:
            module.parse_args(["--config", str(config), "--per-turn-potential"])
        assert stop.value.code == 2
        line = capsys.readouterr().err.splitlines()[-1]
        assert line.startswith(f"{prefix}env.per_turn_potential=True ") and "must be set together" in line, line
        config.write_text(json.dumps({**label, "env": {"map_file": MAP, "per_turn_potential": True}}), encoding="utf-8")
        with pytest.raises(SystemExit) as stop:
            module.parse_args(["--config", str(config)])
        assert stop.value.code == 2
        assert capsys.readouterr().err.splitlines()[-1].startswith(f"{prefix}{config}: env.per_turn_potential=True ")


class TestNoPotentialNoRule:
    """With every potential weight at 0 there is no shaping for the flags to disagree about."""

    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_all_weights_zero_is_exempt(self, per_turn_potential, turn_discounting):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _cfg(per_turn_potential, turn_discounting, reward_config=NO_POTENTIAL, stages=[STAGE])

    def test_an_empty_overlay_is_not_zero_potential(self):
        """The defaults carry non-zero weights, so "nothing set" still shapes."""
        assert any(DEFAULT_REWARD_CONFIG[key] != 0 for key in POTENTIAL_REWARD_KEYS)
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config"):
            _cfg(False, True, reward_config={})

    @pytest.mark.parametrize("key", POTENTIAL_REWARD_KEYS)
    def test_one_remaining_weight_is_enough(self, key):
        with pytest.raises(ValueError, match="must be set together"):
            _cfg(False, True, reward_config={**NO_POTENTIAL, key: -0.25})

    def test_a_stage_overlay_that_turns_shaping_back_on_is_named(self):
        stages = [STAGE, {**STAGE, "name": "s2", "reward_config": {"unit_diff": 0.3}}]
        with pytest.raises(ValueError, match=r"non-zero in: stage 's2'\)"):
            _cfg(True, False, reward_config=NO_POTENTIAL, stages=stages)

    @pytest.mark.parametrize(("per_turn_potential", "turn_discounting"), UNPAIRED)
    def test_with_stages_the_env_level_overlay_alone_is_not_counted(self, per_turn_potential, turn_discounting):
        """Every stage zeroes the weights: no curriculum env runs on env.reward_config alone (review cfgrun-5).

        The rule named ``env.reward_config`` (the defaults, non-zero) and
        rejected a curriculum in which nothing pays a potential.
        """
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}, {**STAGE, "name": "s2", "reward_config": NO_POTENTIAL}]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = _cfg(per_turn_potential, turn_discounting, stages=stages)
        assert [stage.name for stage in cfg.curriculum.stages] == ["s1", "s2"]

    def test_a_stage_that_runs_on_the_env_level_overlay_is_still_held_to_it(self):
        """The rule stays strict for what runs: a stage without an overlay of its own runs env.reward_config."""
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}, {**STAGE, "name": "s2"}]
        with pytest.raises(ValueError, match=r"non-zero in: stage 's2'\)"):
            _cfg(True, False, stages=stages)
        with pytest.raises(ValueError, match=r"non-zero in: stage 's1', stage 's2'\)"):
            _cfg(True, False, reward_config={"income_diff": 0.05}, stages=[STAGE, {**STAGE, "name": "s2"}])

    def test_without_stages_the_env_level_overlay_is_what_runs(self):
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config\)"):
            _cfg(True, False)

    @pytest.mark.parametrize("algorithm", ["ppo", "self_play", "mixed"])
    def test_a_trainer_that_ignores_the_stages_is_held_to_the_env_level_overlay(self, algorithm):
        """Only the curriculum runs the stages; train_self_play.py runs env.reward_config whatever stages a file has."""
        stages = [{**STAGE, "reward_config": NO_POTENTIAL}]
        with pytest.raises(ValueError, match=r"non-zero in: env\.reward_config\)"):
            _cfg(True, False, stages=stages, algorithm=algorithm)

    def test_the_curriculum_label_is_the_curriculum_runners(self):
        from reinforcetactics.rl import bootstrap

        assert TrainingConfig.CURRICULUM_ALGORITHMS == bootstrap.CONSUMED_ALGORITHMS

    def test_the_weight_list_is_what_the_potential_reads(self):
        """A potential term added to the env without its weight in POTENTIAL_REWARD_KEYS would escape the exemption."""
        source = inspect.getsource(StrategyGameEnv._compute_potential)
        assert set(re.findall(r'reward_config\["(\w+)"\]', source)) == set(POTENTIAL_REWARD_KEYS)

    def test_zero_weights_pay_no_shaping(self):
        env = StrategyGameEnv(map_file=MAP, opponent="bot", action_space_type="flat_discrete", reward_config=NO_POTENTIAL)
        rng = np.random.default_rng(0)
        env.reset(seed=0)
        for _ in range(60):
            _, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()[0]))))
            assert info["reward_breakdown"]["shaping_delta"] == 0.0
            if terminated or truncated:
                break


class TestExistingRecordsStillLoad:
    """Every shipped config is loaded by tests/test_shipped_configs.py; these are the run records."""

    @pytest.mark.parametrize("name", ["bootstrap.yaml", "bootstrap_phase_b.yaml"])
    def test_a_run_record_of_a_shipped_config_loads_back(self, tmp_path, name):
        """``resolved_config.yaml`` is a full dump, re-read by resume, evaluation and saved-policy loading."""
        cfg = load_config(Path("configs/ppo") / name)
        record = tmp_path / "resolved_config.yaml"
        save_config(cfg, record)
        loaded = load_config(record)
        assert loaded.env.per_turn_potential == cfg.env.per_turn_potential == cfg.ppo.turn_discounting
        assert loaded.to_dict() == cfg.to_dict()

    def test_a_record_written_before_either_field_existed_loads(self):
        cfg = config_from_dict({"env": {"map_file": MAP}, "ppo": {"gamma": 0.98}, "curriculum": {"stages": [STAGE]}})
        assert cfg.env.per_turn_potential is False and cfg.ppo.turn_discounting is False


class TestWhyThePairingMatters:
    """Potential-based shaping telescopes to ``-Phi(s0)`` only under the discounting it was paid for."""

    GAMMA = 0.99

    def _shaping_returns(self, per_turn_potential: bool) -> tuple[float, float, float]:
        """``(Phi(s0), return under per-step discounting, return under per-turn discounting)`` of one finished game."""
        env = StrategyGameEnv(
            map_file=MAP,
            opponent="bot",
            action_space_type="flat_discrete",
            max_steps=5000,
            max_turns=30,
            max_actions_per_turn=30,
            gamma=self.GAMMA,
            per_turn_potential=per_turn_potential,
        )
        rng = np.random.default_rng(3)
        env.reset(seed=3)
        phi0 = env._prev_potential
        per_step = per_turn = 0.0
        step_discount = turn_discount = 1.0
        while True:
            _, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()[0]))))
            delta = info["reward_breakdown"]["shaping_delta"]
            per_step += step_discount * delta
            per_turn += turn_discount * delta
            step_discount *= self.GAMMA
            if info["is_turn_end"]:
                turn_discount *= self.GAMMA
            if terminated or truncated:
                assert terminated  # Phi(terminal) = 0 is what makes the sum close
                return phi0, per_step, per_turn

    def test_matched_settings_telescope_and_mismatched_ones_do_not(self):
        phi0, per_step, per_turn = self._shaping_returns(per_turn_potential=False)
        assert per_step == pytest.approx(-phi0, abs=1e-6)
        assert abs(per_turn + phi0) > 1.0

        phi0, per_step, per_turn = self._shaping_returns(per_turn_potential=True)
        assert per_turn == pytest.approx(-phi0, abs=1e-6)
        assert abs(per_step + phi0) > 1.0
