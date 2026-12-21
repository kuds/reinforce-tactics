"""``flat_discrete`` is the library's default action space (review env-6, ranked next step 5).

Early in training 55.6% of MaskablePPO steps were invalid on ``multi_discrete``
against 0% on ``flat_discrete``, yet a bare ``StrategyGameEnv``, a config that
left ``env.action_space_type`` out and the BC recorders all defaulted to
``multi_discrete``. These tests pin the new default where it is chosen, the
flat table version a bare env or config gets, and the places that must not
follow it: the feudal trainer (its worker emits 6-vector actions), a run
recorded under the old default, and a legacy training YAML that names no space.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import signal
import sys
import warnings
from pathlib import Path

import pytest
import yaml
from gymnasium import spaces
from sb3_contrib import MaskablePPO

from reinforcetactics.rl import imitation
from reinforcetactics.rl.bootstrap import (
    ResumeError,
    load_recorded_config,
    make_stage_env,
    resolve_config,
    run_curriculum,
    write_run_record,
)
from reinforcetactics.rl.checkpoint_eval import evaluate_checkpoint
from reinforcetactics.rl.config import EnvConfig, IgnoredConfigFieldWarning, TrainingConfig, load_config
from reinforcetactics.rl.gym_env import FLAT_ACTION_VERSION_LATEST, StrategyGameEnv, flat_action_version_of
from reinforcetactics.rl.masking import make_maskable_env

REPO = Path(__file__).resolve().parents[1]
MAP = "maps/1v1/beginner.csv"
_COMMON = ["--device", "cpu", "--no-gcs", "--skip-plots", "--skip-videos", "--sanity-episodes", "0"]


def _load_script(name: str, relative: str, monkeypatch):
    """Import a script as a module without leaking its import-time side effects (env vars, ``sys.path``)."""
    monkeypatch.setenv("SDL_VIDEODRIVER", os.environ.get("SDL_VIDEODRIVER", "dummy"))
    monkeypatch.setenv("MPLBACKEND", os.environ.get("MPLBACKEND", "Agg"))
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config_file(raw: dict, path: Path, stage: dict) -> TrainingConfig:
    """Write ``raw`` with a one-stage curriculum to ``path`` and load it."""
    path.write_text(yaml.safe_dump({**raw, "curriculum": {"stages": [stage]}}), encoding="utf-8")
    return load_config(path)


class TestTheDefault:
    def test_the_config_and_the_env_default_to_flat_discrete(self):
        assert EnvConfig().action_space_type == "flat_discrete"
        assert TrainingConfig().env.action_space_type == "flat_discrete"
        assert inspect.signature(StrategyGameEnv).parameters["action_space_type"].default == "flat_discrete"

    def test_a_bare_env_has_a_discrete_space_stamped_with_the_latest_table(self):
        env = StrategyGameEnv()
        try:
            assert env.action_space_type == "flat_discrete"
            assert isinstance(env.action_space, spaces.Discrete) and env.action_space.n == EnvConfig().max_flat_actions
            assert env.flat_action_version == FLAT_ACTION_VERSION_LATEST
            assert flat_action_version_of(env.action_space) == FLAT_ACTION_VERSION_LATEST
        finally:
            env.close()

    def test_a_default_config_builds_the_latest_table_directly_and_through_a_factory(self):
        """An unresolved ``flat_action_version`` (null) selects the latest table; the env itself used to refuse None."""
        kwargs = EnvConfig(map_file=MAP).to_env_kwargs(gamma=0.99)
        assert kwargs["action_space_type"] == "flat_discrete" and kwargs["flat_action_version"] is None
        direct = StrategyGameEnv(**kwargs)
        built = make_maskable_env(seed=0, **kwargs)
        try:
            assert direct.flat_action_version == built.unwrapped.flat_action_version == FLAT_ACTION_VERSION_LATEST
            assert isinstance(direct.action_space, spaces.Discrete) and isinstance(built.action_space, spaces.Discrete)
        finally:
            direct.close()
            built.close()

    def test_multi_discrete_is_still_one_argument_away(self):
        env = StrategyGameEnv(map_file=MAP, action_space_type="multi_discrete")
        try:
            assert isinstance(env.action_space, spaces.MultiDiscrete)
        finally:
            env.close()


class TestBehaviourCloning:
    def test_the_recorders_default_to_the_envs_space(self):
        for function in (imitation.record_episode, imitation.collect_demonstrations, imitation.collect_demonstrations_multi):
            assert inspect.signature(function).parameters["action_space_type"].default == "flat_discrete", function.__name__

    def test_demonstrations_recorded_with_the_defaults_fit_a_default_env(self):
        dataset = imitation.collect_demonstrations(
            n_episodes=1, demonstrator="simple", opponent="noop", map_file=MAP, max_turns=3, seed=0
        )
        env = StrategyGameEnv(map_file=MAP)
        try:
            assert dataset.action_space_type == "flat_discrete" and dataset.actions.ndim == 1
            assert tuple(dataset.dim_sizes) == (env.action_space.n,)
        finally:
            env.close()


class TestFeudalStaysMultiDiscrete:
    @pytest.fixture
    def feudal(self, monkeypatch):
        return _load_script("train_feudal_rl_flat_default", "scripts/train/train_feudal_rl.py", monkeypatch)

    def test_a_run_without_a_config_trains_multi_discrete(self, feudal):
        args = feudal.parse_args([])
        assert args._cfg.env.action_space_type == "multi_discrete"
        assert feudal.build_env_kwargs(args)["action_space_type"] == "multi_discrete"

    def test_a_config_that_names_no_space_still_trains_multi_discrete(self, feudal, tmp_path):
        config = tmp_path / "seed_only.yaml"
        config.write_text("seed: 3\n")
        args = feudal.parse_args(["--config", str(config), "--strict"])
        assert args._cfg.env.action_space_type == "multi_discrete"

    def test_the_shipped_config_states_multi_discrete_and_passes_strict(self, feudal):
        path = REPO / "configs" / "feudal" / "feudal_rl.yaml"
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["env"]["action_space_type"] == "multi_discrete"
        with warnings.catch_warnings():
            warnings.simplefilter("error", IgnoredConfigFieldWarning)
            args = feudal.parse_args(["--config", str(path), "--strict"])
        assert args._cfg.env.action_space_type == "multi_discrete"
        assert args._ignored_config_fields == ()


class TestARunRecordedUnderTheOldDefault:
    @pytest.fixture
    def bootstrap_main(self, monkeypatch):
        """train_bootstrap.main with run_curriculum replaced by a recorder."""
        import reinforcetactics.rl.bootstrap as bootstrap

        module = _load_script("train_bootstrap_flat_default", "scripts/train/train_bootstrap.py", monkeypatch)
        calls: list[dict] = []

        def fake_run(cfg, output_dir, **kwargs):
            calls.append({"cfg": cfg, **kwargs})
            return {"history": [], "final_model_path": None}

        monkeypatch.setattr(bootstrap, "run_curriculum", fake_run)
        monkeypatch.setattr(module, "_maybe_upload", lambda output_dir, args: None)
        handler = signal.getsignal(signal.SIGTERM)
        yield module.main, calls
        signal.signal(signal.SIGTERM, handler)

    def test_a_resume_keeps_the_recorded_space_and_a_config_without_it_is_refused(self, bootstrap_main, tmp_path):
        main, calls = bootstrap_main
        config = tmp_path / "no_space.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "env": {"n_envs": 1, "use_subprocess": False},
                    "curriculum": {"stages": [{"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}]},
                }
            ),
            encoding="utf-8",
        )
        run = tmp_path / "run"
        launch = ["--config", str(config), "--output-dir", str(run), "--resume-if-exists", *_COMMON]
        old_default = ["--set", "env.action_space_type=multi_discrete"]

        # Started when multi_discrete was the default: the record states it, as every record does.
        assert main([*launch, *old_default]) == 0
        recorded = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
        assert recorded["env"]["action_space_type"] == "multi_discrete"

        # Resumed from its own record, it keeps that space.
        assert main(["--resume", str(run), *_COMMON]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].env.action_space_type == "multi_discrete"

        # The launch command repeated with the config that names no space (now flat_discrete): refused
        # before anything runs or is written, naming the field and the line to add, also under
        # --check-only and --force. The action space is one of the fields no resume can change
        # (RESUME_FIXED_PATHS): a forced resume used to rewrite the record to flat_discrete and then fail
        # to load the multi_discrete checkpoint, after which a plain --resume failed too.
        n = len(calls)
        record = (run / "resolved_config.yaml").read_bytes()
        for extra in ([], ["--check-only"], ["--force"]):
            with pytest.raises(SystemExit) as excinfo:
                main([*launch, *extra])
            message = str(excinfo.value.code)
            assert "differs from the run's at env.action_space_type, which a resume cannot change even with --force" in message
            assert "State `env.action_space_type: multi_discrete` in the config" in message
        assert len(calls) == n
        assert (run / "resolved_config.yaml").read_bytes() == record
        assert not list(run.glob("resolved_config.before_resume_*"))

        # run_curriculum makes the same check, forced or not, before it builds anything.
        for force in (False, True):
            with pytest.raises(ResumeError, match=r"at env\.action_space_type, which a resume cannot change") as raised:
                run_curriculum(load_config(config), run, resume=True, force=force)
            assert "State `env.action_space_type: multi_discrete` in the config" in str(raised.value)
        assert (run / "resolved_config.yaml").read_bytes() == record

        # Stating the run's space continues it.
        assert main([*launch, *old_default]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].env.action_space_type == "multi_discrete"

    @staticmethod
    def _interrupted_multi_discrete_run(tmp_path: Path) -> tuple[Path, Path, Path]:
        """A run started under the old default, killed in its stage: ``(run, config without the field, config stating it)``.

        Its ``s/latest.zip`` is a multi_discrete checkpoint the manifest names, so a resume continues from it.
        """
        stage = {"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}
        env = {"n_envs": 1, "use_subprocess": False}
        no_space, stated = tmp_path / "no_space.yaml", tmp_path / "stated.yaml"
        _config_file({"env": env}, no_space, stage)
        old = _config_file({"env": {**env, "action_space_type": "multi_discrete"}}, stated, stage)
        run = tmp_path / "run"
        (run / "s").mkdir(parents=True)
        vec = make_stage_env(old.curriculum.stages[0], old.env, seed=0, gamma=old.ppo.gamma)
        try:
            model = MaskablePPO("MultiInputPolicy", vec, n_steps=2, batch_size=2, seed=1, policy_kwargs={"net_arch": [8]})
            model.save(run / "s" / "latest.zip")
        finally:
            vec.close()
        current = {"stage": "s", "attempt": 0, "latest_timesteps": 0, "attempt_start_timesteps": 0}
        (run / "run_manifest.json").write_text(json.dumps({"current": current, "completed": []}), encoding="utf-8")
        return run, no_space, stated

    def test_a_run_whose_record_was_lost_is_checked_against_its_checkpoint(self, bootstrap_main, tmp_path):
        """``--resume RUN --config <its config> --force``, the documented way back for a lost record.

        With a config that leaves the field out it wrote a flat_discrete record and then failed to load the
        multi_discrete checkpoint (a traceback), after which a plain --resume failed the same way and the
        right config was refused as differing from that record. Now it is refused before anything is
        written, naming the checkpoint's space, and the config that states it continues the run.
        """
        main, calls = bootstrap_main
        run, no_space, stated = self._interrupted_multi_discrete_run(tmp_path)
        for extra in (["--check-only"], []):
            with pytest.raises(SystemExit) as excinfo:
                main(["--resume", str(run), "--config", str(no_space), "--force", *_COMMON, *extra])
            message = str(excinfo.value.code)
            assert f"{run / 's' / 'latest.zip'} is a multi_discrete checkpoint and this config trains flat_discrete" in message
            assert "State `env.action_space_type: multi_discrete` in the config" in message
        assert calls == [] and not (run / "resolved_config.yaml").exists()

        # run_curriculum makes the same check before it writes the record.
        with pytest.raises(ResumeError, match=r"is a multi_discrete checkpoint and this config trains flat_discrete"):
            run_curriculum(load_config(no_space), run, resume=True, force=True)
        assert not (run / "resolved_config.yaml").exists()

        assert main(["--resume", str(run), "--config", str(stated), "--force", *_COMMON]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].env.action_space_type == "multi_discrete"

    def test_the_default_change_is_named_only_to_a_config_that_leaves_the_field_out(self, bootstrap_main, tmp_path):
        """Both refusals that ask for the run's space said "a config that leaves the field out trains flat_discrete".

        Also to ``--set env.action_space_type=flat_discrete --force`` and to a config stating flat_discrete,
        which leave nothing out. The checkpoint's space (the record lost), then the record's.
        """
        main, calls = bootstrap_main
        run, no_space, stated = self._interrupted_multi_discrete_run(tmp_path)
        explicit = tmp_path / "explicit_flat.yaml"
        stage = {"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}
        _config_file({"env": {"n_envs": 1, "use_subprocess": False, "action_space_type": "flat_discrete"}}, explicit, stage)
        left_out = "a config that leaves the field out trains flat_discrete (flat_discrete is the default, multi_discrete in earlier versions"

        def refusal(*argv: str) -> str:
            with pytest.raises(SystemExit) as excinfo:
                main(["--resume", str(run), *argv, "--force", "--check-only", *_COMMON])
            return str(excinfo.value.code)

        checkpoint_space = "State `env.action_space_type: multi_discrete` in the config"
        assert f"{checkpoint_space}: {left_out}" in refusal("--config", str(no_space))
        for argv in (["--config", str(explicit)], ["--config", str(no_space), "--set", "env.action_space_type=flat_discrete"]):
            message = refusal(*argv)
            assert message.endswith(f"{checkpoint_space}.") and "leaves the field out" not in message, argv

        write_run_record(resolve_config(load_config(stated)), run)
        record_space = f"{checkpoint_space} (its resolved_config.yaml records it)"
        assert f"{record_space}: {left_out}" in refusal("--config", str(no_space))
        for argv in (["--config", str(explicit)], ["--set", "env.action_space_type=flat_discrete"]):
            message = refusal(*argv)
            assert "which a resume cannot change even with --force" in message, argv
            assert message.endswith(f"{record_space}.") and "leaves the field out" not in message, argv
        assert calls == []

    def test_a_record_a_forced_resume_rewrote_to_the_other_space_gives_way_to_the_checkpoint(self, bootstrap_main, tmp_path):
        """A forced resume across action spaces (earlier versions accepted it) rewrote the record, then failed to load.

        The record now names flat_discrete for a multi_discrete run. A plain --resume is refused naming the
        checkpoint's space, and the config that states it continues the run with --force (rewriting the
        record), rather than being refused as a change no resume can make with advice to state flat_discrete.
        """
        main, calls = bootstrap_main
        run, no_space, stated = self._interrupted_multi_discrete_run(tmp_path)
        write_run_record(resolve_config(load_config(no_space)), run)
        assert load_recorded_config(run / "resolved_config.yaml").env.action_space_type == "flat_discrete"

        with pytest.raises(SystemExit) as excinfo:
            main(["--resume", str(run), *_COMMON])
        message = str(excinfo.value.code)
        assert "is a multi_discrete checkpoint and this config trains flat_discrete" in message
        assert "State `env.action_space_type: multi_discrete` in the config" in message

        with pytest.raises(SystemExit) as excinfo:
            main(["--resume", str(run), "--config", str(stated), *_COMMON])
        message = str(excinfo.value.code)
        assert "the config differs from the run's resolved_config.yaml at:\n  env.action_space_type" in message
        assert "pass --force" in message and "a resume cannot change" not in message
        assert calls == []

        assert main(["--resume", str(run), "--config", str(stated), "--force", *_COMMON]) == 0
        assert calls[-1]["resume"] is True and calls[-1]["cfg"].env.action_space_type == "multi_discrete"
        assert load_recorded_config(run / "resolved_config.yaml").env.action_space_type == "multi_discrete"
        assert len(list(run.glob("resolved_config.before_resume_*.yaml"))) == 1

    def test_run_curriculum_lets_the_checkpoints_space_past_a_record_rewritten_to_the_other(self, tmp_path):
        """The library half of the case above (a notebook's resume): the record does not decide what is fixed.

        run_curriculum, forced or not, refused the config that states the checkpoint's space as a change no
        resume can make, with advice to state the record's flat_discrete, which the checkpoint then refused.
        """
        run, no_space, stated = self._interrupted_multi_discrete_run(tmp_path)
        write_run_record(resolve_config(load_config(no_space)), run)

        with pytest.raises(ResumeError) as raised:
            run_curriculum(load_config(stated), run, resume=True)
        message = str(raised.value)
        assert "it differs from the run's at:\n  env.action_space_type" in message and "pass force=True" in message
        assert "a resume cannot change" not in message

        class PastTheChecks(Exception):
            pass

        def first_stage_env(stage, cfg):
            raise PastTheChecks(cfg.env.action_space_type)

        # Forced, it gets as far as building the first stage's env, which a stand-in stops.
        with pytest.raises(PastTheChecks, match="^multi_discrete$"):
            run_curriculum(load_config(stated), run, resume=True, force=True, train_env_factory=first_stage_env)

    def test_a_warm_start_from_its_checkpoint_names_the_field(self, bootstrap_main, tmp_path):
        """A config that names no space, warm started from a multi_discrete checkpoint: the refusal says why."""
        main, calls = bootstrap_main
        stage = {"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}
        old = _config_file({"env": {"n_envs": 1, "action_space_type": "multi_discrete"}}, tmp_path / "old.yaml", stage)
        env = make_stage_env(old.curriculum.stages[0], old.env, seed=0, gamma=old.ppo.gamma)
        try:
            model = MaskablePPO("MultiInputPolicy", env, n_steps=2, batch_size=2, seed=1, policy_kwargs={"net_arch": [8]})
            checkpoint = tmp_path / "multi.zip"
            model.save(checkpoint)
        finally:
            env.close()
        config = tmp_path / "no_space.yaml"
        raw = {
            "warm_start_path": str(checkpoint),
            "env": {"n_envs": 1, "use_subprocess": False},
            "ppo": {"n_steps": 2, "batch_size": 2, "policy_kwargs": {"net_arch": [8]}},
            "curriculum": {"stages": [stage]},
        }
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        run = tmp_path / "run"
        for extra in (["--check-only"], []):
            with pytest.raises(SystemExit) as excinfo:
                main(["--config", str(config), "--output-dir", str(run), *_COMMON, *extra])
            message = str(excinfo.value.code)
            assert "does not load into the network this config trains in stage 's'" in message
            assert "The checkpoint is multi_discrete (MultiDiscrete(" in message
            assert "this config trains flat_discrete" in message
            assert "State `env.action_space_type: multi_discrete` in the config to warm start from it." in message
        assert not run.exists() and calls == []

        # A load that fails for another reason gets no such line.
        raw["ppo"]["policy_kwargs"] = {"net_arch": [16]}
        raw["env"]["action_space_type"] = "multi_discrete"
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(SystemExit) as excinfo:
            main(["--config", str(config), "--output-dir", str(run), *_COMMON, "--check-only"])
        assert "does not load into the network" in str(excinfo.value.code)
        assert "env.action_space_type" not in str(excinfo.value.code)


class TestASeedGroupStartedUnderTheOldDefault:
    """A group run_seeds.py started (scheme-2 digest) from a config that names no space, when that meant multi_discrete.

    The same config now has another digest, so the relaunch guard took the
    group for one of another config: the original launch command started a
    new group from step 0, training flat_discrete, and ``--group`` reported a
    digest mismatch without naming the field.
    """

    GROUP = "20261219_120000_old"

    @pytest.fixture
    def setup(self, tmp_path, monkeypatch):
        from reinforcetactics.experiments import seed_runs as sr
        from reinforcetactics.rl.bootstrap import consumed_config

        run_seeds = _load_script("run_seeds_flat_default", "scripts/train/run_seeds.py", monkeypatch)
        stage = {"name": "s", "map_file": MAP, "opponent": "noop", "max_timesteps": 100}
        env = {"n_envs": 1, "use_subprocess": False}
        config = tmp_path / "no_space.yaml"
        config.write_text(yaml.safe_dump({"env": env, "curriculum": {"stages": [stage]}}), encoding="utf-8")
        # What the launcher recorded then: the digest of the config as it read, with multi_discrete.
        old = _config_file({"env": {**env, "action_space_type": "multi_discrete"}}, tmp_path / "old.yaml", stage)
        root = tmp_path / "root"
        made = {"group": self.GROUP, "root": str(root), "backend": "local", "config": str(config), "train_args": []}
        manifest = sr.new_group_manifest(digest=sr.config_digest(consumed_config(old)), seeds=[0], **made)
        sr.write_group(sr.group_manifest_path(root, self.GROUP), manifest)  # seed 0 pending: unfinished
        launch = ["--config", str(config), "--seeds", "0", "--tag", "old", "--root", str(root), "--dry-run"]
        return run_seeds, sr, config, root, launch

    def test_its_launch_command_is_refused_naming_the_field(self, setup, capsys):
        run_seeds, sr, config, root, launch = setup
        assert run_seeds.main(launch) == 2
        err = capsys.readouterr().err
        assert f"unfinished group {self.GROUP}: s0 pending" in err
        assert "env.action_space_type defaulted to multi_discrete" in err
        assert f"add `env.action_space_type: multi_discrete` to {config}" in err
        assert f"--group {self.GROUP} --root {root}" in err and "--new-group" in err
        assert [p.name for p in (root / sr.GROUPS_DIR).iterdir()] == [self.GROUP]
        # --new-group starts a flat_discrete group beside it, as asked.
        assert run_seeds.main([*launch, "--new-group"]) == 0

    def test_continuing_it_names_the_field_until_the_config_states_it(self, setup, capsys):
        run_seeds, sr, config, root, launch = setup
        group = ["--group", self.GROUP, "--root", str(root), "--dry-run"]
        assert run_seeds.main(group) == 2
        err = capsys.readouterr().err
        assert "differs from the group: config digest" in err
        assert "differs from the group: the group was started when env.action_space_type defaulted to multi_discrete" in err
        assert f"add `env.action_space_type: multi_discrete` to {config}" in err

        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        raw["env"]["action_space_type"] = "multi_discrete"
        config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert run_seeds.main(group) == 0
        assert "differs from the group" not in capsys.readouterr().err
        # And its launch command is refused as for any unfinished group of this tag and config.
        assert run_seeds.main(launch) == 2
        err = capsys.readouterr().err
        assert "an unfinished group with this tag and config exists" in err and "defaulted to multi_discrete" not in err

    def test_force_does_not_continue_it_or_change_its_digest(self, setup, capsys):
        """--force can never continue it: every seed's trainer refuses the other action space.

        It used to record the flat_discrete digest as the group's (every seed then failed), after which the
        advised line no longer matched the group and gave a plain digest mismatch.
        """
        run_seeds, sr, config, root, launch = setup
        path = sr.group_manifest_path(root, self.GROUP)
        before = path.read_bytes()
        for extra in (["--dry-run"], []):
            assert run_seeds.main(["--group", self.GROUP, "--root", str(root), "--force", *extra]) == 2
            err = capsys.readouterr().err
            assert "--force cannot continue it, since no resume can change a run's action space" in err
            assert f"add `env.action_space_type: multi_discrete` to {config}" in err
            assert "pass --force to continue anyway" not in err
        assert path.read_bytes() == before

    def test_a_group_whose_own_args_set_multi_discrete_is_not_taken_for_one_of_the_old_default(self, setup, tmp_path, capsys):
        """Started after the change with ``-- --set env.action_space_type=multi_discrete``: its digest is the same."""
        run_seeds, sr, config, root, launch = setup
        path = sr.group_manifest_path(root, self.GROUP)
        manifest = sr.read_group(path)
        manifest["train_args"] = ["--set", "env.action_space_type=multi_discrete"]
        sr.write_group(path, manifest)

        # Its launch command without the --set is another config: not listed, and a flat_discrete group starts.
        assert run_seeds.main(launch) == 0
        err = capsys.readouterr().err
        assert "defaulted to multi_discrete" not in err and "unfinished group" not in err
        # --group continues it with its own args.
        assert run_seeds.main(["--group", self.GROUP, "--root", str(root), "--dry-run"]) == 0
        assert "differs from the group" not in capsys.readouterr().err


def test_a_legacy_yaml_without_the_space_scores_its_multi_discrete_checkpoint(tmp_path):
    """evaluate_checkpoint --config <legacy YAML>: the YAML was written when multi_discrete was the default."""
    raw = {
        "seed": 10,
        "env": {"n_envs": 1, "max_steps": 2},
        "eval": {"seed_offset": 1000, "n_eval_episodes": 3, "eval_freq": 5},
        "curriculum": {"stages": [{"name": "beginner", "map_file": MAP, "opponent": "noop", "max_timesteps": 40}]},
    }
    source = tmp_path / "legacy.yaml"
    source.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_recorded_config(source)
    assert cfg.env.action_space_type == "flat_discrete"  # what the YAML alone now means
    cfg.env.action_space_type = "multi_discrete"
    env = make_stage_env(cfg.curriculum.stages[0], cfg.env, seed=0, gamma=cfg.ppo.gamma)
    try:
        model = MaskablePPO("MultiInputPolicy", env, n_steps=2, batch_size=2, seed=1, policy_kwargs={"net_arch": [8]})
        checkpoint = tmp_path / "multi.zip"
        model.save(checkpoint)
    finally:
        env.close()

    report = evaluate_checkpoint(
        checkpoint, source, ["beginner"], config_source="supplied_yaml", n_episodes=1, mode="greedy", seed=400
    )
    assert report["flat_action_version"] is None
    assert report["stages"][0]["scores"]["greedy"]["pooled"]["episodes"] == 2
