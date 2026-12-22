"""Self-play: pool restore on resume, opponent failures that must stop the run, and the trainer's defaults.

- A ``--resume-from`` run used to start with an empty opponent pool
  (``OpponentPool.load_from_disk`` had no caller outside the tests).
- A self-play opponent that could not be set up or could not act was
  swallowed: the episode ran against a seat that never moved, or against
  random moves, with a warning as the only sign.
- The trainer's defaults were the settings configs/self_play/self_play.yaml
  documents as broken (a 0.55 pool gate that keeps the pool empty,
  multi_discrete, no map, no turn limit).
- ``--seed`` had no effect on a run started from a curriculum checkpoint:
  loading it reseeded everything with the seed the checkpoint stored.
- A checkpoint trained with turn-level discounting was continued with
  per-step discounting and per-step shaping, without a word.
"""

import importlib.util
import json
import logging
import shlex
from pathlib import Path

import numpy as np
import pytest
import torch

from reinforcetactics.rl.config import TrainingConfig
from reinforcetactics.rl.gym_env import StrategyGameEnv, checkpoint_metadata
from reinforcetactics.rl.saved_policy import checkpoint_turn_discounting, load_saved_policy, model_ppo_settings
from reinforcetactics.rl.self_play import (
    OpponentPool,
    SelfPlayCallback,
    make_self_play_env,
    policy_snapshot,
)

MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO

MAP = "maps/1v1/beginner.csv"
REPO_ROOT = Path(__file__).resolve().parents[1]

TINY_RUN = [
    "--n-envs", "1", "--no-subprocess", "--map-file", MAP, "--action-space", "flat_discrete", "--max-flat-actions", "64",
    "--max-steps", "16", "--n-steps", "32", "--batch-size", "32", "--n-epochs", "1", "--eval-freq", "100000",
    "--n-eval-episodes", "1", "--no-progress-bar", "--device", "cpu", "--policy-kwargs", '{"net_arch": [8]}',
]  # fmt: skip


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tiny_model(env, net_arch=(8,)):
    return MaskablePPO(
        "MultiInputPolicy",
        env,
        n_steps=32,
        batch_size=32,
        n_epochs=1,
        policy_kwargs={"net_arch": list(net_arch)},
        seed=0,
        device="cpu",
    )


def _flat_env(**kwargs):
    return make_self_play_env(map_file=MAP, action_space_type="flat_discrete", max_flat_actions=64, **kwargs)


@pytest.fixture(scope="module")
def train_script():
    spec = importlib.util.spec_from_file_location(
        "train_self_play_resume_under_test", REPO_ROOT / "scripts" / "train" / "train_self_play.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def saved_pool(tmp_path_factory):
    """A pool directory with snapshots at 50_000, 90_000 and 100_000, each with its own weights."""
    pool_dir = tmp_path_factory.mktemp("saved_pool")
    env = _flat_env(swap_players=False)
    model = _tiny_model(env)
    pool = OpponentPool(max_size=5, save_dir=str(pool_dir))
    checksums = {}
    for timestep in (50_000, 90_000, 100_000):
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.add_(0.01)
        params = pool.add_model(model, timestep=timestep)
        checksums[timestep] = float(sum(np.sum(v, dtype=np.float64) for v in params.values()))
    env.close()
    return pool_dir, checksums


class TestPoolLoadFromDisk:
    def test_newest_members_in_the_order_they_were_added(self, saved_pool):
        """Lexicographically "100000" < "50000": sorted by name, a pool of two kept the wrong pair."""
        pool_dir, checksums = saved_pool
        pool = OpponentPool(max_size=2, save_dir=str(pool_dir))

        assert pool.load_from_disk() == 2
        assert [meta["timestep"] for meta in pool.metadata] == [90_000, 100_000]
        assert [float(sum(np.sum(v, dtype=np.float64) for v in m.values())) for m in pool.models] == pytest.approx(
            [checksums[90_000], checksums[100_000]]
        )
        assert [meta["win_rate"] for meta in pool.metadata] == [0.5, 0.5]
        assert len(pool._selection_weights) == 2

    def test_snapshots_after_the_checkpoint_are_left_out(self, saved_pool):
        """A checkpoint from step 90_000 never played the snapshot of step 100_000."""
        pool_dir, _ = saved_pool
        pool = OpponentPool(max_size=5, save_dir=str(pool_dir))
        assert pool.load_from_disk(max_timestep=90_000) == 2
        assert [meta["timestep"] for meta in pool.metadata] == [50_000, 90_000]
        assert OpponentPool(max_size=5, save_dir=str(pool_dir)).load_from_disk(max_timestep=10) == 0

    def test_another_runs_pool_is_copied_into_this_runs_directory(self, saved_pool, tmp_path):
        """So the new run directory holds its whole pool and can itself be resumed from."""
        pool_dir, _ = saved_pool
        pool = OpponentPool(max_size=2, save_dir=str(tmp_path / "opponent_pool"))

        assert pool.load_from_disk(pool_dir) == 2
        assert sorted(p.name for p in (tmp_path / "opponent_pool").iterdir()) == ["opponent_100000.zip", "opponent_90000.zip"]
        again = OpponentPool(max_size=2, save_dir=str(tmp_path / "opponent_pool"))
        assert again.load_from_disk() == 2
        np.testing.assert_array_equal(
            next(iter(again.models[1].values())),
            next(iter(pool.models[1].values())),
        )
        # The source directory is only read.
        assert sorted(p.name for p in pool_dir.iterdir()) == [
            "opponent_100000.zip",
            "opponent_50000.zip",
            "opponent_90000.zip",
        ]

    def test_loading_builds_no_model_and_draws_no_random_number(self, saved_pool, monkeypatch):
        """Restoring a pool must not move the stream a seeded run then trains with."""
        pool_dir, _ = saved_pool
        monkeypatch.setattr(MaskablePPO, "load", lambda *a, **k: pytest.fail("a model was built"))
        torch.manual_seed(5)
        np.random.seed(5)
        before = (torch.get_rng_state().clone(), np.random.get_state()[1].copy())
        OpponentPool(max_size=5, save_dir=str(pool_dir)).load_from_disk()
        assert torch.equal(torch.get_rng_state(), before[0])
        np.testing.assert_array_equal(np.random.get_state()[1], before[1])

    def test_a_snapshot_that_cannot_be_read_is_an_error(self, saved_pool, tmp_path):
        """It used to be skipped with a warning: a pool silently one member short."""
        pool_dir, _ = saved_pool
        broken = tmp_path / "opponent_pool"
        broken.mkdir()
        (broken / "opponent_50000.zip").write_bytes((pool_dir / "opponent_50000.zip").read_bytes())
        (broken / "opponent_90000.zip").write_bytes(b"not a zip")
        pool = OpponentPool(max_size=5, save_dir=str(broken))
        with pytest.raises(RuntimeError, match=r"could not load the opponent snapshot .*opponent_90000\.zip") as error:
            pool.load_from_disk()
        assert error.value.__cause__ is not None

    def test_other_files_and_a_missing_directory_are_not_snapshots(self, saved_pool, tmp_path):
        pool_dir, _ = saved_pool
        mixed = tmp_path / "opponent_pool"
        mixed.mkdir()
        (mixed / "opponent_50000.zip").write_bytes((pool_dir / "opponent_50000.zip").read_bytes())
        (mixed / "opponent_latest.zip").write_bytes(b"not a snapshot name")
        (mixed / "opponent_90000.zip.partial").write_bytes(b"half written")
        pool = OpponentPool(max_size=5, save_dir=str(mixed))
        assert pool.load_from_disk() == 1 and pool.metadata[0]["timestep"] == 50_000
        assert OpponentPool(max_size=5).load_from_disk() == 0
        assert OpponentPool(max_size=5).load_from_disk(tmp_path / "nowhere") == 0


class TestOpponentFailuresStopTheRun:
    def test_an_opponent_factory_that_raises_is_not_an_episode_with_no_opponent(self):
        """StrategyGameEnv.reset caught it, logged a warning and ran the episode against a seat that never moved."""
        env = StrategyGameEnv(map_file=MAP, opponent="self")

        def corrupt(game_state, opponent_player):
            raise RuntimeError("snapshot zip is corrupt")

        env.set_self_play_opponent_factory(corrupt)
        with pytest.raises(RuntimeError, match="snapshot zip is corrupt"):
            env.reset(seed=0)
        env.close()

    def test_self_with_no_factory_still_has_no_opponent(self):
        env = StrategyGameEnv(map_file=MAP, opponent="self")
        env.reset(seed=0)
        assert env.opponent is None
        env.close()

    def test_pool_weights_that_do_not_load_stop_the_episode(self):
        """They used to be swapped for the latest snapshot with a warning, on every draw, for the rest of the run."""
        pool = OpponentPool(max_size=3)
        env = _flat_env(swap_players=False, opponent_pool=pool)
        model = _tiny_model(env)
        env.set_opponent_snapshot(policy_snapshot(model))
        pool.add_params({"not_a_parameter": np.zeros(3, dtype=np.float32)}, timestep=7)

        with pytest.raises(RuntimeError, match="pool opponent's parameters do not load") as error:
            env.reset(seed=0)
        assert isinstance(error.value.__cause__, RuntimeError)  # torch's own message, kept as the cause
        env.close()

    def test_an_opponent_that_cannot_act_does_not_play_random_moves(self, monkeypatch):
        """A failing predict() was replaced by a uniformly random legal move, each time, with a warning."""
        env = _flat_env(swap_players=False)
        model = _tiny_model(env)
        env.set_opponent_snapshot(policy_snapshot(model))
        env.reset(seed=0)

        def broken(*args, **kwargs):
            raise ValueError("observation does not fit the policy")

        monkeypatch.setattr(env, "_predict_opponent", broken)
        base = env.unwrapped
        env.action_masks()
        end_turn = [tuple(int(v) for v in a) for a in base._current_actions].index((5, 0, 0, 0, 0, 0))
        with pytest.raises(RuntimeError, match=r"opponent \(seat 2\) could not choose an action") as error:
            env.step(end_turn)
        assert isinstance(error.value.__cause__, ValueError)
        env.close()

    def test_before_any_snapshot_the_opponent_still_plays_random_legal_moves(self):
        """The documented fallback (no policy installed yet) is not an error."""
        env = _flat_env(swap_players=False)
        env.reset(seed=0)
        base = env.unwrapped
        env.action_masks()
        end_turn = [tuple(int(v) for v in a) for a in base._current_actions].index((5, 0, 0, 0, 0, 0))
        env.step(end_turn)
        assert env.describe_opponent()["source"] == "random"
        env.close()


@pytest.fixture(scope="module")
def pool_run(train_script, tmp_path_factory):
    """96 steps with a pool: snapshots and checkpoints at 32, 64 and 96."""
    log_dir = tmp_path_factory.mktemp("pool_run")
    args = train_script.parse_args(
        [*TINY_RUN, "--total-timesteps", "96", "--use-opponent-pool", "--pool-size", "2", "--add-to-pool-freq", "32",
         "--checkpoint-freq", "32", "--seed", "4", "--log-dir", str(log_dir)]
    )  # fmt: skip
    run = train_script.run_self_play(args)
    assert sorted(p.name for p in (run.run_dir / "opponent_pool").iterdir()) == [
        "opponent_32.zip",
        "opponent_64.zip",
        "opponent_96.zip",
    ]
    return run


class TestResumeRestoresThePool:
    def _resume(self, train_script, checkpoint, tmp_path, *extra):
        return train_script.parse_args(
            [*TINY_RUN, "--resume-from", str(checkpoint), "--total-timesteps", "64", "--use-opponent-pool", "--pool-size",
             "2", "--add-to-pool-freq", "32", "--checkpoint-freq", "100000", "--log-dir", str(tmp_path), *extra]
        )  # fmt: skip

    def test_the_pool_dir_is_found_from_every_model_a_run_saves(self, train_script, pool_run, tmp_path):
        run_dir = pool_run.run_dir
        for model in ("final_model.zip", "checkpoints/self_play_64_steps.zip", "best_model/best_model.zip"):
            assert train_script.resume_pool_dir(run_dir / model) == run_dir / "opponent_pool"
        assert train_script.resume_pool_dir(tmp_path / "elsewhere" / "final_model.zip") is None

    def test_resume_starts_with_the_pool_the_checkpoint_had(self, train_script, pool_run, tmp_path, monkeypatch, caplog):
        """The pool used to start empty: the first add_to_pool_freq steps of every resume were pure latest-vs-latest."""
        checkpoint = pool_run.run_dir / "checkpoints" / "self_play_64_steps.zip"
        seen = {}
        build = train_script.make_self_play_vec_env

        def spy(*args, opponent_pool, **kwargs):
            seen["timesteps"] = [meta["timestep"] for meta in opponent_pool.metadata]
            vec_env = build(*args, opponent_pool=opponent_pool, **kwargs)
            seen["env_pool_sizes"] = [d["pool_size"] for d in vec_env.env_method("describe_opponent")]
            return vec_env

        monkeypatch.setattr(train_script, "make_self_play_vec_env", spy)
        with caplog.at_level("INFO"):
            run = train_script.run_self_play(self._resume(train_script, checkpoint, tmp_path))

        # Restored before the envs are built (SubprocVecEnv workers copy the pool as it is then), and
        # without the snapshot of step 96, which the 64-step checkpoint never played.
        assert seen == {"timesteps": [32, 64], "env_pool_sizes": [2]}
        record = _json(run.run_dir / "config.json")
        assert record["resume"] == {
            "from": str(checkpoint),
            "start_num_timesteps": 64,
            "opponent_pool": {"restored_from": str(pool_run.run_dir / "opponent_pool"), "timesteps": [32, 64]},
            "recorded_settings": {"source": str(pool_run.run_dir / "config.json"), "min_win_rate_for_pool": 0.0},
        }
        assert "Restored 2 pool opponents (timesteps [32, 64])" in caplog.text
        assert "No opponent pool to restore" not in caplog.text
        # The new run's own pool directory: the restored members, then this run's (steps 96 and 128).
        assert sorted(p.name for p in (run.run_dir / "opponent_pool").iterdir()) == [
            "opponent_128.zip",
            "opponent_32.zip",
            "opponent_64.zip",
            "opponent_96.zip",
        ]
        stats = _json(run.run_dir / "final_stats.json")
        assert (stats["total_timesteps"], stats["pool_additions"], stats["pool_size"]) == (128, 2, 2)
        # ... and it differs from the first run's snapshot of step 96: that one was not copied over.
        assert (run.run_dir / "opponent_pool" / "opponent_96.zip").read_bytes() != (
            pool_run.run_dir / "opponent_pool" / "opponent_96.zip"
        ).read_bytes()

    def test_a_resumed_run_can_itself_be_resumed_with_its_whole_pool(self, train_script, pool_run, tmp_path):
        first = train_script.run_self_play(self._resume(train_script, pool_run.run_dir / "final_model.zip", tmp_path / "a"))
        second = train_script.run_self_play(self._resume(train_script, first.run_dir / "final_model.zip", tmp_path / "b"))
        assert _json(first.run_dir / "config.json")["resume"]["opponent_pool"]["timesteps"] == [64, 96]
        assert _json(second.run_dir / "config.json")["resume"]["opponent_pool"]["timesteps"] == [128, 160]

    def test_a_pool_for_another_architecture_is_refused(self, train_script, pool_run, tmp_path):
        """Workers would otherwise fail on the first pool draw, mid-run, in another process."""
        other = tmp_path / "other_run"
        (other / "opponent_pool").mkdir(parents=True)
        (other / "final_model.zip").write_bytes((pool_run.run_dir / "final_model.zip").read_bytes())
        env = _flat_env(swap_players=False)
        wide = _tiny_model(env, net_arch=(16,))
        wide.save(other / "opponent_pool" / "opponent_32.zip")
        env.close()

        with pytest.raises(ValueError, match="restored opponent snapshot of timestep 32 is not for the policy"):
            train_script.run_self_play(self._resume(train_script, other / "final_model.zip", tmp_path / "logs"))
        (run_dir,) = (tmp_path / "logs").iterdir()
        assert _json(run_dir / "run_status.json")["status"] == "failed"

    def test_without_the_pool_option_nothing_is_restored(self, train_script, pool_run, tmp_path):
        args = train_script.parse_args(
            [*TINY_RUN, "--resume-from", str(pool_run.run_dir / "final_model.zip"), "--total-timesteps", "32",
             "--checkpoint-freq", "100000", "--log-dir", str(tmp_path)]
        )  # fmt: skip
        run = train_script.run_self_play(args)
        assert _json(run.run_dir / "config.json")["resume"]["opponent_pool"] is None
        assert not (run.run_dir / "opponent_pool").exists()


# TINY_RUN without its action space: what a command written for the old default (multi_discrete) looks like.
NO_ACTION_SPACE = [a for a in TINY_RUN if a not in ("--action-space", "flat_discrete", "--max-flat-actions", "64")]


@pytest.fixture(scope="module")
def multi_discrete_run(train_script, tmp_path_factory):
    """32 steps on multi_discrete: the action space a run got by default before flat_discrete became the default."""
    log_dir = tmp_path_factory.mktemp("multi_discrete_run")
    args = train_script.parse_args(
        [*NO_ACTION_SPACE, "--action-space", "multi_discrete", "--total-timesteps", "32", "--seed", "4", "--log-dir", str(log_dir)]
    )  # fmt: skip
    return train_script.run_self_play(args)


class TestResumeFollowsTheCheckpointsActionSpace:
    """The default changed to flat_discrete: `--resume-from <multi_discrete checkpoint>` then built flat envs for it."""

    def test_the_default_gives_way_to_the_checkpoints_action_space(self, train_script, multi_discrete_run, tmp_path):
        assert train_script.parse_args(NO_ACTION_SPACE).action_space_type == "flat_discrete"  # the default
        checkpoint = multi_discrete_run.run_dir / "final_model.zip"
        args = train_script.parse_args(
            [*NO_ACTION_SPACE, "--resume-from", str(checkpoint), "--total-timesteps", "32", "--log-dir", str(tmp_path)]
        )
        assert args.action_space_type == "multi_discrete"
        assert train_script.build_env_kwargs(args)["action_space_type"] == "multi_discrete"

        run = train_script.run_self_play(args)  # SB3: "Action spaces do not match", after the directory existed
        assert (run.status, _json(run.run_dir / "run_status.json")["total_timesteps"]) == ("completed", 64)
        record = _json(run.run_dir / "config.json")
        assert record["action_space_type"] == record["env_kwargs"]["action_space_type"] == "multi_discrete"

    def test_a_flat_checkpoint_brings_its_table_size(self, train_script, pool_run, tmp_path):
        checkpoint = pool_run.run_dir / "final_model.zip"  # flat_discrete with 64 actions; the default is 512
        args = train_script.parse_args([*NO_ACTION_SPACE, "--resume-from", str(checkpoint), "--log-dir", str(tmp_path)])
        assert (args.action_space_type, args.max_flat_actions) == ("flat_discrete", 64)
        assert train_script.build_env_kwargs(args)["max_flat_actions"] == 64
        # Named and the same: nothing to object to.
        args = train_script.parse_args([*TINY_RUN, "--resume-from", str(checkpoint), "--log-dir", str(tmp_path)])
        assert (args.action_space_type, args.max_flat_actions) == ("flat_discrete", 64)

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--action-space", "flat_discrete"], "was trained on multi_discrete (MultiDiscrete("),
            (["--include-action-descriptors"], "with the checkpoint's action space (multi_discrete)"),
        ],
    )
    def test_a_setting_that_contradicts_a_multi_discrete_checkpoint_is_a_usage_error(
        self, train_script, multi_discrete_run, tmp_path, capsys, extra, message
    ):
        checkpoint = multi_discrete_run.run_dir / "final_model.zip"
        log_dir = tmp_path / "logs"
        with pytest.raises(SystemExit) as exit_info:
            train_script.parse_args([*NO_ACTION_SPACE, *extra, "--resume-from", str(checkpoint), "--log-dir", str(log_dir)])
        assert exit_info.value.code == 2
        error = capsys.readouterr().err
        assert "error: --resume-from:" in error and message in error
        assert not log_dir.exists()  # before any run directory

    def test_so_is_one_that_contradicts_a_flat_checkpoint(self, train_script, pool_run, multi_discrete_run, tmp_path, capsys):
        flat = pool_run.run_dir / "final_model.zip"
        for extra, message in (
            (["--action-space", "multi_discrete"], "was trained on flat_discrete (Discrete(64))"),
            (["--max-flat-actions", "128"], "has 64 flat actions, not 128"),
        ):
            with pytest.raises(SystemExit) as exit_info:
                train_script.parse_args(
                    [*NO_ACTION_SPACE, *extra, "--resume-from", str(flat), "--log-dir", str(tmp_path / "l")]
                )
            assert exit_info.value.code == 2 and message in capsys.readouterr().err
        assert not (tmp_path / "l").exists()

    def test_a_config_file_that_names_another_action_space_is_refused_too(
        self, train_script, multi_discrete_run, tmp_path, capsys
    ):
        config = tmp_path / "flat.yaml"
        config.write_text("env:\n  action_space_type: flat_discrete\n", encoding="utf-8")
        checkpoint = multi_discrete_run.run_dir / "final_model.zip"
        with pytest.raises(SystemExit) as exit_info:
            train_script.parse_args(["--config", str(config), "--resume-from", str(checkpoint)])
        assert exit_info.value.code == 2
        assert "with --config: env.action_space_type" in capsys.readouterr().err

    def test_a_file_that_is_not_a_checkpoint_is_a_usage_error(self, train_script, tmp_path, capsys):
        junk = tmp_path / "junk.zip"
        junk.write_bytes(b"not a zip")
        with pytest.raises(SystemExit) as exit_info:
            train_script.parse_args(["--resume-from", str(junk)])
        assert exit_info.value.code == 2
        assert "is not a Stable-Baselines3 checkpoint" in capsys.readouterr().err


@pytest.fixture
def old_gate_checkpoint(pool_run, tmp_path):
    """A checkpoint whose run recorded the pool gate the base commit (8d9b90e) defaulted to, 0.55, as it recorded it."""
    run_dir = tmp_path / "old" / "self_play_20261219_073244"
    run_dir.mkdir(parents=True)
    (run_dir / "final_model.zip").write_bytes((pool_run.run_dir / "final_model.zip").read_bytes())
    record = {"mode": "self-play", "use_opponent_pool": True, "min_win_rate_for_pool": 0.55, "map_file": MAP, "seed": 3}
    (run_dir / "config.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir / "final_model.zip"


class TestResumeKeepsThePoolGate:
    """The default gate changed (0.55 -> 0.0): a run resumed with the command that started it changed its pool's gate."""

    def _args(self, train_script, checkpoint, tmp_path, *extra):
        return train_script.parse_args(
            [*TINY_RUN, "--use-opponent-pool", "--resume-from", str(checkpoint), "--total-timesteps", "32",
             "--add-to-pool-freq", "32", "--checkpoint-freq", "100000", "--log-dir", str(tmp_path / "logs"), *extra]
        )  # fmt: skip

    def test_a_run_recorded_at_the_old_gate_keeps_it(self, train_script, old_gate_checkpoint, tmp_path, caplog, monkeypatch):
        args = self._args(train_script, old_gate_checkpoint, tmp_path)
        assert args.min_win_rate_for_pool == 0.55
        ((level, message),) = args._resume_notes
        assert level == logging.INFO and "0.55 (recorded in" in message and "not the default 0.0" in message

        gates = []
        callback = train_script.SelfPlayCallback

        def spy(*a, **kwargs):
            gates.append(kwargs["min_win_rate_for_pool"])
            return callback(*a, **kwargs)

        monkeypatch.setattr(train_script, "SelfPlayCallback", spy)
        with caplog.at_level("INFO"):
            run = train_script.run_self_play(args)
        assert gates == [0.55] and "Keeping the min_win_rate_for_pool" in caplog.text
        record = _json(run.run_dir / "config.json")
        assert record["min_win_rate_for_pool"] == 0.55
        assert record["resume"]["recorded_settings"] == {
            "source": str(old_gate_checkpoint.parent / "config.json"),
            "min_win_rate_for_pool": 0.55,
        }

    def test_the_flag_wins_with_a_warning_naming_both(self, train_script, old_gate_checkpoint, tmp_path):
        args = self._args(train_script, old_gate_checkpoint, tmp_path, "--min-win-rate-for-pool", "0.0")
        assert args.min_win_rate_for_pool == 0.0
        ((level, message),) = args._resume_notes
        assert level == logging.WARNING and message.startswith("--min-win-rate-for-pool 0.0 differs from the 0.55")

    def test_without_the_pool_or_a_record_nothing_changes(self, train_script, old_gate_checkpoint, tmp_path):
        no_pool = train_script.parse_args([*TINY_RUN, "--resume-from", str(old_gate_checkpoint)])
        assert (no_pool.min_win_rate_for_pool, no_pool._resume_notes) == (0.0, [])
        loose = tmp_path / "final_model.zip"  # a bootstrap stage's checkpoint, say: no self-play record beside it
        loose.write_bytes(old_gate_checkpoint.read_bytes())
        args = self._args(train_script, loose, tmp_path)
        assert (args.min_win_rate_for_pool, args._resume_notes, args._resume_recorded_settings) == (0.0, [], None)


@pytest.fixture(scope="module")
def seeded_checkpoint(tmp_path_factory):
    """A checkpoint whose archive stores its own seed, as every curriculum checkpoint does (a cold self-play one stores none)."""
    path = tmp_path_factory.mktemp("seeded") / "final_model.zip"
    env = _flat_env(swap_players=False)
    model = _tiny_model(env)
    assert model.seed == 0
    model.save(path)
    env.close()
    return path


class TestSeedOfAContinuedCheckpoint:
    """SB3's load() reseeds the RNGs and the envs with the archive's seed: every --seed trained the same run."""

    def _weights(self, train_script, checkpoint, log_dir, seed):
        args = train_script.parse_args(
            [
                *TINY_RUN,
                "--resume-from",
                str(checkpoint),
                "--total-timesteps",
                "32",
                "--seed",
                str(seed),
                "--log-dir",
                str(log_dir),
            ]
        )
        run = train_script.run_self_play(args)
        model = MaskablePPO.load(run.run_dir / "final_model.zip", device="cpu")
        assert model.seed == seed == _json(run.run_dir / "config.json")["seed"]
        return torch.cat([p.detach().flatten() for p in model.policy.parameters()])

    def test_two_seeds_from_one_checkpoint_train_different_weights(self, train_script, seeded_checkpoint, tmp_path):
        first, again, other = (
            self._weights(train_script, seeded_checkpoint, tmp_path / name, seed)
            for name, seed in (("a", 1), ("b", 1), ("c", 2))
        )
        assert torch.equal(first, again)
        assert not torch.equal(first, other)

    def test_load_saved_policy_takes_the_runs_seed(self, seeded_checkpoint):
        """The loader the ppo_training notebook uses."""
        from stable_baselines3.common.vec_env import DummyVecEnv

        vec_env = DummyVecEnv([lambda: _flat_env(swap_players=False), lambda: _flat_env(swap_players=False)])
        model = load_saved_policy(seeded_checkpoint, env=vec_env, seed=7)
        assert (model.seed, vec_env._seeds) == (7, [7, 8])
        assert load_saved_policy(seeded_checkpoint).seed == 0  # the archive's own, when none is given
        vec_env.close()


PHASE_B_REWARDS = {"seize_progress": 0.0, "seize_progress_potential": 1.5}


@pytest.fixture(scope="module")
def phase_b_checkpoint(tmp_path_factory):
    """A curriculum stage's checkpoint as bootstrap_phase_b.yaml trains it, next to the record its runner writes."""
    from reinforcetactics.rl.pointer_policy import SpatialPointerPolicy
    from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

    stage_dir = tmp_path_factory.mktemp("phase_b") / "starter_simple"
    stage_dir.mkdir()
    env = _flat_env(swap_players=False, include_action_descriptors=True, per_turn_potential=True)
    TurnDiscountedMaskablePPO(
        SpatialPointerPolicy,
        env,
        n_steps=32,
        batch_size=32,
        n_epochs=1,
        policy_kwargs={"channels": 8, "num_res_blocks": 1, "global_hidden_dim": 16, "action_hidden_dim": 8},
        seed=0,
        device="cpu",
    ).save(stage_dir / "stage_final.zip")
    env.close()
    record = {"run_type": "ppo_bootstrap", "env_config": {"per_turn_potential": True, "reward_config": PHASE_B_REWARDS}}
    (stage_dir / "config.json").write_text(json.dumps(record), encoding="utf-8")
    return stage_dir / "stage_final.zip"


def _archived_buffer(path) -> str:
    return str(checkpoint_metadata(path)["rollout_buffer_class"])


class TestResumeFollowsTheCheckpointsDiscounting:
    """ppo.turn_discounting and env.per_turn_potential came from the config alone: phase B ended at the hand-off."""

    def _args(self, train_script, checkpoint, tmp_path, *extra):
        return train_script.parse_args(
            [
                *TINY_RUN,
                "--resume-from",
                str(checkpoint),
                "--total-timesteps",
                "32",
                "--log-dir",
                str(tmp_path / "logs"),
                *extra,
            ]
        )

    def test_a_turn_discounted_checkpoint_is_continued_that_way(
        self, train_script, phase_b_checkpoint, tmp_path, monkeypatch, caplog
    ):
        args = self._args(train_script, phase_b_checkpoint, tmp_path, "--reward-config", json.dumps(PHASE_B_REWARDS))
        assert (args.turn_discounting, args.per_turn_potential) == (True, True)
        ((level, message),) = args._resume_notes  # and nothing about the rewards, which are the recorded ones
        assert level == logging.INFO and "trained discounting at game-turn boundaries" in message

        envs = []
        build = train_script.make_self_play_vec_env
        monkeypatch.setattr(train_script, "make_self_play_vec_env", lambda **kw: envs.append(build(**kw)) or envs[-1])
        with caplog.at_level("INFO"):
            run = train_script.run_self_play(args)
        assert "Using TurnDiscountedMaskablePPO" in caplog.text and message in caplog.text
        assert envs[0].envs[0].unwrapped.per_turn_potential is True
        record = _json(run.run_dir / "config.json")
        assert record["turn_discounting"] is record["env_kwargs"]["per_turn_potential"] is True
        # The policy that trained, not the config's.
        assert (record["policy"], record["requested_ppo"]["policy"]) == ("SpatialPointerPolicy", "MultiInputPolicy")
        # And the next hand-off reads the same.
        assert checkpoint_turn_discounting(run.run_dir / "final_model.zip")[0] is True

    def test_other_rewards_than_the_recorded_ones_are_warned_about(self, train_script, phase_b_checkpoint, tmp_path):
        args = self._args(train_script, phase_b_checkpoint, tmp_path)  # the env's defaults, like self_play.yaml's block
        assert args.reward_config is None  # not replaced: only the discounting follows the checkpoint
        (_, (level, message)) = args._resume_notes
        assert level == logging.WARNING
        assert "seize_progress 0.0 -> 5.0, seize_progress_potential 1.5 -> 0.0" in message
        assert str(phase_b_checkpoint.parent / "config.json") in message

    @pytest.mark.parametrize("record", ["config.json", "resolved_config.yaml"])
    def test_a_record_that_cannot_be_read_is_said_so(self, train_script, phase_b_checkpoint, tmp_path, record):
        """The YAML one is what a stage that has not finished has; its parse error ended the script."""
        (tmp_path / "final_model.zip").write_bytes(phase_b_checkpoint.read_bytes())
        (tmp_path / record).write_text("{", encoding="utf-8")
        args = self._args(train_script, tmp_path / "final_model.zip", tmp_path)
        assert (args.turn_discounting, args.per_turn_potential) == (True, True)  # from the archive
        assert "Could not read the rewards the checkpoint was trained with" in args._resume_notes[-1][1]

    def test_the_users_choice_wins_with_a_warning(self, train_script, phase_b_checkpoint, tmp_path):
        args = self._args(train_script, phase_b_checkpoint, tmp_path, "--no-turn-discounting")
        assert (args.turn_discounting, args.per_turn_potential) == (False, False)
        (level, message) = args._resume_notes[0]
        assert level == logging.WARNING and "this run sets ppo.turn_discounting=False" in message

        run = train_script.run_self_play(args)
        # Trained as plain MaskablePPO, so the archive must not claim turn-level discounting (it used to).
        assert "TurnDiscountedRolloutBuffer" in _archived_buffer(phase_b_checkpoint)
        assert "TurnDiscountedRolloutBuffer" not in _archived_buffer(run.run_dir / "final_model.zip")
        assert type(load_saved_policy(run.run_dir / "final_model.zip")) is MaskablePPO

    def test_a_choice_that_breaks_the_pairing_is_a_usage_error(self, train_script, phase_b_checkpoint, tmp_path, capsys):
        config = tmp_path / "per_step.yaml"
        config.write_text("env:\n  per_turn_potential: false\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exit_info:
            self._args(train_script, phase_b_checkpoint, tmp_path, "--config", str(config))
        assert exit_info.value.code == 2
        error = capsys.readouterr().err
        assert "error: --resume-from: with the discounting the checkpoint was trained with" in error
        assert "must be set together" in error and not (tmp_path / "logs").exists()

    def test_an_archive_that_claims_a_discount_its_run_never_used(self, train_script, phase_b_checkpoint, tmp_path):
        """Written by the old hand-off: the buffer class was kept, but MaskablePPO trained. The run's record says so."""
        old_run = tmp_path / "self_play_20261201_000000_s0"
        (old_run / "checkpoints").mkdir(parents=True)
        for name in ("final_model.zip", "checkpoints/self_play_64_steps.zip"):
            (old_run / name).write_bytes(phase_b_checkpoint.read_bytes())
        (old_run / "config.json").write_text(json.dumps({"mode": "self-play", "turn_discounting": False}), encoding="utf-8")
        for name in ("final_model.zip", "checkpoints/self_play_64_steps.zip"):
            assert checkpoint_turn_discounting(old_run / name) == (False, f"recorded in {old_run / 'config.json'}")
            args = self._args(train_script, old_run / name, tmp_path)
            assert (args.turn_discounting, args.per_turn_potential, args._resume_notes) == (False, False, [])

        # load_saved_policy believes the archive unless told; told, it drops the buffer too.
        told = load_saved_policy(old_run / "final_model.zip", turn_discounting=False)
        assert type(told) is MaskablePPO and type(told.rollout_buffer).__name__ == "MaskableDictRolloutBuffer"

    def test_a_per_step_checkpoint_changes_nothing(self, train_script, seeded_checkpoint, tmp_path):
        args = self._args(train_script, seeded_checkpoint, tmp_path)
        assert (args.turn_discounting, args.per_turn_potential, args._resume_notes) == (False, False, [])
        both = self._args(train_script, seeded_checkpoint, tmp_path, "--turn-discounting", "--per-turn-potential")
        assert (both.turn_discounting, both.per_turn_potential) == (True, True)
        ((level, message),) = both._resume_notes
        assert level == logging.WARNING and "trained discounting on every step" in message


@pytest.mark.parametrize("with_policy_kwargs", [True, False])
def test_a_loaded_models_settings_compare_with_its_config(tmp_path, with_policy_kwargs):
    """The notebook said that policy_kwargs differ on every resume: a class is not its dotted path, nor {} None."""
    from reinforcetactics.rl.config import load_config
    from reinforcetactics.rl.runtime import build_ppo

    ppo = load_config(REPO_ROOT / "configs/self_play/self_play.yaml").ppo
    ppo.n_steps = ppo.batch_size = 32
    if not with_policy_kwargs:
        ppo.policy_kwargs = None
    env = _flat_env(swap_players=False)
    build_ppo(ppo, env, seed=0, device="cpu").save(tmp_path / "model.zip")
    env.close()
    settings = model_ppo_settings(load_saved_policy(tmp_path / "model.zip"))
    assert settings == {key: getattr(ppo, key) for key in settings}


def _map(env) -> list:
    return env.unwrapped.initial_map_data.values.tolist()


class TestGeneratedMapIsTheRunsMap:
    """Without a map file the eval env generated a map of its own, unseeded: scores on terrain the policy never saw."""

    NO_MAP = [a for a in TINY_RUN if a not in ("--map-file", MAP)]

    def test_the_eval_env_plays_the_training_envs_map(self, train_script):
        from reinforcetactics.rl.masking import make_maskable_env
        from reinforcetactics.rl.self_play import make_self_play_vec_env

        args = train_script.parse_args([*self.NO_MAP, "--seed", "7"])
        env_kwargs = train_script.build_env_kwargs(args)
        assert env_kwargs["map_file"] is None and env_kwargs["map_seed"] == 7

        # Built as _train builds them.
        vec_env = make_self_play_vec_env(n_envs=2, seed=args.seed, use_subprocess=False, **env_kwargs)
        eval_env = make_maskable_env(opponent=args.eval_opponent, seed=args.seed + 10_000, **env_kwargs)
        try:
            reference = _map(StrategyGameEnv(map_file=None, map_seed=7))
            assert [_map(env) for env in vec_env.envs] == [reference, reference]
            assert _map(eval_env) == reference
        finally:
            vec_env.close()
            eval_env.close()

    def test_a_map_file_needs_no_map_seed(self, train_script):
        env_kwargs = train_script.build_env_kwargs(train_script.parse_args([*TINY_RUN, "--seed", "7"]))
        assert env_kwargs["map_file"] == MAP and "map_seed" not in env_kwargs

    def test_a_resumed_run_keeps_the_map_its_policy_trained_on(self, train_script, tmp_path):
        args = train_script.parse_args([*self.NO_MAP, "--seed", "5", "--total-timesteps", "32", "--log-dir", str(tmp_path)])
        first = train_script.run_self_play(args)
        checkpoint = first.run_dir / "final_model.zip"
        assert _json(first.run_dir / "config.json")["env_kwargs"]["map_seed"] == 5
        assert train_script.checkpoint_map_seed(checkpoint) == 5

        resumed = train_script.parse_args([*self.NO_MAP, "--seed", "9", "--resume-from", str(checkpoint)])
        assert train_script.build_env_kwargs(resumed)["map_seed"] == 5  # not the new run seed's map

    def test_a_checkpoint_trained_on_a_map_file_records_no_map_seed(self, train_script, pool_run):
        checkpoint = pool_run.run_dir / "final_model.zip"
        assert train_script.checkpoint_map_seed(checkpoint) is None
        resumed = train_script.parse_args([*self.NO_MAP, "--seed", "9", "--resume-from", str(checkpoint)])
        assert train_script.build_env_kwargs(resumed)["map_seed"] == 9


class TestSelfPlayDefaults:
    def test_the_pool_gate_admits_every_snapshot_by_default(self, train_script):
        """0.55 is above what a mirror match can be expected to reach, so `--use-opponent-pool` alone ran no pool."""
        assert TrainingConfig().self_play.min_win_rate_for_pool == 0.0
        assert train_script.parse_args(["--use-opponent-pool"]).min_win_rate_for_pool == 0.0
        env = _flat_env(swap_players=False)
        assert SelfPlayCallback(env).min_win_rate_for_pool == 0.0
        env.close()

    def test_a_run_on_random_maps_or_without_a_turn_limit_is_warned_about(self, train_script):
        bare = train_script.setting_warnings(train_script.parse_args([]))
        assert len(bare) == 2
        assert "No --map-file: every env plays one generated 20x20 map, chosen by --seed" in bare[0]
        assert "not a curated map. Pass a map with --map-file" in bare[0]
        assert "No --max-turns" in bare[1] and "--max-steps (200 agent steps)" in bare[1]
        assert train_script.setting_warnings(train_script.parse_args(["--map-file", MAP, "--max-turns", "60"])) == []

    def test_the_shipped_config_has_nothing_to_warn_about(self, train_script):
        args = train_script.parse_args(["--config", str(REPO_ROOT / "configs/self_play/self_play.yaml"), "--strict"])
        assert train_script.setting_warnings(args) == []

    def test_the_usage_examples_start_from_the_shipped_config(self, train_script):
        """The first three passed none: games cut off at 200 steps, +/-1000 rewards and no pool."""
        usage = train_script.__doc__.partition("Usage")[2].partition("Frequencies")[0].replace("\\\n", " ")
        prefix = "python scripts/train/train_self_play.py "
        commands = [line.strip().removeprefix(prefix) for line in usage.splitlines() if line.strip().startswith(prefix)]
        assert len(commands) == 4 and sum("--resume-from" in command for command in commands) == 1
        for command in commands:
            assert "--config configs/self_play/self_play.yaml" in command
            if "--resume-from" not in command:  # its checkpoint is a placeholder
                args = train_script.parse_args(shlex.split(command))
                assert (args.max_steps, args.use_opponent_pool) == (7400, True)

    def test_a_run_logs_them(self, train_script, tmp_path, caplog):
        args = train_script.parse_args([*TINY_RUN, "--total-timesteps", "32", "--log-dir", str(tmp_path)])
        with caplog.at_level("WARNING"):
            train_script.run_self_play(args)
        assert "No --max-turns" in caplog.text and "No --map-file" not in caplog.text


def test_main_caps_torch_threads_and_resolves_the_device(train_script, monkeypatch, tmp_path):
    """One implementation each (rl.runtime): --torch-threads, and 'auto' resolved before the run records it."""
    from reinforcetactics.rl.runtime import resolve_device

    seen = {}

    def limit(n):
        seen["threads"] = n
        return n

    class Finished:
        status, exit_code, run_dir = "completed", 0, tmp_path

    def run(args, *, argv=None):
        seen["device"] = args.device
        return Finished()

    monkeypatch.setattr(train_script, "limit_torch_threads", limit)
    monkeypatch.setattr(train_script, "run_self_play", run)
    assert train_script.main(["--torch-threads", "3", "--device", "auto", "--log-dir", str(tmp_path)]) == 0
    assert seen == {"threads": 3, "device": resolve_device("auto")}
