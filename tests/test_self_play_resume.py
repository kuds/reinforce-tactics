"""Self-play: pool restore on resume, opponent failures that must stop the run, and the trainer's defaults.

- A ``--resume-from`` run used to start with an empty opponent pool
  (``OpponentPool.load_from_disk`` had no caller outside the tests).
- A self-play opponent that could not be set up or could not act was
  swallowed: the episode ran against a seat that never moved, or against
  random moves, with a warning as the only sign.
- The trainer's defaults were the settings configs/self_play/self_play.yaml
  documents as broken (a 0.55 pool gate that keeps the pool empty,
  multi_discrete, no map, no turn limit).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from reinforcetactics.rl.config import TrainingConfig
from reinforcetactics.rl.gym_env import StrategyGameEnv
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
        assert "No --map-file" in bare[0] and "random 20x20 maps" in bare[0]
        assert "No --max-turns" in bare[1] and "--max-steps (200 agent steps)" in bare[1]
        assert train_script.setting_warnings(train_script.parse_args(["--map-file", MAP, "--max-turns", "60"])) == []

    def test_the_shipped_config_has_nothing_to_warn_about(self, train_script):
        args = train_script.parse_args(["--config", str(REPO_ROOT / "configs/self_play/self_play.yaml"), "--strict"])
        assert train_script.setting_warnings(args) == []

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
