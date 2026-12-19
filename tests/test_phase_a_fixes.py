"""Regression tests for Phase A correctness, cloud/security, FOW, callback, and tournament fixes."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. W&B removal, Vertex job validation, and Feudal CLI mode selection
# ---------------------------------------------------------------------------


class TestWandbRemovalAndCloudScripts:
    def test_logging_config_has_no_wandb_fields(self):
        from reinforcetactics.rl.config import LoggingConfig

        cfg = LoggingConfig()
        assert not hasattr(cfg, "wandb")
        assert not hasattr(cfg, "wandb_project")
        assert not hasattr(cfg, "wandb_entity")

    def test_maskable_ppo_yaml_has_no_wandb_keys(self):
        import yaml

        raw = yaml.safe_load((REPO_ROOT / "configs/ppo/maskable_ppo.yaml").read_text(encoding="utf-8"))
        logging_section = raw.get("logging", {})
        assert "wandb" not in logging_section
        assert "wandb_project" not in logging_section
        assert "wandb_entity" not in logging_section

    def test_submit_vertex_job_has_no_wandb_and_rejects_multi_replica(self):
        script = REPO_ROOT / "scripts/cloud/submit_vertex_job.sh"
        content = script.read_text(encoding="utf-8")
        assert "WANDB_API_KEY" not in content

        env = os.environ.copy()
        env["PROJECT_ID"] = "test-project"
        env["BUCKET"] = "test-bucket"
        env["REPLICA_COUNT"] = "2"
        proc = subprocess.run(
            ["bash", str(script), "--dry-run"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "REPLICA_COUNT" in (proc.stdout + proc.stderr)

    def test_train_feudal_rl_omits_wandb(self):
        mod = _load_script_module("scripts/train/train_feudal_rl.py", "train_feudal_rl_phase_a")
        with pytest.raises(SystemExit):
            mod.parse_args(["--wandb"])

        args = mod.parse_args(["--config", "configs/feudal/feudal_rl.yaml"])
        assert args._cfg.algorithm == "feudal"


# ---------------------------------------------------------------------------
# 2. Cloud storage & Vertex manifest seeding
# ---------------------------------------------------------------------------


class TestCloudStorageAndVertexSync:
    def test_gcs_uploader_skips_bootstrap_lock_file(self, tmp_path):
        from reinforcetactics.cloud.storage import GCSUploader

        (tmp_path / ".train_bootstrap.lock").write_text("1234", encoding="utf-8")
        (tmp_path / "stage_final.zip").write_bytes(b"zipdata")
        sub = tmp_path / "nested"
        sub.mkdir()
        (sub / ".train_bootstrap.lock").write_text("5678", encoding="utf-8")
        (sub / "config.json").write_text("{}", encoding="utf-8")

        uploader = GCSUploader.__new__(GCSUploader)
        uploader.bucket_name = "b"
        uploader.prefix = ""
        uploaded: list[str] = []
        uploader.upload_file = lambda local, remote: uploaded.append(remote) or f"gs://b/{remote}"  # type: ignore[method-assign]

        result = uploader.upload_directory(str(tmp_path), remote_prefix="run1")
        assert result.uploaded == 2 and result.complete
        assert sorted(uploaded) == ["run1/nested/config.json", "run1/stage_final.zip"]

    def test_seed_sync_manifest_skips_unchanged_restored_files(self, tmp_path):
        from reinforcetactics.cloud.storage import seed_sync_manifest, sync_directories

        models = tmp_path / "models"
        models.mkdir()
        ckpt = models / "stage1.zip"
        ckpt.write_bytes(b"original-weights")

        manifest = seed_sync_manifest(
            "gs://bucket/prefix",
            sync_dirs={"models": "models"},
            restore_dirs={"models": "models"},
            root=str(tmp_path),
        )
        assert len(manifest) == 1

        # Syncing immediately should upload nothing because manifest is seeded.
        uploaded: list[str] = []

        class _FakeBlob:
            def __init__(self, name: str):
                self.name = name

            def upload_from_filename(self, filename: str):
                uploaded.append(self.name)

        class _FakeBucket:
            def blob(self, name: str):
                return _FakeBlob(name)

        class _FakeClient:
            def bucket(self, name: str):
                return _FakeBucket()

        assert (
            sync_directories(
                "gs://bucket/prefix",
                {"models": "models"},
                root=str(tmp_path),
                manifest=manifest,
                client=_FakeClient(),
            )
            == {}
        )
        assert uploaded == []

        # Modifying the file (new size) triggers an upload on the next sync.
        ckpt.write_bytes(b"updated-weights-longer")
        synced = sync_directories(
            "gs://bucket/prefix",
            {"models": "models"},
            root=str(tmp_path),
            manifest=manifest,
            client=_FakeClient(),
        )
        assert {name: result.uploaded for name, result in synced.items()} == {"models": 1}
        assert uploaded == ["prefix/models/stage1.zip"]


# ---------------------------------------------------------------------------
# 3. Environment, FOW SpatialFeatureExtractor, Video, and Eval Pool
# ---------------------------------------------------------------------------


class TestEnvExtractorVideoAndEvalPool:
    def test_episode_stats_reward_includes_terminal_bonus(self):
        from reinforcetactics.rl.gym_env import StrategyGameEnv

        env = StrategyGameEnv(
            map_file="maps/1v1/beginner.csv",
            opponent="noop",
            max_steps=5,
            action_space_type="flat_discrete",
            reward_config={"win": 100.0, "loss": -100.0, "draw": -25.0, "truncation": -40.0},
        )
        try:
            env.reset(seed=7)
            total_reward = 0.0
            info: dict = {}
            for _ in range(10):
                mask = env.action_masks()
                legal = np.flatnonzero(mask)
                action = int(legal[-1])
                _, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    break
            assert terminated or truncated
            assert info["episode_stats"]["reward"] == pytest.approx(total_reward, rel=1e-6, abs=1e-6)
        finally:
            env.close()

    def test_rgb_array_render_mode_initializes_renderer_and_returns_frame(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        from reinforcetactics.rl.gym_env import StrategyGameEnv

        env = StrategyGameEnv(
            map_file="maps/1v1/beginner.csv",
            opponent="noop",
            max_steps=10,
            render_mode="rgb_array",
        )
        try:
            assert env.renderer is not None
            env.reset(seed=3)
            assert env.renderer is not None
            assert env.renderer.game_state is env.game_state
            frame = env.render()
            assert isinstance(frame, np.ndarray)
            assert frame.ndim == 3 and frame.shape[2] == 3
        finally:
            env.close()

    def test_spatial_extractor_reads_fog_of_war_visibility(self):
        from reinforcetactics.rl.extractors import SpatialFeatureExtractor

        h, w = 6, 6
        fow_space = gym.spaces.Dict(
            {
                "grid": gym.spaces.Box(0.0, 1.0, shape=(h, w, 11), dtype=np.float32),
                "units": gym.spaces.Box(0.0, 1.0, shape=(h, w, 16), dtype=np.float32),
                "global_features": gym.spaces.Box(-10.0, 10.0, shape=(5,), dtype=np.float32),
                "visibility": gym.spaces.Box(0, 2, shape=(h, w), dtype=np.uint8),
            }
        )
        no_fow_space = gym.spaces.Dict({k: v for k, v in fow_space.spaces.items() if k != "visibility"})

        torch.manual_seed(0)
        ext_fow = SpatialFeatureExtractor(fow_space, features_dim=32, pool="masked_avg")
        ext_plain = SpatialFeatureExtractor(no_fow_space, features_dim=32, pool="masked_avg")

        assert ext_fow.has_visibility is True
        assert ext_plain.has_visibility is False
        assert ext_fow.cnn[0].in_channels == ext_plain.cnn[0].in_channels + 2

        grid_live = torch.zeros((1, h, w, 11), dtype=torch.float32)
        grid_live[:, :, :, 0] = 1.0  # tile type 0 (Plains / unexplored), matching build_observation
        base_obs = {
            "grid": grid_live,
            "units": torch.zeros((1, h, w, 16), dtype=torch.float32),
            "global_features": torch.zeros((1, 5), dtype=torch.float32),
        }
        obs_unexplored = {**base_obs, "visibility": torch.zeros((1, h, w), dtype=torch.float32)}
        obs_shrouded = {**base_obs, "visibility": torch.ones((1, h, w), dtype=torch.float32)}
        obs_visible = {**base_obs, "visibility": torch.full((1, h, w), 2.0, dtype=torch.float32)}

        with torch.no_grad():
            f0 = ext_fow(obs_unexplored)
            f1 = ext_fow(obs_shrouded)
            f2 = ext_fow(obs_visible)

        assert not torch.allclose(f0, f1)
        assert not torch.allclose(f1, f2)
        assert not torch.allclose(f0, f2)

    def test_video_recording_supports_non_maskable_model(self, tmp_path):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        from reinforcetactics.rl.gym_env import StrategyGameEnv
        from reinforcetactics.utils.video import record_evaluation_to_video

        class _PlainModel:
            """Non-maskable model whose predict() rejects action_masks kwarg."""

            def predict(self, obs, deterministic=True):
                return 0, None

        frames_written: list[np.ndarray] = []

        class _FakeWriter:
            def __init__(self, path, fps, scale=1):
                self.path = path

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, frame):
                frames_written.append(frame)

        env = StrategyGameEnv(
            map_file="maps/1v1/beginner.csv",
            opponent="noop",
            max_steps=3,
            action_space_type="flat_discrete",
        )
        try:
            with patch("reinforcetactics.utils.video._VideoWriter", _FakeWriter):
                info = record_evaluation_to_video(
                    env,
                    _PlainModel(),
                    output_path=str(tmp_path / "plain.mp4"),
                    max_steps=3,
                    deterministic=True,
                )
            assert len(frames_written) >= 2
            assert info["steps"] >= 1
        finally:
            env.close()

    def test_process_eval_pool_closes_pipes_and_propagates_worker_errors(self):
        from reinforcetactics.rl.evaluation import _ProcessEvalPool
        from reinforcetactics.rl.gym_env import StrategyGameEnv

        def _make_env():
            return StrategyGameEnv(
                map_file="maps/1v1/beginner.csv",
                opponent="noop",
                max_steps=5,
                action_space_type="flat_discrete",
            )

        pool = _ProcessEvalPool([_make_env, _make_env])
        try:
            # Unknown command triggers worker error path and must surface RuntimeError, not EOFError.
            with pytest.raises(RuntimeError, match="Eval worker 0 failed"):
                pool._call({0: ("nonexistent_cmd", None)})
        finally:
            pool.close()

        assert all(r.closed for r in pool.remotes)
        assert all(not p.is_alive() for p in pool.processes)

    def test_eval_env_pool_rejects_mismatched_flat_action_versions(self):
        from reinforcetactics.rl.evaluation import EvalEnvPool
        from reinforcetactics.rl.gym_env import FlatActionVersionMismatch, StrategyGameEnv

        def _make_v(version: int):
            def _fn():
                return StrategyGameEnv(
                    map_file="maps/1v1/beginner.csv",
                    opponent="noop",
                    max_steps=5,
                    action_space_type="flat_discrete",
                    flat_action_version=version,
                )

            return _fn

        with pytest.raises(FlatActionVersionMismatch):
            EvalEnvPool([_make_v(1), _make_v(4)], use_subprocess=False)

    def test_evaluation_end_reasons_and_multidiscrete_trace_preservation(self):
        from reinforcetactics.rl.evaluation import END_REASONS, _EpisodeTracker

        assert "resign" in END_REASONS

        tracker = _EpisodeTracker(
            0,
            seed=0,
            seat=1,
            agent_player=1,
            track_breakdown=False,
            keep_trace=True,
        )
        tracker.on_step(
            np.array([1, 2, 3, 4, 5, 6], dtype=np.int64),
            reward=1.5,
            terminated=False,
            truncated=False,
            info={"action_type": 1, "valid_action": True},
        )
        assert tracker.trace is not None
        assert tracker.trace[0]["action_index"] == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------------------
# 4. Callbacks, Bootstrap, Summary & Seed Runs
# ---------------------------------------------------------------------------


class TestCallbacksBootstrapSummaryAndSeeds:
    def test_eval_throughput_uses_primary_eval_seconds_with_other_mode(self):
        from reinforcetactics.experiments.run_summary import _eval_throughput

        row_with_primary = {
            "episodes": 20,
            "lengths": [100] * 20,
            "eval_seconds": 12.0,
            "primary_eval_seconds": 5.0,
            "other_mode": {"episodes": 20, "avg_length": 100.0},
            "other_mode_seconds": 7.0,
        }
        assert _eval_throughput([row_with_primary]) == pytest.approx(400.0)

        # Legacy row without primary_eval_seconds still returns None when other_mode is present.
        legacy_row = {
            "episodes": 20,
            "lengths": [100] * 20,
            "eval_seconds": 12.0,
            "other_mode": {"episodes": 20, "avg_length": 100.0},
        }
        assert _eval_throughput([legacy_row]) is None

    def test_periodic_eval_log_dumps_tensorboard_and_tolerates_missing_logger(self):
        from reinforcetactics.rl.callbacks import PeriodicEvalCallback

        cb = PeriodicEvalCallback(eval_env=Mock(), eval_freq=10, n_eval_episodes=2, verbose=0)
        cb.model = SimpleNamespace(num_timesteps=42)
        cb.num_timesteps = 42

        row = {
            "timesteps": 42,
            "win_rate": 0.5,
            "gate_win_rate": 0.5,
            "avg_reward": 1.0,
            "std_reward": 0.0,
            "avg_length": 10.0,
            "avg_turns": 2.0,
            "wins": 1,
            "losses": 1,
            "draws": 0,
        }

        # Should not raise when model.logger is missing.
        cb._log(row)

        fake_logger = Mock()
        cb.model.logger = fake_logger
        cb._log(row)
        fake_logger.dump.assert_called_once_with(42)

    def test_promotion_callback_per_row_prewindow_avoids_confirmation_keyerror(self):
        from reinforcetactics.rl.callbacks import PromotionCallback

        eval_cb = SimpleNamespace(
            results=[],
            row_hooks=[],
            best_win_rate=-1.0,
            best_path=None,
        )
        promo = PromotionCallback(
            eval_cb,
            threshold=0.7,
            patience=1,
            min_timesteps=100,
            confirmation_episodes=4,
            confirmation_seeds=(999, 1000),
        )
        promo.model = SimpleNamespace(num_timesteps=120)
        promo.num_timesteps = 120
        promo._on_training_start()

        # Simulate a pending pre-window row (ts=50 < min_timesteps=100) evaluated on resume
        # before the model's current timestep (120) is reached.
        prewindow_row = {
            "timesteps": 50,
            "win_rate": 1.0,
            "wins": 10,
            "losses": 0,
            "draws": 0,
            "episodes": 10,
        }
        eval_cb.results.append(prewindow_row)
        # Must stay in pre-window (not promote, and not crash with KeyError('confirmation')).
        assert promo._on_step() is True
        assert promo.promoted is False

    def test_reset_model_env_and_regression_guard_reset(self, tmp_path):
        from reinforcetactics.rl.callbacks import RegressionGuardCallback, reset_model_env

        obs_reset = np.zeros((2, 4), dtype=np.float32)
        vec_env = Mock()
        vec_env.num_envs = 2
        vec_env.reset.return_value = obs_reset

        model = SimpleNamespace(
            env=vec_env,
            logger=Mock(),
            _last_obs=np.ones((2, 4), dtype=np.float32),
            _last_episode_starts=np.zeros((2,), dtype=bool),
            set_parameters=Mock(),
        )
        reset_model_env(model)
        vec_env.reset.assert_called_once()
        assert np.array_equal(model._last_obs, obs_reset)
        assert np.all(model._last_episode_starts)

        # RegressionGuardCallback should reset model env after restoring best weights.
        best_zip = tmp_path / "best_model.zip"
        best_zip.write_bytes(b"zip")
        eval_cb = SimpleNamespace(
            best_win_rate=0.9,
            best_timestep=50,
            best_path=best_zip,
            results=[],
        )
        guard = RegressionGuardCallback(eval_cb, n_evals=1, drop=0.3, best_path=best_zip, verbose=0)
        guard.model = model
        guard.num_timesteps = 100
        eval_cb.results.append({"timesteps": 100, "win_rate": 0.1})
        guard._on_step()
        assert guard._pending is not None
        vec_env.reset.reset_mock()
        guard._on_rollout_start()
        model.set_parameters.assert_called_once()
        vec_env.reset.assert_called_once()

    def test_run_curriculum_closes_envs_on_exception(self, tmp_path):
        from reinforcetactics.rl.bootstrap import run_curriculum
        from reinforcetactics.rl.config import config_from_dict

        cfg = config_from_dict(
            {
                "env": {"n_envs": 1, "use_subprocess": False, "max_steps": 2, "action_space_type": "flat_discrete"},
                "ppo": {"n_steps": 8, "batch_size": 4, "n_epochs": 1, "device": "cpu"},
                "eval": {"eval_freq": 8, "n_eval_episodes": 2, "eval_both_modes": False},
                "curriculum": {
                    "max_retries": 0,
                    "stages": [
                        {
                            "name": "boom",
                            "map_file": "maps/1v1/beginner.csv",
                            "opponent": "noop",
                            "max_timesteps": 16,
                        }
                    ],
                },
            }
        )
        train_env = Mock()
        eval_env = Mock()

        def _boom_model(vec_env, cfg, out_dir):
            raise RuntimeError("injected failure")

        with pytest.raises(RuntimeError, match="injected failure"):
            run_curriculum(
                cfg,
                tmp_path,
                train_env_factory=lambda stage, c: train_env,
                eval_env_factory=lambda stage, c: eval_env,
                model_factory=_boom_model,
            )

        train_env.close.assert_called_once()
        eval_env.close.assert_called_once()

    def test_run_curriculum_replays_pending_final_eval_when_budget_zero_on_resume(self, tmp_path, monkeypatch):
        from reinforcetactics.rl.bootstrap import run_curriculum
        from reinforcetactics.rl.config import config_from_dict

        cfg = config_from_dict(
            {
                "env": {"n_envs": 1, "use_subprocess": False, "max_steps": 2, "action_space_type": "flat_discrete"},
                "ppo": {"n_steps": 8, "batch_size": 4, "n_epochs": 1, "device": "cpu", "policy_kwargs": {"net_arch": [8]}},
                "eval": {"eval_freq": 8, "n_eval_episodes": 2, "eval_both_modes": False, "best_eligible_after": 0},
                "curriculum": {
                    "max_retries": 0,
                    "stages": [
                        {
                            "name": "s1",
                            "map_file": "maps/1v1/beginner.csv",
                            "opponent": "noop",
                            "patience": 1,
                            "promotion_win_rate": 0.5,
                            "max_timesteps": 8,
                        }
                    ],
                },
            }
        )

        # First run: interrupt right before the eval at step 8 by making evaluate_model raise KeyboardInterrupt.
        eval_calls = {"n": 0}

        def _eval_fn(model, env, **kwargs):
            eval_calls["n"] += 1
            if eval_calls["n"] == 1:
                raise KeyboardInterrupt("simulated preemption during final eval")
            return {
                "episodes": 2,
                "wins": 2,
                "losses": 0,
                "draws": 0,
                "win_rate": 1.0,
                "draw_rate": 0.0,
                "loss_rate": 0.0,
                "avg_reward": 10.0,
                "std_reward": 0.0,
                "avg_length": 2.0,
                "avg_turns": 1.0,
                "lengths": [2, 2],
                "rewards": [10.0, 10.0],
                "turns": [1, 1],
                "end_reasons": {"hq_capture": 2},
                "by_seat": {1: {"wins": 2, "losses": 0, "draws": 0, "episodes": 2, "win_rate": 1.0}},
            }

        monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _eval_fn)
        with pytest.raises(KeyboardInterrupt):
            run_curriculum(cfg, tmp_path)

        # Resume: model is already at max_timesteps (budget == 0), so the pending
        # final eval must still be replayed and promote the stage rather than stalling.
        resumed = run_curriculum(cfg, tmp_path, resume=True)
        assert resumed["history"][0]["promoted"] is True
        assert eval_calls["n"] >= 2

    def test_record_curriculum_replays_respects_confirmed_checkpoint(self, tmp_path):
        from reinforcetactics.rl import bootstrap, saved_policy
        from reinforcetactics.rl.config import config_from_dict

        cfg = config_from_dict(
            {
                "env": {"n_envs": 1, "use_subprocess": False, "max_steps": 2, "action_space_type": "flat_discrete"},
                "curriculum": {
                    "stages": [
                        {
                            "name": "s1",
                            "map_file": "maps/1v1/beginner.csv",
                            "opponent": "noop",
                            "max_timesteps": 16,
                        }
                    ]
                },
            }
        )
        loaded_paths: list[str] = []

        def _fake_load(path, *, device="cpu"):
            loaded_paths.append(str(path))
            return object()

        fake_env = Mock()
        with (
            patch.object(saved_policy, "load_saved_policy", side_effect=_fake_load),
            patch.object(bootstrap, "make_stage_env", return_value=fake_env),
            patch(
                "reinforcetactics.utils.video.record_evaluation_to_video",
                return_value={"video_path": str(tmp_path / "s1.mp4"), "winner": 1, "steps": 2, "total_reward": 1.0},
            ),
        ):
            bootstrap.record_curriculum_replays(
                cfg,
                {
                    "s1": {
                        "map_file": "maps/1v1/beginner.csv",
                        "best_model": str(tmp_path / "best_model.zip"),
                        "stage_final": str(tmp_path / "stage_final.zip"),
                        "confirmed_checkpoint": "stage_final",
                    }
                },
                tmp_path / "videos",
                prefer_best=True,
            )

        assert loaded_paths == [str(tmp_path / "stage_final.zip")]
        fake_env.close.assert_called_once()

    def test_run_summary_compare_and_render_supports_stochastic_only_runs(self, tmp_path):
        from reinforcetactics.experiments import run_summary as rs
        from tests.helpers.run_dirs import eval_row, stage, write_run

        base_run = write_run(
            tmp_path / "base",
            "20260928_120000_base_s1",
            [stage("A", [eval_row(100, 5, 1, 4, mode="stochastic")], promoted=True, start=0, end=100)],
            seed=1,
            status="completed",
        )
        group_run = write_run(
            tmp_path / "group",
            "20260928_120000_exp_s1",
            [stage("A", [eval_row(100, 8, 1, 1, mode="stochastic")], promoted=True, start=0, end=100)],
            seed=1,
            status="completed",
        )

        base_side = rs.baseline_side("stoch_base", str(base_run))
        summary = rs.build_summary([rs.read_run(group_run)], group_id="stoch_exp", baselines=[base_side])
        comp = summary["comparisons"][0]
        row = comp["stages"][0]
        assert row["baseline_stoch_wr"] == pytest.approx(0.50)
        assert row["group_stoch_wr"] == pytest.approx(0.80)
        assert row["delta_stoch_wr"] == pytest.approx(0.30)

        md = rs.render_report(summary)
        assert "base stoch" in md
        assert "+30 pp" in md

    def test_run_seeds_config_digest_hashes_effective_overrides(self):
        from reinforcetactics.experiments import seed_runs as sr
        from reinforcetactics.rl.config import apply_overrides, load_config

        base_cfg = load_config(REPO_ROOT / "configs/ppo/bootstrap.yaml")
        eff_a = apply_overrides(base_cfg, {"ppo.ent_coef": 0.05})
        eff_b = apply_overrides(base_cfg, {"ppo.ent_coef": 0.02})
        assert sr.config_digest(eff_a) != sr.config_digest(eff_b)

        # Verify scripts/train/run_seeds.py digests the effective config (the part the runner reads) rather than base cfg.
        source = (REPO_ROOT / "scripts/train/run_seeds.py").read_text(encoding="utf-8")
        assert "sr.config_digest(_consumed(effective))" in source
        assert "sr.config_digest(cfg)" not in source


# ---------------------------------------------------------------------------
# 5. Tournament scheduling, concurrency determinism, guards & resume dedup
# ---------------------------------------------------------------------------


class TestTournamentFixes:
    def test_single_map_all_mode_interleaves_and_supports_resume(self):
        from reinforcetactics.tournament import BotDescriptor, MapConfig, generate_round_robin_schedule
        from reinforcetactics.tournament.schedule import CompletedMatchInfo

        bots = [
            BotDescriptor.simple_bot("A"),
            BotDescriptor.simple_bot("B"),
            BotDescriptor.simple_bot("C"),
        ]
        maps = [MapConfig(path="maps/1v1/beginner.csv", max_turns=200)]

        # Without resume: first 3 games should cover all 3 distinct matchups (interleaved).
        sched, skipped = generate_round_robin_schedule(bots, maps, games_per_side=2, map_pool_mode="all")
        assert skipped == 0
        assert len(sched) == 1
        assert len(sched[0]) == 12
        first_three_pairs = {tuple(sorted((g.bot1.name, g.bot2.name))) for g in sched[0][:3]}
        assert len(first_three_pairs) == 3

        # With completed_matches on single map: already-played games are skipped.
        completed = {
            "A|B|beginner.csv": [
                CompletedMatchInfo("A", "B", "beginner.csv", "A", 1, 20),
                CompletedMatchInfo("A", "B", "beginner.csv", "B", 2, 25),
            ]
        }
        sched_resumed, skipped_resumed = generate_round_robin_schedule(
            bots, maps, games_per_side=2, map_pool_mode="all", completed_matches=completed
        )
        assert skipped_resumed == 2
        assert len(sched_resumed[0]) == 10

    def test_cycle_and_random_modes_swap_seats_on_same_map_and_seed_reproducibly(self):
        from reinforcetactics.tournament import BotDescriptor, MapConfig, generate_round_robin_schedule

        bots = [
            BotDescriptor.simple_bot("A"),
            BotDescriptor.simple_bot("B"),
            BotDescriptor.simple_bot("C"),
        ]
        maps = [
            MapConfig(path="maps/m1.csv", max_turns=200),
            MapConfig(path="maps/m2.csv", max_turns=200),
            MapConfig(path="maps/m3.csv", max_turns=200),
        ]

        for mode in ("cycle", "random"):
            sched, _ = generate_round_robin_schedule(bots, maps, games_per_side=2, map_pool_mode=mode, rng_seed=123)
            games = sched[0]
            assert len(games) == 12
            # Games come in seat-swapped pairs on the exact same map.
            for idx in range(0, len(games), 2):
                g1, g2 = games[idx], games[idx + 1]
                assert g1.map_name == g2.map_name
                assert g1.bot1.name == g2.bot2.name
                assert g1.bot2.name == g2.bot1.name

        # Seeded random mode is reproducible and does not touch global random state.
        random.seed(999)
        state_before = random.getstate()
        sched1, _ = generate_round_robin_schedule(bots, maps, games_per_side=2, map_pool_mode="random", rng_seed=42)
        state_after = random.getstate()
        sched2, _ = generate_round_robin_schedule(bots, maps, games_per_side=2, map_pool_mode="random", rng_seed=42)
        assert state_before == state_after
        assert [(g.bot1.name, g.bot2.name, g.map_name) for g in sched1[0]] == [
            (g.bot1.name, g.bot2.name, g.map_name) for g in sched2[0]
        ]

    def test_concurrent_tournament_matches_sequential_elo_exactly(self, tmp_path):
        from reinforcetactics.tournament import BotDescriptor, BotType, MapConfig, TournamentConfig, TournamentRunner

        bots = [
            BotDescriptor(name="SimpleBot", bot_type=BotType.SIMPLE),
            BotDescriptor(name="MediumBot", bot_type=BotType.MEDIUM),
            BotDescriptor(name="SimpleBot2", bot_type=BotType.SIMPLE),
        ]

        def _run_with(concurrency: int, sub: str):
            cfg = TournamentConfig(
                name="elo_det",
                maps=[MapConfig(path="maps/1v1/starter.csv", max_turns=100)],
                games_per_side=2,
                save_replays=False,
                output_dir=str(tmp_path / sub),
                max_turns=100,
                rng_seed=77,
                concurrent_games=concurrency,
            )
            return TournamentRunner(cfg).run(bots)

        seq = _run_with(1, "seq")
        par = _run_with(4, "par")

        assert seq.elo_system.ratings == par.elo_system.ratings
        assert seq.elo_system.rating_history == par.elo_system.rating_history
        assert [g.game_id for g in seq.game_results] == [g.game_id for g in par.game_results]

    def test_execute_game_guards_non_ending_bot_and_missing_map(self, tmp_path):
        from reinforcetactics.tournament import BotDescriptor, MapConfig, ScheduledGame, TournamentConfig, TournamentRunner

        cfg = TournamentConfig(
            name="guard_test",
            maps=[MapConfig(path="maps/1v1/beginner.csv", max_turns=4)],
            save_replays=False,
            output_dir=str(tmp_path),
            max_turns=4,
        )
        runner = TournamentRunner(cfg)
        b1 = BotDescriptor.simple_bot("StallBot")
        b2 = BotDescriptor.simple_bot("SimpleBot")

        class _NoEndTurnBot:
            def __init__(self, gs, player=1, **kwargs):
                self.game_state = gs
                self.bot_player = player

            def take_turn(self):
                # Deliberately returns without calling game_state.end_turn().
                return None

        game = ScheduledGame(game_id=0, bot1=b1, bot2=b2, map_config=cfg.maps[0], round_index=0, game_index=0)
        with patch(
            "reinforcetactics.tournament.runner.create_bot_instance",
            side_effect=lambda desc, gs, player, **kw: _NoEndTurnBot(gs, player),
        ):
            res = runner._execute_game(game)
        assert res.error is None
        assert res.turns == 4
        assert res.winner == 0

        # Missing map should produce an errored GameResult instead of raising.
        bad_game = ScheduledGame(
            game_id=1,
            bot1=b1,
            bot2=b2,
            map_config=MapConfig(path="maps/1v1/does_not_exist_phase_a.csv", max_turns=4),
            round_index=0,
            game_index=0,
        )
        err_res = runner._execute_game(bad_game)
        assert err_res.error is not None
        assert err_res.winner_name == "Error"
        assert err_res.turns == 0

    def test_docker_scan_completed_matches_deduplicates_nested_replays(self, tmp_path):
        mod = _load_script_module("docker/tournament/run_tournament.py", "docker_run_tournament_phase_a")
        replays_dir = tmp_path / "replays" / "beginner"
        replays_dir.mkdir(parents=True)
        out_replays_dir = tmp_path / "output" / "replays" / "beginner"
        out_replays_dir.mkdir(parents=True)

        payload = {
            "game_info": {
                "bot1": "BotA",
                "bot2": "BotB",
                "winner": 1,
                "turns": 15,
                "map": "maps/1v1/beginner.csv",
                "bot1_player": 1,
            }
        }
        (replays_dir / "game_0001.json").write_text(json.dumps(payload), encoding="utf-8")
        (out_replays_dir / "game_0002.json").write_text(json.dumps(payload), encoding="utf-8")

        completed = mod.scan_completed_matches(str(tmp_path))
        assert len(completed["BotA|BotB|beginner.csv"]) == 2

    def test_discover_model_bots_is_sorted(self, tmp_path):
        from reinforcetactics.tournament.bots import discover_model_bots

        for name in ("z_model.zip", "a_model.zip", "m_model.zip"):
            (tmp_path / name).write_bytes(b"")

        bots = discover_model_bots(str(tmp_path), test_models=False)
        assert [b.name for b in bots] == ["Model_a_model", "Model_m_model", "Model_z_model"]
