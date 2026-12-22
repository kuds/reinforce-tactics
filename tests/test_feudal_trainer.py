"""The feudal trainer (scripts/train/train_feudal_rl.py) and the agent paths it drives.

What used to go wrong without a test noticing: the default reward scales
made the value losses explode and the policy collapse, a self-play opponent
that never acted (or was silently a different bot), a stop signal that left
either nothing or a file named like a finished run's, a crash that saved a
"final" model, and an evaluation that disturbed the rollout it interrupted.
"""

import importlib.util
import inspect
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from reinforcetactics.core.game_state import GameState
from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl.config import FeudalConfig, IgnoredConfigFieldWarning, TrainingConfig
from reinforcetactics.rl.feudal_rl import (
    ENV_SETTING_KEYS,
    FeudalRLAgent,
    env_settings_of,
    goal_event_bonus,
    goal_potential,
    goal_progress_reward,
)
from reinforcetactics.rl.gym_env import StrategyGameEnv
from reinforcetactics.rl.observation import NUM_TILE_TYPES, NUM_UNIT_TYPES
from reinforcetactics.rl.saved_policy import recorded_env_kwargs
from reinforcetactics.utils.file_io import FileIO

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP = "maps/1v1/beginner.csv"
SCRIPT = REPO_ROOT / "scripts" / "train" / "train_feudal_rl.py"


@pytest.fixture(autouse=True)
def _one_torch_thread():
    """These networks are tiny: more threads only fight over the cores (and a loaded machine makes that minutes)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("train_feudal_rl_trainer_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env(**overrides) -> StrategyGameEnv:
    kwargs = {
        "map_file": MAP,
        "opponent": "bot",
        "render_mode": None,
        "max_steps": 100,
        "max_turns": 20,
        "action_space_type": "multi_discrete",  # the feudal worker's space
        **overrides,
    }
    env = StrategyGameEnv(**kwargs)
    env.reset(seed=0)
    return env


def _agent(env, seed: int = 0) -> FeudalRLAgent:
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=1,
        device="cpu",
    )
    agent.setup_training(learning_rate=3e-4)
    agent.reset_goal()
    return agent


UPDATE: dict[str, Any] = {
    "n_epochs": 2,
    "batch_size": 32,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}
ROLLOUT: dict[str, Any] = {"gamma": 0.99, "gae_lambda": 0.95}

# A run small enough for a test: two updates of 16 steps, one evaluation episode.
TINY = [
    "--map-file", MAP, "--device", "cpu", "--torch-threads", "1", "--n-envs", "1", "--n-steps", "16",
    "--batch-size", "8", "--n-epochs", "1", "--max-steps", "24", "--max-turns", "6", "--n-eval-episodes", "1",
    "--total-timesteps", "32",
]  # fmt: skip


def _args(script, tmp_path, *extra):
    return script.parse_args([*TINY, "--log-dir", str(tmp_path / "logs"), *extra])


# A stand-in checkpoint's network entries, which parse_args requires (check_resume_checkpoint) and never reads.
_NO_WEIGHTS: dict[str, dict] = {"feature_extractor": {}, "manager": {}, "worker": {}}


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / "run_status.json").read_text())


# --------------------------------------------------------------------------
# Defaults: one source, the same with and without --config
# --------------------------------------------------------------------------


class TestDefaults:
    def test_the_reward_scales_have_one_default_everywhere(self, script):
        """The dataclass, the flags, the shipped config and a bare collect_rollout() agree.

        They did not: the dataclass and the flag said reward_scale 1.0, the
        shipped config and the notebook 0.001, and no path set the
        intrinsic scale at all.
        """
        cfg = FeudalConfig()
        assert (cfg.reward_scale, cfg.intrinsic_reward_scale) == (0.001, 0.1)

        args = script.parse_args([])
        assert (args.reward_scale, args.intrinsic_reward_scale) == (cfg.reward_scale, cfg.intrinsic_reward_scale)

        shipped = yaml.safe_load((REPO_ROOT / "configs" / "feudal" / "feudal_rl.yaml").read_text())["feudal"]
        assert (shipped["reward_scale"], shipped["intrinsic_reward_scale"]) == (cfg.reward_scale, cfg.intrinsic_reward_scale)

        for collect in (FeudalRLAgent.collect_rollout, FeudalRLAgent.collect_rollout_vec):
            defaults = {name: p.default for name, p in inspect.signature(collect).parameters.items()}
            assert defaults["reward_scale"] == cfg.reward_scale
            assert defaults["intrinsic_reward_scale"] == cfg.intrinsic_reward_scale
            assert defaults["worker_reward_alpha"] == cfg.worker_reward_alpha

    def test_no_config_and_an_empty_config_give_the_same_settings(self, script, tmp_path):
        """They were two sets of defaults: 10M steps / 500 max_steps bare, 1M / 200 under any --config."""
        empty = tmp_path / "empty.yaml"
        empty.write_text("{}\n")
        bare = vars(script.parse_args([]))
        with_file = vars(script.parse_args(["--config", str(empty)]))
        differing = {k for k in bare if not k.startswith("_") and k != "config" and bare[k] != with_file[k]}
        assert not differing
        assert bare["_cfg"].to_dict() == with_file["_cfg"].to_dict()

    def test_the_trainers_own_defaults_hold_under_a_config_that_omits_them(self, script, tmp_path):
        config = tmp_path / "seed_only.yaml"
        config.write_text("seed: 5\n")
        args = script.parse_args(["--config", str(config), "--opponent", "self"])
        assert (args.seed, args.total_timesteps, args.max_steps, args.opponent_pool_size) == (5, 10_000_000, 500, 5)
        assert args._cfg.total_timesteps == 10_000_000 and args._cfg.env.max_steps == 500

        config.write_text("total_timesteps: 777\nenv:\n  max_steps: 33\n")
        args = script.parse_args(["--config", str(config)])
        assert (args.total_timesteps, args.max_steps) == (777, 33)
        assert script.parse_args(["--config", str(config), "--max-steps", "44"]).max_steps == 44

    def test_an_untrained_agent_wins_under_the_shipped_config(self, script):
        """It began on a 20x20 map against SimpleBot, where an untrained agent only ever loses."""
        args = script.parse_args(["--config", str(REPO_ROOT / "configs" / "feudal" / "feudal_rl.yaml"), "--strict"])
        env = _env(**script.build_env_kwargs(args))
        buf = _agent(env).collect_rollout(env, n_steps=512, **ROLLOUT)
        assert buf.reward_breakdown["terminal"] > 0
        assert args.max_turns is not None

    def test_both_seats_are_trained_and_evaluated_unless_told_otherwise(self, script):
        """Every env played seat 1, so a self-play snapshot played a seat its weights had never trained."""

        def seats(*argv):
            args = script.parse_args(["--map-file", MAP, *argv])
            kwargs = script.build_env_kwargs(args)
            return kwargs["agent_seat"], script.evaluation_setup(args, kwargs)["seats"]

        assert seats() == seats("--opponent", "self") == ("random", [1, 2])
        assert seats("--agent-seat", "2") == (2, [2])

    def test_the_opponents_kwargs_have_a_flag(self, script, capsys):
        """The shipped config starts against noop; the documented next phase plays a RandomBot with fewer actions."""
        argv = ["--map-file", MAP, "--opponent", "random", "--opponent-kwargs"]
        args = script.parse_args([*argv, '{"max_actions": 4}'])
        assert script._make_strategy_env(args, seed=0).opponent.max_actions == 4
        with pytest.raises(SystemExit) as stop:
            script.parse_args([*argv, '{"actions": 4}'])
        assert stop.value.code == 2 and "unknown kwargs ['actions']" in capsys.readouterr().err

    def test_help_states_the_worker_reward_as_it_is_computed(self, script):
        """--worker-reward-alpha was documented as a mix (0 = intrinsic only, 1 = extrinsic only); it is a sum."""
        text = " ".join(script.build_parser().format_help().split())
        assert "intrinsic_reward_scale * intrinsic + alpha * reward_scale * extrinsic" in text
        assert "extrinsic only" not in text

    def test_a_non_positive_thread_cap_is_a_usage_error(self, script, capsys):
        with pytest.raises(SystemExit) as exit_info:
            script.parse_args(["--torch-threads", "0"])
        assert exit_info.value.code == 2
        assert "--torch-threads must be >= 1" in capsys.readouterr().err


class TestActionSpace:
    def test_a_flat_discrete_config_is_refused_before_a_run_directory_exists(self, script, tmp_path, capsys):
        """It used to create the run directory and die on the first env step."""
        config = tmp_path / "flat.yaml"
        config.write_text("env:\n  action_space_type: flat_discrete\n  max_flat_actions: 64\n")
        logs = tmp_path / "logs"
        with pytest.raises(SystemExit) as exit_info, pytest.warns(IgnoredConfigFieldWarning, match="env.max_flat_actions"):
            script.main(["--config", str(config), "--log-dir", str(logs), "--device", "cpu"])
        assert exit_info.value.code == 2
        assert "multi_discrete" in capsys.readouterr().err
        assert not logs.exists()

    def test_the_agent_refuses_a_default_env_naming_the_space(self):
        """A bare StrategyGameEnv is flat_discrete; the agent failed on its first step with a shape error."""
        flat = _env(action_space_type="flat_discrete")
        agent = _agent(_env())
        for call in (
            lambda: agent.collect_rollout(flat, n_steps=4, **ROLLOUT),
            lambda: agent.collect_rollout_vec([flat], n_steps=4, **ROLLOUT),
            lambda: agent.evaluate(flat, n_episodes=1),
        ):
            with pytest.raises(ValueError, match=r"action_space_type='flat_discrete'.*action_space_type='multi_discrete'"):
                call()
        assert StrategyGameEnv(map_file=MAP, opponent="bot").action_space_type == "flat_discrete"

    def test_the_flat_settings_are_neither_read_nor_forwarded(self, script):
        consumed = script.consumed_config_fields("self")
        for name in ("max_flat_actions", "flat_action_version", "include_action_descriptors"):
            assert f"env.{name}" not in consumed
            assert f"env.{name}" in script.IGNORED_FIELD_HINTS
        # The space is read: refused unless multi_discrete, so a config that states it (the library
        # default is flat_discrete) is not told that it sets a field the run ignores.
        assert "env.action_space_type" in consumed
        kwargs = script.build_env_kwargs(script.parse_args([]))
        assert kwargs["action_space_type"] == "multi_discrete"
        assert not {"max_flat_actions", "flat_action_version", "include_action_descriptors", "per_turn_potential"} & set(
            kwargs
        )


# --------------------------------------------------------------------------
# The worker reward, and a policy that survives the default scales
# --------------------------------------------------------------------------


class TestRewardScales:
    def test_the_worker_reward_is_the_documented_sum(self):
        env = _env()
        agent = _agent(env)
        buf = agent.collect_rollout(
            env, n_steps=24, worker_reward_alpha=0.7, reward_scale=0.5, intrinsic_reward_scale=0.25, **ROLLOUT
        )
        # The buffer keeps both terms as scaled by the collector.
        np.testing.assert_allclose(buf.w_rewards, buf.w_intrinsic + 0.7 * buf.w_extrinsic, rtol=1e-5, atol=1e-5)

        # alpha weighs the env reward only: at 1 the goal reward is still paid in full.
        env = _env()
        agent = _agent(env)
        buf = agent.collect_rollout(
            env, n_steps=24, worker_reward_alpha=1.0, reward_scale=0.5, intrinsic_reward_scale=0.25, **ROLLOUT
        )
        assert np.abs(buf.w_intrinsic).max() > 0
        np.testing.assert_allclose(buf.w_rewards, buf.w_intrinsic + buf.w_extrinsic, rtol=1e-5, atol=1e-5)

    @staticmethod
    def _train(updates: int, **scales) -> tuple[list[dict], list]:
        env = _env()
        agent = _agent(env)
        losses, buffers = [], []
        for _ in range(updates):
            buf = agent.collect_rollout(env, n_steps=128, **ROLLOUT, **scales)
            losses.append(agent.update(buf, **{**UPDATE, "n_epochs": 4, "batch_size": 64}))
            buffers.append(buf)
        return losses, buffers

    def test_default_scales_keep_rewards_losses_and_the_policy_in_range(self):
        """Three updates on the real env at the library defaults.

        At the old defaults (1.0 for both scales) the same three updates
        see worker rewards of several hundred, value losses in the tens of
        thousands and gradient norms a thousand times the clip, and the
        worker's entropy starts to fall; the next test pins that down.
        """
        losses, buffers = self._train(3)
        assert max(float(np.abs(buf.w_rewards).max()) for buf in buffers) < 5.0
        assert max(float(np.abs(buf.m_rewards).max()) for buf in buffers) < 5.0
        assert max(item["worker_value_loss"] for item in losses) < 25.0
        assert max(item["manager_value_loss"] for item in losses) < 5.0
        # The env rejected none of the worker's actions, and the policy has not narrowed to one of them.
        assert sum(buf.invalid_actions for buf in buffers) == 0
        assert losses[-1]["worker_entropy"] > 0.5 * losses[0]["worker_entropy"]
        assert losses[-1]["manager_entropy"] > 0.5 * losses[0]["manager_entropy"]

    def test_the_old_default_scales_are_what_the_health_check_rejects(self):
        """The bounds above are not vacuous: unscaled rewards break every one of the magnitude checks."""
        losses, buffers = self._train(2, reward_scale=1.0, intrinsic_reward_scale=1.0)
        assert max(float(np.abs(buf.w_rewards).max()) for buf in buffers) > 50.0
        assert max(item["worker_value_loss"] for item in losses) > 500.0
        assert max(item["manager_value_loss"] for item in losses) > 500.0

    def test_health_warnings_name_a_collapse_and_nothing_else(self, script):
        first = {"worker_entropy": 2.0, "manager_entropy": 5.0}
        assert script.health_warnings({"worker_entropy": 1.2, "manager_entropy": 4.0}, first, 0.0) == {}

        found = script.health_warnings({"worker_entropy": 0.05, "manager_entropy": 4.0}, first, 0.0)
        assert list(found) == ["worker_entropy"]
        assert "reward_scale" in found["worker_entropy"]

        found = script.health_warnings({"worker_entropy": 1.9, "manager_entropy": 0.1}, first, 0.9)
        assert sorted(found) == ["invalid_action_rate", "manager_entropy"]
        assert "90%" in found["invalid_action_rate"]
        # No first update to compare against yet: nothing to say.
        assert script.health_warnings({"worker_entropy": 0.0}, {}, 0.0) == {}

    def test_a_gradient_norm_that_stays_far_above_the_clip_is_reported(self, script):
        """A worker that unlearned at 40 to 65 times the clip raised nothing."""

        def found(before, now, key="worker_grad_norm"):
            return script.health_warnings({key: now}, {}, 0.0, previous={key: before}, max_grad_norm=0.5)

        assert list(found(23.4, 30.6)) == ["worker_grad_norm"]
        assert list(found(23.4, 30.6, "manager_grad_norm")) == ["manager_grad_norm"]
        assert "23.4 and 30.6" in found(23.4, 30.6)["worker_grad_norm"]
        # One spike, or the ordinary clipping of a run that learns.
        assert found(0.6, 30.6) == found(30.6, 0.6) == found(0.9, 0.9) == {}
        assert script.health_warnings({"worker_grad_norm": 30.6}, {}, 0.0, max_grad_norm=0.5) == {}

    def test_the_gradient_warning_separates_the_default_scales_from_the_old_ones(self, script):
        for scales, expected in (({}, set()), ({"reward_scale": 1.0, "intrinsic_reward_scale": 1.0}, {"worker_grad_norm"})):
            losses, _ = self._train(2, **scales)
            found = script.health_warnings(losses[1], {}, 0.0, previous=losses[0], max_grad_norm=UPDATE["max_grad_norm"])
            assert expected <= found.keys() and (expected or not found)

    def test_a_run_records_the_gradient_warning(self, script, tmp_path):
        flags = ["--reward-scale", "1", "--intrinsic-reward-scale", "1", "--intrinsic-reward-form", "level"]
        run = script.run_feudal_rl(_args(script, tmp_path, *flags), argv=["t"])
        (warning,) = [text for text in _status(run.run_dir)["health_warnings"] if "worker_grad_norm" in text]
        assert warning.startswith("at 32 timesteps: worker_grad_norm was ")


# --------------------------------------------------------------------------
# The goal reward: progress towards the manager's goal, not the state itself
# --------------------------------------------------------------------------

STARTER = "maps/1v1/starter.csv"  # 6x6: the HQs are at (1, 1) and (4, 4)


def _scripted(agent, env, goal, *, seize: bool) -> None:
    """The manager always picks ``goal``; the worker walks a Warrior to the enemy HQ and seizes it, or stands on it."""
    (hq,) = [(t.x, t.y) for row in env.game_state.grid.tiles for t in row if t.type == "h" and t.player == 2]
    sample_goal, sample_action = agent.manager.sample_goal, agent.worker.sample_action_with_provider

    def distance(x, y):
        return abs(x - hq[0]) + abs(y - hq[1])

    def scripted_goal(features):
        _, log_prob, value = sample_goal(features)
        return torch.tensor([goal], dtype=torch.float32), log_prob, value

    def scripted_action(features, current_goal, provider):
        _, log_prob, value, masks = sample_action(features, current_goal, provider)
        legal = env.game_state.get_legal_actions(player=1)
        unit = next((u for u in env.game_state.units if u.player == 1), None)
        action = [5, 0, 0, 0, 0, 0]
        if unit is None:
            spawn = next((a for a in legal["create_unit"] if a["unit_type"] == "W"), None)
            if spawn:
                action = [0, 0, spawn["x"], spawn["y"], spawn["x"], spawn["y"]]
        elif distance(unit.x, unit.y) == 0:
            if seize and legal["seize"]:
                action = [3, 0, unit.x, unit.y, unit.x, unit.y]
        elif legal["move"]:
            to = min(legal["move"], key=lambda move: distance(move["to_x"], move["to_y"]))
            if distance(to["to_x"], to["to_y"]) < distance(unit.x, unit.y):
                action = [1, 0, unit.x, unit.y, to["to_x"], to["to_y"]]
        return torch.tensor([action]), log_prob, value, masks

    agent.manager.sample_goal, agent.worker.sample_action_with_provider = scripted_goal, scripted_action


class TestGoalReward:
    @staticmethod
    def _worker_return(form: str | None, goal, *, seize: bool) -> float:
        """The discounted worker return of one episode (at most 100 steps of it) at the default scales."""
        env = _env(map_file=STARTER, opponent="noop", max_steps=500, max_turns=None)
        agent = _agent(env)
        if form is not None:
            agent.intrinsic_reward_form = form
        _scripted(agent, env, goal, seize=seize)
        buf = agent.collect_rollout(env, n_steps=20 if seize else 100, **ROLLOUT)
        assert bool(buf.w_dones.any()) == seize
        assert getattr(buf, "end_reasons", None) == (["hq_capture"] if seize else [])
        assert buf.w_reached_goal.any()
        steps = int(buf.w_dones.argmax()) + 1 if seize else 100
        return float((buf.w_rewards[:steps] * ROLLOUT["gamma"] ** np.arange(steps)).sum())

    @pytest.mark.parametrize("goal_type", range(4))
    def test_capturing_the_goal_pays_more_than_standing_on_it(self, goal_type):
        """It paid less: the goal reward was paid in full on every step a unit stood on the goal, and a win ended it."""
        goal = (4, 4, goal_type)
        assert self._worker_return(None, goal, seize=True) > self._worker_return(None, goal, seize=False)

    def test_the_level_form_still_pays_what_old_checkpoints_were_trained_on(self):
        goal = (4, 4, 2)
        assert self._worker_return("level", goal, seize=False) > 5 * self._worker_return("level", goal, seize=True)

    def test_a_rollout_pays_the_change_of_the_potential_under_the_goal_of_the_step(self):
        """Also across a goal change (the next step uses the new goal on both sides) and an episode's end."""
        env = _env(map_file=STARTER, opponent="noop", max_steps=500, max_turns=None)
        agent = _agent(env)
        agent.manager_horizon = 3
        buf = agent.collect_rollout(env, n_steps=256, **ROLLOUT)
        obs = [{"grid": buf.w_obs_grid[t], "units": buf.w_obs_units[t]} for t in range(256)]
        assert buf.w_dones.any() and set(buf.end_reasons) == {"hq_capture"}
        for t in range(255):
            goal = buf.w_goals[t].astype(int)
            if buf.w_dones[t]:
                paid = buf.w_intrinsic[t] + 0.1 * goal_potential(obs[t], goal)
                # The final state's potential is 0; only a capture or a kill can have paid on top.
                assert any(paid == pytest.approx(0.1 * bonus, abs=1e-5) for bonus in (0.0, 6.0))
            else:
                expected = goal_progress_reward(obs[t], obs[t + 1], goal, 0.99, terminated=False)
                assert buf.w_intrinsic[t] == pytest.approx(0.1 * expected, abs=1e-5)

    @pytest.mark.parametrize(("seize", "paid"), [(True, 6.0 - 5.0), (False, 0.99 * 5.0 - 5.0)])
    def test_the_last_step_of_an_episode(self, seize, paid):
        """A capture pays its bonus and ends the potential; the step limit ends neither the game nor the potential."""
        env = _env(map_file=STARTER, opponent="noop", max_steps=500 if seize else 16, max_turns=None)
        agent = _agent(env)
        _scripted(agent, env, (4, 4, 2), seize=seize)
        buf = agent.collect_rollout(env, n_steps=20, **ROLLOUT)
        assert buf.end_reasons[0] == ("hq_capture" if seize else "max_steps_truncate")
        assert buf.w_intrinsic[int(buf.w_dones.argmax())] == pytest.approx(0.1 * paid, abs=1e-5)

    def test_staying_put_earns_nothing_and_events_pay_once(self):
        env = _env(map_file=STARTER, opponent="noop")
        empty, _ = env.reset(seed=0)

        def state(*, own=(), enemies=(), owned=()):
            units, grid = np.zeros_like(empty["units"]), np.zeros_like(empty["grid"])
            for x, y in own:
                units[y, x, NUM_UNIT_TYPES + 0] = 1.0
            for x, y in enemies:
                units[y, x, NUM_UNIT_TYPES + 1] = 1.0
            for x, y in owned:
                grid[y, x, NUM_TILE_TYPES + 0] = 1.0
            return {"units": units, "grid": grid}

        capture, attack, defend = np.array([4, 4, 2]), np.array([4, 4, 0]), np.array([4, 4, 1])
        there, away = state(own=[(4, 4)]), state(own=[(4, 2)])
        for goal in (capture, attack, defend, np.array([4, 4, 3])):
            assert goal_progress_reward(there, there, goal, 1.0, terminated=False) == 0.0
            assert goal_progress_reward(away, there, goal, 1.0, terminated=False) > 5.0
            # Leaving pays back what arriving earned.
            assert goal_progress_reward(there, away, goal, 1.0, terminated=False) == -goal_progress_reward(
                away, there, goal, 1.0, terminated=False
            )
            assert goal_progress_reward(there, there, goal, 1.0, terminated=True) == -goal_potential(there, goal)
        # Losing the last unit is no gain, however far away it was.
        assert goal_progress_reward(state(own=[(0, 0)]), state(), capture, 1.0, terminated=False) < 0

        captured = state(own=[(4, 4)], owned=[(4, 4)])
        assert goal_event_bonus(there, captured, capture) == 6.0
        assert goal_event_bonus(captured, captured, capture) == goal_event_bonus(there, captured, attack) == 0.0

        two, one = state(own=[(4, 4)], enemies=[(4, 3), (5, 4)]), state(own=[(4, 4)], enemies=[(4, 3)])
        assert goal_event_bonus(two, one, attack) == 3.0
        assert goal_event_bonus(one, two, attack) == goal_event_bonus(two, one, capture) == 0.0
        # An enemy that walked out of the goal's radius was not killed.
        assert goal_event_bonus(one, state(own=[(4, 4)], enemies=[(0, 0)]), attack) == 0.0

    def test_an_enemy_that_drops_out_of_sight_is_not_a_kill(self):
        """Under fog of war every step back from an enemy paid the kill bonus, with the enemy untouched."""
        env = _env(map_file="maps/1v1/center_mountains.csv", opponent="noop", fog_of_war=True)
        env.game_state.place_unit("W", 7, 1, 1)
        enemy = env.game_state.place_unit("W", 11, 1, 2)
        env.game_state.update_visibility()
        attack, enemies = np.array([11, 1, 0]), NUM_UNIT_TYPES + 1

        near = env.step(np.array([1, 0, 7, 1, 8, 1]))[0]
        env.step(np.array([5, 0, 0, 0, 0, 0]))
        back = env.step(np.array([1, 0, 8, 1, 7, 1]))[0]
        assert near["units"][1, 11, enemies] == 1.0 and not back["units"][..., enemies].any()
        assert enemy in env.game_state.units
        assert goal_event_bonus(near, back, attack) == 0.0

        # Gone from a cell that is still in sight: killed.
        killed = {**near, "units": near["units"].copy()}
        killed["units"][1, 11] = 0.0
        assert goal_event_bonus(near, killed, attack) == 3.0


# --------------------------------------------------------------------------
# Stopping: rollouts, updates and evaluations end early when asked
# --------------------------------------------------------------------------


def _stop_after(calls: int):
    seen = {"n": 0}

    def should_stop() -> bool:
        seen["n"] += 1
        return seen["n"] > calls

    return should_stop


class TestShouldStop:
    def test_a_stopped_rollout_is_partial_and_update_refuses_it(self):
        env = _env()
        agent = _agent(env)
        buf = agent.collect_rollout(env, n_steps=64, should_stop=_stop_after(5), **ROLLOUT)
        assert buf.partial
        assert len(buf.w_rewards) == 5
        with pytest.raises(ValueError, match="partial rollout"):
            agent.update(buf, **UPDATE)

        # The agent goes on from where the stop left it.
        full = agent.collect_rollout(env, n_steps=16, **ROLLOUT)
        assert not full.partial and len(full.w_rewards) == 16
        assert agent.update(full, **UPDATE)["worker_entropy"] > 0

    def test_a_stopped_vector_rollout_is_partial(self):
        envs = [_env(), _env()]
        agent = _agent(envs[0])
        buf = agent.collect_rollout_vec(envs, n_steps=64, should_stop=_stop_after(3), **ROLLOUT)
        assert buf.partial
        with pytest.raises(ValueError, match="partial rollout"):
            agent.update(buf, **UPDATE)
        full = agent.collect_rollout_vec(envs, n_steps=8, **ROLLOUT)
        assert not full.partial and len(full.w_rewards) == 16

    def test_a_stopped_update_ends_before_its_epochs_do(self, monkeypatch):
        env = _env()
        agent = _agent(env)
        buf = agent.collect_rollout(env, n_steps=64, **ROLLOUT)
        steps = []
        for optimizer in (agent.manager_optimizer, agent.worker_optimizer):
            monkeypatch.setattr(optimizer, "step", lambda *a, step=optimizer.step, **k: steps.append(1) or step(*a, **k))
        agent.update(buf, **{**UPDATE, "n_epochs": 4, "batch_size": 8}, should_stop=_stop_after(2))
        # Without the stop: 4 epochs of 8 worker minibatches, and the manager's.
        assert 0 < len(steps) <= 2

    def test_a_stopped_evaluation_returns_what_it_played(self):
        env = _env()
        agent = _agent(env)
        result = agent.evaluate(env, n_episodes=3, should_stop=_stop_after(4))
        assert result["episodes"] == 0


class TestEvaluate:
    def test_evaluation_leaves_the_rollout_state_and_the_modes_alone(self):
        """A mid-training evaluation used to reset the manager's goal and its step counter.

        The next rollout then continued the env episode it had been in with
        a goal picked for another state, and credited the open manager
        segment with it.
        """
        env = _env()
        agent = _agent(env)
        agent.manager_horizon = 7
        agent.collect_rollout(env, n_steps=10, **ROLLOUT)
        goal, counter = agent.current_goal.clone(), agent.goal_step_counter
        assert counter == 10 % 7
        modules = [m for m in vars(agent).values() if isinstance(m, torch.nn.Module)]
        assert modules
        for module in modules:
            module.train()

        agent.evaluate(_env(), n_episodes=1)

        assert torch.equal(agent.current_goal, goal)
        assert agent.goal_step_counter == counter
        assert all(module.training for module in modules)

    def test_evaluation_reports_lengths_and_rejected_actions(self):
        env = _env(max_steps=30)
        agent = _agent(env)
        result = agent.evaluate(env, n_episodes=2)
        assert result["episodes"] == 2
        assert 0 < result["mean_length"] <= 30
        # Every stage of the worker's action is drawn under its mask.
        assert result["invalid_action_rate"] == 0.0
        assert 0.0 <= result["win_rate"] <= 1.0


class TestBestModelSelection:
    """best_feudal.pt was picked on the greedy policy from one seat, which can be stuck at 0 wins while the
    policy PPO trains wins every game."""

    @staticmethod
    def _evals(monkeypatch, sampled: list[float], greedy: list[float]) -> list[tuple[bool, list[int], int]]:
        """``evaluate`` returns these win rates in turn; the calls' (deterministic, seats, episodes per seat)."""
        calls, scores = [], {False: iter(sampled), True: iter(greedy)}

        def evaluate(agent, env, n_episodes=10, should_stop=None, *, deterministic=True, seats=None):
            calls.append((deterministic, seats, n_episodes))
            rate = next(scores[deterministic])
            seat = {"wins": 0, "losses": 0, "draws": 0, "win_rate": rate, "draw_rate": 0.0, "loss_rate": 1 - rate}
            result = dict.fromkeys(("mean_reward", "std_reward", "mean_length", "invalid_action_rate"), 0.0)
            return {**result, "win_rate": rate, "by_seat": {str(s): seat for s in seats}}

        monkeypatch.setattr(FeudalRLAgent, "evaluate", evaluate)
        return calls

    @staticmethod
    def _best(run) -> dict:
        saved = torch.load(run.run_dir / "best_model" / "best_feudal.pt", map_location="cpu", weights_only=True)
        return saved["training_state"]

    def test_the_sampled_policy_selects_and_the_greedy_one_is_reported(self, script, tmp_path, monkeypatch, capsys):
        config = tmp_path / "seats.yaml"
        config.write_text("env:\n  agent_seat: random\n")
        calls = self._evals(monkeypatch, sampled=[0.5, 0.25], greedy=[0.0, 1.0])
        args = _args(script, tmp_path, "--config", str(config), "--eval-freq", "16")
        run = script.run_feudal_rl(args, argv=["t"])
        assert calls == [(False, [1, 2], 1), (True, [1, 2], 1)] * 2
        best = self._best(run)
        assert (best["total_timesteps"], best["best_eval_win_rate"]) == (16, 0.5)
        out = capsys.readouterr().out
        assert "sampled reward=0.0 win_rate=0.50 (seat1=0W/0D/0L seat2=0W/0D/0L)" in out
        assert "greedy  reward=0.0 win_rate=1.00" in out

    def test_the_eval_settings_of_a_config_are_followed(self, script, tmp_path, monkeypatch):
        config = tmp_path / "greedy.yaml"
        config.write_text("eval:\n  eval_deterministic: true\n  eval_both_modes: false\n  eval_seats: [2]\n")
        calls = self._evals(monkeypatch, sampled=[], greedy=[0.5])
        script.run_feudal_rl(_args(script, tmp_path, "--strict", "--config", str(config)), argv=["t"])
        assert calls == [(True, [2], 1)]

    def test_a_resume_against_another_opponent_starts_the_best_score_over(self, script, tmp_path, monkeypatch):
        """A run that won every game against noop never saved a best model against the opponent that followed."""
        self._evals(monkeypatch, sampled=[1.0, 0.25, 0.25], greedy=[0.0] * 3)
        first = script.run_feudal_rl(_args(script, tmp_path, "--opponent", "noop"), argv=["t"])
        resume = ["--resume", str(first.run_dir / "final_model.pt"), "--total-timesteps", "48"]

        same = script.run_feudal_rl(_args(script, tmp_path, *resume, "--opponent", "noop"), argv=["t"])
        assert not (same.run_dir / "best_model" / "best_feudal.pt").exists()
        other = script.run_feudal_rl(_args(script, tmp_path, *resume, "--opponent", "random"), argv=["t"])
        best = self._best(other)
        assert (best["best_eval_win_rate"], best["best_eval_on"]["opponent"]) == (0.25, "random")


# --------------------------------------------------------------------------
# Checkpoints carry the env settings an opponent must play under
# --------------------------------------------------------------------------


class TestEnvSettings:
    def test_a_checkpoint_records_and_restores_the_training_envs_settings(self, tmp_path):
        env = _env(gold_scale=500.0, max_actions_per_turn=7)
        agent = _agent(env)
        agent.collect_rollout(env, n_steps=4, **ROLLOUT)
        assert agent.env_settings == env_settings_of(env)
        assert agent.env_settings["gold_scale"] == 500.0 and agent.env_settings["max_actions_per_turn"] == 7

        path = tmp_path / "agent.pt"
        agent.save_checkpoint(str(path))
        hyperparams = torch.load(path, map_location="cpu", weights_only=True)["hyperparams"]
        assert {key: hyperparams[key] for key in agent.env_settings} == agent.env_settings

        other = _agent(_env())
        other.load_checkpoint(str(path))
        assert other.env_settings == agent.env_settings

        # ModelBot builds the opponent's observation from them.
        bot = ModelBot(GameState(FileIO.load_map(MAP), num_players=2), player=2, model_path=str(path))
        assert bot._observation_scales["gold_scale"] == 500.0
        assert bot._max_actions_per_turn == 7

    def test_a_checkpoint_without_them_still_loads(self, tmp_path):
        env = _env()
        agent = _agent(env)
        path = tmp_path / "agent.pt"
        agent.save_checkpoint(str(path))  # no rollout yet: nothing known about an env
        hyperparams = torch.load(path, map_location="cpu", weights_only=True)["hyperparams"]
        assert not set(ENV_SETTING_KEYS) & set(hyperparams)
        other = _agent(env)
        other.env_settings = {"gold_scale": 1.0}
        other.load_checkpoint(str(path))
        assert other.env_settings == {}

    def test_non_finite_weights_are_detected(self):
        agent = _agent(_env())
        assert agent.has_finite_weights()
        with torch.no_grad():
            next(agent.worker.parameters()).view(-1)[0] = float("nan")
        assert not agent.has_finite_weights()


# --------------------------------------------------------------------------
# Self-play: the opponent is the agent, it acts, and nothing stands in for it
# --------------------------------------------------------------------------


class TestSnapshotPool:
    def test_an_empty_pool_raises_instead_of_fielding_another_bot(self, script, tmp_path):
        pool = script.SnapshotPool(tmp_path, 2)
        with pytest.raises(RuntimeError, match="snapshot pool is empty"):
            pool.factory(0)(GameState(FileIO.load_map(MAP), num_players=2), 2)

    def test_the_pool_keeps_the_newest_snapshots_and_their_files(self, script, tmp_path):
        agent = _agent(_env())
        pool = script.SnapshotPool(tmp_path, 2)
        paths = [pool.add(agent, step) for step in (0, 100, 200)]
        assert [path for path, _ in pool.snapshots] == [paths[2], paths[1]]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["opp_100.pt", "opp_200.pt"]

    def test_an_opponent_plays_stochastically_under_the_learners_env_settings(self, script, tmp_path):
        env = _env(gold_scale=500.0, turn_scale=40.0, max_actions_per_turn=3)
        agent = _agent(env)
        agent.env_settings = env_settings_of(env)
        pool = script.SnapshotPool(tmp_path, 2)
        pool.add(agent, 0)
        game_state = GameState(FileIO.load_map(MAP), num_players=2)
        bot = pool.factory(0)(game_state, 2)

        assert isinstance(bot, ModelBot) and bot.feudal_agent is not None
        assert bot.deterministic is False
        assert bot._observation_scales["gold_scale"] == 500.0
        assert bot._observation_scales["turn_scale"] == 40.0
        assert bot._max_actions_per_turn == 3

        # It takes a turn: legal actions only, no more of them than the env allows the learner.
        game_state.end_turn()
        executed = []
        execute = bot._execute_action
        bot._execute_action = lambda action: executed.append(execute(action)) or executed[-1]
        bot.take_turn()
        assert executed and all(executed)
        assert bot.turn_errors == 0
        assert game_state.current_player == 1 or game_state.game_over

    def test_turn_errors_are_counted_across_the_opponents_of_a_slot(self, script, tmp_path):
        agent = _agent(_env())
        pool = script.SnapshotPool(tmp_path, 1)
        pool.add(agent, 0)
        build = pool.factory(0)
        first = build(GameState(FileIO.load_map(MAP), num_players=2), 2)
        first.turn_errors = 2
        assert pool.turn_errors == 2
        second = build(GameState(FileIO.load_map(MAP), num_players=2), 2)  # the slot's next episode
        second.turn_errors = 1
        assert pool.turn_errors == 3


class TestSelfPlayRun:
    def test_the_opponent_takes_real_turns_in_every_env(self, script, tmp_path, monkeypatch):
        """--opponent self with --n-envs 2: each env's opponent is a sampling snapshot of the agent that acts."""
        executed: list[tuple[int, bool]] = []
        bots: list[ModelBot] = []
        execute = ModelBot._execute_action
        init = ModelBot.__init__

        def spy_init(self, *args, **kwargs):
            init(self, *args, **kwargs)
            bots.append(self)

        def spy_execute(self, action):
            valid = execute(self, action)
            executed.append((id(self), bool(valid)))
            return valid

        monkeypatch.setattr(ModelBot, "__init__", spy_init)
        monkeypatch.setattr(ModelBot, "_execute_action", spy_execute)

        args = _args(script, tmp_path, "--opponent", "self", "--n-envs", "2", "--eval-opponent", "noop")
        run = script.run_feudal_rl(args, argv=["train_feudal_rl.py"])

        assert (run.status, run.exit_code) == ("completed", 0)
        assert bots and all(bot.feudal_agent is not None and bot.deterministic is False for bot in bots)
        assert all(bot.turn_errors == 0 for bot in bots)
        acting = {bot_id for bot_id, _ in executed}
        # Both rollout envs got an opponent of their own, and what they did was legal.
        assert len(acting) >= 2
        assert all(valid for _, valid in executed)
        assert list((run.run_dir / "snapshots").glob("opp_*.pt"))

        # A later evaluation of the saved model reads this run's env settings,
        # with the scripted eval opponent in place of 'self'.
        settings, record = recorded_env_kwargs(run.run_dir / "final_model.pt")
        assert record == run.run_dir / "config.json"
        assert settings["opponent"] == "noop"
        assert (settings["map_file"], settings["max_steps"], settings["max_turns"]) == (MAP, 24, 6)

    def test_an_opponent_that_fails_its_turns_fails_the_run(self, script, tmp_path, monkeypatch):
        """ModelBot ends a turn that raised and goes on; the run used to train on against that no-op."""

        def broken(self, obs):
            raise ValueError("opponent cannot act")

        monkeypatch.setattr(ModelBot, "_predict_feudal", broken)
        args = _args(script, tmp_path, "--opponent", "self", "--eval-opponent", "noop")
        with pytest.raises(RuntimeError, match="self-play opponent failed"):
            script.run_feudal_rl(args, argv=["train_feudal_rl.py"])
        (run_dir,) = (tmp_path / "logs").iterdir()
        assert _status(run_dir)["status"] == "failed"
        assert not (run_dir / "final_model.pt").exists()


# --------------------------------------------------------------------------
# A run's directory: records, crashes, stop signals, resume
# --------------------------------------------------------------------------


class TestGeneratedMap:
    def test_every_env_of_a_run_without_a_map_file_plays_the_run_seeds_map(self, script, tmp_path):
        """The rollout envs and the eval env each generated an unseeded map of their own."""
        no_map = [a for a in TINY if a not in ("--map-file", MAP)]
        args = script.parse_args([*no_map, "--seed", "7", "--log-dir", str(tmp_path / "logs")])
        env_kwargs = script.build_env_kwargs(args)
        assert env_kwargs["map_file"] is None and env_kwargs["map_seed"] == 7

        reference = StrategyGameEnv(map_file=None, map_seed=7).initial_map_data.values.tolist()
        # Built as _train builds the training env, the eval env and a vectorized rollout env.
        envs = [
            script._make_strategy_env(args, seed=args.seed),
            script._make_strategy_env(args, seed=args.seed + 10_000, opponent=args.eval_opponent, opponent_kwargs=None),
            script._make_strategy_env(args, seed=args.seed + 1),
        ]
        assert [env.initial_map_data.values.tolist() for env in envs] == [reference] * 3
        assert script._run_record(args)["env_kwargs"]["map_seed"] == 7

    def test_a_map_file_needs_no_map_seed(self, script, tmp_path):
        assert "map_seed" not in script.build_env_kwargs(_args(script, tmp_path, "--seed", "7"))

    @staticmethod
    def _map_notes(args) -> list[tuple[int, str]]:
        return [(level, message) for level, message in args._resume_notes if "map" in message]

    def test_a_resume_keeps_the_generated_map_its_checkpoint_trained_on(self, script, tmp_path, monkeypatch):
        """A resume without the run's --seed trained on the new seed's map, without a word; self-play kept its map."""
        saved: dict[str, Any] = {}

        def save_checkpoint(agent, path, training_state=None):
            # A 20x20 map's networks make a checkpoint of some 170 MB: keep only what a resume reads
            # (parse_args checks that the three networks' entries are there; their weights are not read).
            saved[Path(path).name] = training_state
            torch.save({**_NO_WEIGHTS, "training_state": training_state}, path)

        monkeypatch.setattr(FeudalRLAgent, "save_checkpoint", save_checkpoint)
        no_map = [a for a in TINY if a not in ("--map-file", MAP)]
        args = script.parse_args([*no_map, "--seed", "7", "--log-dir", str(tmp_path / "first")])
        final = script.run_feudal_rl(args, argv=["train_feudal_rl.py"]).run_dir / "final_model.pt"
        assert saved["final_model.pt"]["map_seed"] == 7

        resumed = script.parse_args([*no_map, "--resume", str(final), "--log-dir", str(tmp_path / "logs")])
        assert resumed.seed == 0 and script.build_env_kwargs(resumed)["map_seed"] == 7
        assert script._run_record(resumed)["env_kwargs"]["map_seed"] == 7
        ((level, message),) = self._map_notes(resumed)
        assert level == logging.WARNING
        assert f"map_seed 7, recorded in {final}), not the one this run's seed 0 would generate" in message

        again = script.parse_args([*no_map, "--seed", "7", "--resume", str(final), "--log-dir", str(tmp_path / "logs")])
        assert script.build_env_kwargs(again)["map_seed"] == 7 and self._map_notes(again) == []

        # A map file wins, from the command line or from the --config file.
        config = tmp_path / "feudal.yaml"
        config.write_text(f"env:\n  map_file: {MAP}\n", encoding="utf-8")
        for on_a_map in (
            _args(script, tmp_path, "--resume", str(final)),
            script.parse_args([*no_map, "--config", str(config), "--resume", str(final), "--log-dir", str(tmp_path)]),
        ):
            assert "map_seed" not in script.build_env_kwargs(on_a_map) and self._map_notes(on_a_map) == []

    def test_a_checkpoint_without_a_recorded_map_seed(self, script, tmp_path):
        """One saved before map seeds were recorded: its run's config.json says, else the run seed's map, with a note."""
        no_map = [a for a in TINY if a not in ("--map-file", MAP)]
        state = script._make_training_state(32, 0.0, 0.0, 32, 0)  # as the trainer of the base commit saved it
        loose = tmp_path / "final_model.pt"
        torch.save({**_NO_WEIGHTS, "training_state": state}, loose)
        args = script.parse_args([*no_map, "--seed", "3", "--resume", str(loose), "--log-dir", str(tmp_path / "logs")])
        assert script.build_env_kwargs(args)["map_seed"] == 3
        ((level, message),) = self._map_notes(args)
        assert level == logging.INFO and "does not record a generated map" in message

        run_dir = tmp_path / "feudal_rl_20261219T193324Z_s5"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps({"seed": 5, "env_kwargs": {"map_seed": 5}}), encoding="utf-8")
        checkpoint = run_dir / "checkpoints" / "feudal_32.pt"
        torch.save({**_NO_WEIGHTS, "training_state": state}, checkpoint)
        assert script.recorded_map_seed(checkpoint) == (5, str(run_dir / "config.json"))
        args = script.parse_args([*no_map, "--resume", str(checkpoint), "--log-dir", str(tmp_path / "logs")])
        assert script.build_env_kwargs(args)["map_seed"] == 5


# What the trainer of the base commit (8d9b90e) recorded in config.json: a
# bare vars(args), at the reward scales that were then the defaults.
OLD_RECORD = {
    "mode": "feudal", "autoregressive_worker": True, "use_action_masking": False, "config": None, "resume": None,
    "map_file": MAP, "seed": 4, "manager_horizon": 10, "worker_reward_alpha": 0.5, "reward_scale": 1.0,
    "intrinsic_reward_scale": 1.0,
}  # fmt: skip


@pytest.fixture(scope="module")
def old_scale_run(script, tmp_path_factory):
    """(a run's final model saved by this trainer, a checkpoint as a run recorded at the old 1.0 / 1.0 scales left it).

    Both trained at 1.0 / 1.0. The second carries no reward settings of its
    own: only the config.json of its run directory says what they were.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        base = tmp_path_factory.mktemp("old_scale_run")
        args = script.parse_args(
            [*TINY, "--reward-scale", "1.0", "--intrinsic-reward-scale", "1.0", "--log-dir", str(base / "new")]
        )
        final = script.run_feudal_rl(args, argv=["train_feudal_rl.py"]).run_dir / "final_model.pt"
    finally:
        torch.set_num_threads(threads)
    state = torch.load(final, map_location="cpu", weights_only=True)
    del state["training_state"]["reward_settings"], state["hyperparams"]["intrinsic_reward_form"]
    run_dir = base / "old" / "feudal_rl_20261219_080605"
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.save(state, run_dir / "checkpoints" / "feudal_32.pt")
    (run_dir / "config.json").write_text(json.dumps(OLD_RECORD), encoding="utf-8")
    return final, run_dir / "checkpoints" / "feudal_32.pt"


def _notes(args) -> dict[str, tuple[int, str]]:
    """``args._resume_notes`` by the setting each is about (named as a field or as a flag)."""
    names = ("intrinsic_reward_form", "intrinsic_reward_scale", "worker_reward_alpha", "reward_scale")

    def about(message: str) -> str:
        return next(name for name in names if name in message or "--" + name.replace("_", "-") in message)

    return {about(message): (level, message) for level, message in args._resume_notes}


class TestResumeKeepsTheRewardSettings:
    """The default scales changed (1.0 / 1.0 -> 0.001 / 0.1): a resume with the command that started a run
    trained its value heads on against targets 1000x smaller, without a word."""

    def test_a_run_recorded_at_the_old_scales_continues_at_them(self, script, old_scale_run, tmp_path, caplog):
        _, old = old_scale_run
        args = _args(script, tmp_path, "--resume", str(old), "--total-timesteps", "48")
        assert (args.reward_scale, args.intrinsic_reward_scale, args.worker_reward_alpha) == (1.0, 1.0, 0.5)
        assert (args._cfg.feudal.reward_scale, args._cfg.feudal.intrinsic_reward_scale) == (1.0, 1.0)
        notes = _notes(args)
        assert notes.keys() == {"reward_scale", "intrinsic_reward_scale", "intrinsic_reward_form"}
        assert notes["reward_scale"][0] == logging.INFO
        assert f"1.0 (recorded in {old.parent.parent / 'config.json'}), not the default 0.001" in notes["reward_scale"][1]

        with caplog.at_level("INFO"):
            run = script.run_feudal_rl(args, argv=["train_feudal_rl.py"])
        assert run.status == "completed"
        assert "Keeping the reward_scale the resumed checkpoint was trained with, 1.0" in caplog.text
        record = json.loads((run.run_dir / "config.json").read_text())
        assert (record["reward_scale"], record["config"]["feudal"]["intrinsic_reward_scale"]) == (1.0, 1.0)
        assert record["resume"]["recorded_reward_settings"] == {
            "source": str(old.parent.parent / "config.json"),
            "worker_reward_alpha": 0.5,
            "reward_scale": 1.0,
            "intrinsic_reward_scale": 1.0,
            "intrinsic_reward_form": "level",
        }
        final = torch.load(run.run_dir / "final_model.pt", map_location="cpu", weights_only=True)
        # Recorded in the checkpoint from now on: it no longer depends on its run directory.
        assert final["training_state"]["reward_settings"] == {
            "worker_reward_alpha": 0.5,
            "reward_scale": 1.0,
            "intrinsic_reward_scale": 1.0,
        }

    def test_a_flag_on_the_command_line_wins_with_a_warning_naming_both(self, script, old_scale_run, tmp_path):
        _, old = old_scale_run
        args = _args(script, tmp_path, "--resume", str(old), "--reward-scale", "0.001")
        assert (args.reward_scale, args.intrinsic_reward_scale) == (0.001, 1.0)
        level, message = _notes(args)["reward_scale"]
        assert level == logging.WARNING and message.startswith("--reward-scale 0.001 differs from the 1.0")

    def test_a_config_files_value_gives_way_too(self, script, old_scale_run, tmp_path):
        """The shipped configs/feudal/feudal_rl.yaml changed from 1.0 to 0.001 as well."""
        _, old = old_scale_run
        config = tmp_path / "feudal.yaml"
        config.write_text("feudal:\n  reward_scale: 0.001\n", encoding="utf-8")
        args = _args(script, tmp_path, "--config", str(config), "--resume", str(old))
        assert args.reward_scale == 1.0
        level, message = _notes(args)["reward_scale"]
        assert level == logging.WARNING and "not the --config file's 0.001; pass --reward-scale" in message

    def test_a_checkpoint_of_this_trainer_carries_its_own(self, script, old_scale_run, tmp_path):
        final, _ = old_scale_run
        assert script.recorded_reward_settings(final) == (
            {"worker_reward_alpha": 0.5, "reward_scale": 1.0, "intrinsic_reward_scale": 1.0},
            str(final),
        )
        loose = tmp_path / "copied.pt"  # away from its run directory
        loose.write_bytes(final.read_bytes())
        assert _args(script, tmp_path, "--resume", str(loose)).reward_scale == 1.0

    def test_a_checkpoint_that_records_nothing_continues_with_a_warning(self, script, old_scale_run, tmp_path):
        _, old = old_scale_run
        loose = tmp_path / "feudal_32.pt"
        loose.write_bytes(old.read_bytes())
        args = _args(script, tmp_path, "--resume", str(loose))
        assert (args.reward_scale, args.intrinsic_reward_scale) == (0.001, 0.1)
        _, (level, message) = args._resume_notes  # the first is about the goal reward's form
        assert level == logging.WARNING and "does not record the reward scales it was trained with" in message
        assert "reward_scale=0.001" in message and "intrinsic_reward_scale=0.1" in message

    def test_a_checkpoint_continues_on_the_goal_reward_it_was_trained_with(self, script, old_scale_run, tmp_path):
        """One that names no form is from before there was a choice: "level", also away from its run directory."""
        final, old = old_scale_run
        loose = tmp_path / "loose.pt"
        loose.write_bytes(old.read_bytes())
        for path in (old, loose):
            args = _args(script, tmp_path, "--resume", str(path), "--total-timesteps", "48")
            assert (args.intrinsic_reward_form, args._cfg.feudal.intrinsic_reward_form) == ("level", "level")
            assert _notes(args)["intrinsic_reward_form"][0] == logging.INFO
        run_dir = script.run_feudal_rl(args, argv=["train_feudal_rl.py"]).run_dir
        assert json.loads((run_dir / "config.json").read_text())["intrinsic_reward_form"] == "level"
        # Named from now on, and still kept.
        resumed = run_dir / "final_model.pt"
        assert script.recorded_reward_form(resumed) == "level"
        assert _args(script, tmp_path, "--resume", str(resumed)).intrinsic_reward_form == "level"

        args = _args(
            script, tmp_path, "--resume", str(resumed), "--intrinsic-reward-form", "potential", "--total-timesteps", "64"
        )
        assert _notes(args)["intrinsic_reward_form"][0] == logging.WARNING
        switched = script.run_feudal_rl(args, argv=["train_feudal_rl.py"]).run_dir / "final_model.pt"
        assert script.recorded_reward_form(switched) == "potential"

        assert _args(script, tmp_path, "--resume", str(final)).intrinsic_reward_form == "potential"

    @staticmethod
    def _spy_updates(monkeypatch) -> list[tuple[list[float], int]]:
        """Every update's (LR per param group, manager horizon)."""
        seen = []
        update = FeudalRLAgent.update

        def spy(agent, *args, **kwargs):
            groups = [*agent.worker_optimizer.param_groups, *agent.manager_optimizer.param_groups]
            seen.append(([group["lr"] for group in groups], agent.manager_horizon))
            return update(agent, *args, **kwargs)

        monkeypatch.setattr(FeudalRLAgent, "update", spy)
        return seen

    def test_the_learning_rates_and_the_horizon_are_the_flags_or_the_checkpoints(self, script, tmp_path, monkeypatch):
        """Loading the checkpoint put its own values back over the flags, and config.json recorded the flags."""
        seen = self._spy_updates(monkeypatch)
        first = ["--learning-rate", "1e-4", "--worker-lr-scale", "0.3", "--manager-lr-scale", "2", "--manager-horizon", "4"]
        final = script.run_feudal_rl(_args(script, tmp_path, *first), argv=["t"]).run_dir / "final_model.pt"
        trained = ([1e-4, 1e-4 * 0.3, 2e-4], 4)
        assert seen == [trained] * 2
        seen.clear()

        def resume(*flags):
            args = _args(script, tmp_path, "--resume", str(final), "--total-timesteps", "48", *flags)
            return json.loads((script.run_feudal_rl(args, argv=["t"]).run_dir / "config.json").read_text()), args

        # No flag: the checkpoint's, and config.json says so.
        record, args = resume()
        assert seen.pop() == trained
        kept = {"learning_rate": 1e-4, "worker_lr_scale": 0.3, "manager_lr_scale": 2.0, "manager_horizon": 4}
        assert {key: record[key] for key in kept} == record["resume"]["recorded_training_settings"] == kept
        assert (record["config"]["ppo"]["learning_rate"], record["config"]["feudal"]["manager_horizon"]) == (1e-4, 4)
        assert all(level == logging.INFO for level, _ in args._resume_notes)

        # A flag: that one, the rest the checkpoint's.
        record, args = resume("--learning-rate", "5e-5", "--manager-horizon", "6")
        assert seen.pop() == ([5e-5, 5e-5 * 0.3, 1e-4], 6)
        assert (record["learning_rate"], record["worker_lr_scale"], record["manager_horizon"]) == (5e-5, 0.3, 6)
        assert [level for level, _ in args._resume_notes].count(logging.WARNING) == 2
        assert resume("--worker-lr-scale", "1", "--manager-lr-scale", "0.5")[0]["worker_lr_scale"] == 1.0
        assert seen.pop() == ([1e-4, 1e-4, 5e-5], 4)

    def test_a_scheduled_learning_rate_resumes_from_its_base(self, script, tmp_path, monkeypatch):
        """The checkpoint of an annealed run holds the LR of its last update beside the base it was scaled from."""
        flags = ["--learning-rate", "1e-3", "--lr-schedule", "linear"]
        final = script.run_feudal_rl(_args(script, tmp_path, *flags), argv=["t"]).run_dir / "final_model.pt"
        assert script.recorded_training_settings(final)["learning_rate"] == 1e-3
        saved = torch.load(final, map_location="cpu", weights_only=True)
        assert saved["worker_optimizer"]["param_groups"][0]["lr"] == pytest.approx(5e-4)
        # A checkpoint without optimizer state or hyperparams names none of them.
        torch.save({**_NO_WEIGHTS}, tmp_path / "bare.pt")
        assert script.recorded_training_settings(tmp_path / "bare.pt") == {}

    def test_the_agents_own_load_restores_the_form(self, old_scale_run):
        final, old = old_scale_run
        for path, form in ((final, "potential"), (old, "level")):
            agent = _agent(_env())
            agent.load_checkpoint(str(path))
            assert agent.intrinsic_reward_form == form

    def test_a_file_that_is_not_a_feudal_checkpoint_is_a_usage_error(self, script, tmp_path, capsys):
        """It used to create the run directory, record a failed run and exit 1 with an UnpicklingError traceback."""
        junk = tmp_path / "junk.pt"
        junk.write_bytes(b"not a checkpoint")
        other = tmp_path / "other.pt"
        torch.save({"model_state_dict": {}}, other)  # loads, but is not this trainer's
        logs = tmp_path / "logs"
        for path, why in ((junk, "Unpickl|load"), (other, "not a feudal checkpoint")):
            with pytest.raises(SystemExit) as stop:
                script.main([*TINY, "--log-dir", str(logs), "--resume", str(path)])
            assert stop.value.code == 2
            err = capsys.readouterr().err
            assert re.match(rf"\S+: error: --resume {re.escape(str(path))}: ", err) and len(err.splitlines()) == 1
            assert re.search(why, err) and "Traceback" not in err
        assert not logs.exists()

    def test_a_file_that_does_not_load_keeps_the_settings_with_a_warning(self, script, tmp_path):
        """Called on its own (parse_args refuses such a file first), the reward-settings reader only warns."""
        args = _args(script, tmp_path, "--reward-scale", "0.01")
        junk = tmp_path / "junk.pt"
        junk.write_bytes(b"not a checkpoint")
        args.resume = str(junk)
        script.follow_resume_reward_settings(args, None)
        assert (args.reward_scale, args.intrinsic_reward_scale) == (0.01, 0.1)
        assert args._resume_reward_settings is None
        ((level, message),) = args._resume_notes
        assert level == logging.WARNING and f"could not read the reward settings {junk} was trained with" in message
        assert "continuing with worker_reward_alpha=0.5, reward_scale=0.01, intrinsic_reward_scale=0.1" in message


class TestRunDirectory:
    def test_two_runs_with_one_seed_get_two_directories_and_the_same_weights(self, script, tmp_path):
        """Same second, same seed: the timestamp-only name made the second run write into the first's directory."""
        runs = [script.run_feudal_rl(_args(script, tmp_path, "--seed", "4"), argv=["train_feudal_rl.py"]) for _ in range(2)]
        first, second = (run.run_dir for run in runs)
        assert first != second and first.parent == second.parent == tmp_path / "logs"
        # ``_2`` on the second when both started within one second.
        assert all(re.fullmatch(r"feudal_rl_\d{8}T\d{6}Z_s4(_2)?", run_dir.name) for run_dir in (first, second))

        states = [torch.load(d / "final_model.pt", map_location="cpu", weights_only=True) for d in (first, second)]
        tensors = [
            {
                f"{part}.{k}": v
                for part, sd in state.items()
                if isinstance(sd, dict)
                for k, v in sd.items()
                if torch.is_tensor(v)
            }
            for state in states
        ]
        assert tensors[0] and tensors[0].keys() == tensors[1].keys()
        assert all(torch.equal(tensors[0][key], tensors[1][key]) for key in tensors[0])

        status = _status(first)
        assert (status["status"], status["model"]) == ("completed", "final_model.pt")
        assert (status["total_timesteps"], status["trained_timesteps"], status["start_timesteps"]) == (32, 32, 0)
        assert not (first / "interrupted_model.pt").exists()

        config = json.loads((first / "config.json").read_text())
        assert config["env_kwargs"]["map_file"] == MAP and config["env_kwargs"]["gamma"] == config["gamma"]
        assert config["config"]["algorithm"] == "feudal"
        assert (config["reward_scale"], config["intrinsic_reward_scale"]) == (0.001, 0.1)
        assert "provenance" in config
        settings, record = recorded_env_kwargs(first / "best_model" / "best_feudal.pt")
        assert record == first / "config.json" and settings["opponent"] == "bot"

    def test_the_record_is_written_before_anything_is_built(self, script, tmp_path, monkeypatch):
        def no_env(args, **kwargs):
            raise OSError("no such map")

        monkeypatch.setattr(script, "_make_strategy_env", no_env)
        with pytest.raises(OSError, match="no such map"):
            script.run_feudal_rl(_args(script, tmp_path), argv=["train_feudal_rl.py"])
        (run_dir,) = (tmp_path / "logs").iterdir()
        assert json.loads((run_dir / "config.json").read_text())["env_kwargs"]["map_file"] == MAP
        status = _status(run_dir)
        assert status["status"] == "failed" and "OSError" in json.dumps(status)

    def test_a_run_that_raises_saves_no_final_model(self, script, tmp_path, monkeypatch):
        """The final save sat in a bare ``finally``: a crashed run left a final_model.pt like a finished one's."""
        update = FeudalRLAgent.update
        calls = []

        def failing(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("update blew up")
            return update(self, *args, **kwargs)

        monkeypatch.setattr(FeudalRLAgent, "update", failing)
        with pytest.raises(RuntimeError, match="update blew up"):
            script.run_feudal_rl(_args(script, tmp_path), argv=["train_feudal_rl.py"])
        (run_dir,) = (tmp_path / "logs").iterdir()
        assert not list(run_dir.glob("*.pt"))
        status = _status(run_dir)
        assert status["status"] == "failed" and "RuntimeError" in json.dumps(status)
        # The first update's steps were trained on; the second rollout's were collected too.
        assert status["total_timesteps"] == 32 and "model" not in status

    def test_weights_that_went_non_finite_fail_the_run_and_are_not_saved(self, script, tmp_path, monkeypatch):
        update = FeudalRLAgent.update

        def poisoning(self, *args, **kwargs):
            losses = update(self, *args, **kwargs)
            with torch.no_grad():
                next(self.worker.parameters()).view(-1)[0] = float("nan")
            return losses

        monkeypatch.setattr(FeudalRLAgent, "update", poisoning)
        with pytest.raises(FloatingPointError, match="NaN or inf"):
            script.run_feudal_rl(_args(script, tmp_path), argv=["train_feudal_rl.py"])
        (run_dir,) = (tmp_path / "logs").iterdir()
        assert not list(run_dir.rglob("*.pt"))
        assert _status(run_dir)["status"] == "failed"

    def test_a_stop_signal_mid_rollout_saves_an_interrupted_model_and_resume_continues(self, script, tmp_path, monkeypatch):
        """SIGTERM during the second rollout: its steps are dropped, the first update's weights are saved."""
        collect = FeudalRLAgent.collect_rollout
        calls = []

        def signalled(self, env, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            return collect(self, env, *args, **kwargs)

        monkeypatch.setattr(FeudalRLAgent, "collect_rollout", signalled)
        before = signal.getsignal(signal.SIGTERM)
        run = script.run_feudal_rl(_args(script, tmp_path, "--total-timesteps", "64"), argv=["train_feudal_rl.py"])
        assert signal.getsignal(signal.SIGTERM) is before

        assert (run.status, run.exit_code) == ("interrupted", 143)
        status = _status(run.run_dir)
        assert (status["status"], status["signal"]["name"], status["model"]) == (
            "interrupted",
            "SIGTERM",
            "interrupted_model.pt",
        )
        assert (status["total_timesteps"], status["target_total_timesteps"]) == (16, 64)
        assert not (run.run_dir / "final_model.pt").exists()
        interrupted = run.run_dir / "interrupted_model.pt"
        saved = torch.load(interrupted, map_location="cpu", weights_only=True)
        assert saved["training_state"]["total_timesteps"] == 16

        # --resume takes it to the same total, in a directory of its own.
        monkeypatch.setattr(FeudalRLAgent, "collect_rollout", collect)
        resumed = script.run_feudal_rl(
            _args(script, tmp_path, "--total-timesteps", "64", "--resume", str(interrupted)), argv=["train_feudal_rl.py"]
        )
        assert resumed.run_dir != run.run_dir and resumed.status == "completed"
        status = _status(resumed.run_dir)
        assert (status["start_timesteps"], status["total_timesteps"], status["trained_timesteps"]) == (16, 64, 48)
        record = json.loads((resumed.run_dir / "config.json").read_text())
        assert record["resume"] == {
            "from": str(interrupted),
            "start_timesteps": 16,
            "recorded_reward_settings": {
                "source": str(interrupted),
                "worker_reward_alpha": 0.5,
                "reward_scale": 0.001,
                "intrinsic_reward_scale": 0.1,
                "intrinsic_reward_form": "potential",
            },
            "recorded_training_settings": {
                "learning_rate": 3e-4,
                "worker_lr_scale": 1.0,
                "manager_lr_scale": 1.0,
                "manager_horizon": 10,
            },
        }
        final = torch.load(resumed.run_dir / "final_model.pt", map_location="cpu", weights_only=True)
        assert final["training_state"]["total_timesteps"] == 64


def test_sigterm_to_the_trainer_process_exits_143_with_a_playable_model(tmp_path):
    """As a preemption sends it. The run used to die at once with nothing saved, or exit 0 like a finished one."""
    logs = tmp_path / "logs"
    argv = [
        sys.executable, str(SCRIPT), "--map-file", MAP, "--device", "cpu", "--torch-threads", "1", "--n-envs", "1",
        "--n-steps", "32", "--batch-size", "16", "--n-epochs", "1", "--max-steps", "40", "--max-turns", "8",
        "--eval-freq", "100000000", "--checkpoint-freq", "100000000", "--total-timesteps", "50000000",
        "--log-dir", str(logs),
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_WRAPPER_SYNC")}
    env.update(PYTHONPATH=str(REPO_ROOT), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    with (tmp_path / "out.log").open("w") as out:
        proc = subprocess.Popen(argv, cwd=REPO_ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            # The first update's scalars reach the event file: the run is in its training loop.
            deadline = time.monotonic() + 300
            while not any(path.stat().st_size > 200 for path in logs.glob("*/tensorboard/events*")):
                assert proc.poll() is None, (tmp_path / "out.log").read_text()[-4000:]
                assert time.monotonic() < deadline, "the run never started training"
                time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            code = proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    output = (tmp_path / "out.log").read_text()
    assert code == 143, output[-4000:]

    (run_dir,) = list(logs.iterdir())
    status = _status(run_dir)
    assert (status["status"], status["signal"]["name"], status["model"]) == ("interrupted", "SIGTERM", "interrupted_model.pt")
    assert 0 <= status["total_timesteps"] < 50000000
    assert not (run_dir / "final_model.pt").exists()
    assert "--resume" in output

    model = run_dir / "interrupted_model.pt"
    saved = torch.load(model, map_location="cpu", weights_only=True)
    assert saved["training_state"]["total_timesteps"] == status["total_timesteps"]
    game_state = GameState(FileIO.load_map(MAP), num_players=2)
    bot = ModelBot(game_state, player=2, model_path=str(model))
    # The observation scales the run trained under travel with the model.
    assert bot._observation_scales["gold_scale"] == saved["hyperparams"]["gold_scale"] == 1000.0
    game_state.end_turn()
    bot.take_turn()
    assert bot.turn_errors == 0 and bot.invalid_actions == 0
    assert game_state.current_player == 1 or game_state.game_over


def test_training_config_defaults_carry_the_feudal_scales():
    """The dataclass tree the trainer starts from: no second copy of the scales to drift."""
    feudal = TrainingConfig().feudal
    assert (feudal.reward_scale, feudal.intrinsic_reward_scale) == (
        FeudalConfig().reward_scale,
        FeudalConfig().intrinsic_reward_scale,
    )
