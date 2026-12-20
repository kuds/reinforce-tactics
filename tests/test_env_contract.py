"""Env-level contract tests for the envs the factories build (review env-7).

Unit tests cover the engine's legality and the env's reward terms one at a
time. These play whole episodes through ``masking.build_env`` and check, at
every step, what a learner relies on:

* the Gymnasium API (``check_env``), for both action spaces;
* mask soundness: the offered actions are exactly the engine's legal actions
  (``validate_action_mask``) and every masked-in action is carried out;
* reward accounting: the reward is the sum of its breakdown, the episode
  total is what ``episode_stats`` and SB3's ``Monitor`` report, and the
  terminal reward is paid once, to the agent's seat;
* determinism: one seed, one trajectory.

The default grid runs in a few seconds; ``-m slow`` plays every 1v1 map with
longer episodes.
"""

from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from reinforcetactics.rl.gym_env import (
    FLAT_ACTION_VERSION_LATEST,
    FLAT_ACTION_VERSION_LEGACY,
    FLAT_ACTION_VERSIONS,
    StrategyGameEnv,
    flat_action_table,
)
from reinforcetactics.rl.masking import build_env, make_maskable_env, validate_action_mask

MAPS_DIR = Path("maps/1v1")
BEGINNER = str(MAPS_DIR / "beginner.csv")
FAST_MAPS = ("beginner", "skirmish", "corner_points")
ALL_MAPS = tuple(sorted(p.stem for p in MAPS_DIR.glob("*.csv")))
OPPONENTS = ("bot", "random", "advanced", "medium")
END_TURN = (5, 0, 0, 0, 0, 0)

# (action_space_type, flat_action_version)
MODES = [
    pytest.param("flat_discrete", FLAT_ACTION_VERSION_LATEST, id="flat"),
    pytest.param("flat_discrete", FLAT_ACTION_VERSION_LEGACY, id="flat-v1"),
    pytest.param("multi_discrete", None, id="multi"),
]


# ---------------------------------------------------------------------------
# Gymnasium API
# ---------------------------------------------------------------------------

CHECK_ENV_CASES = [
    pytest.param({"action_space_type": "multi_discrete"}, id="multi"),
    pytest.param({"action_space_type": "multi_discrete", "fog_of_war": True, "agent_seat": 2}, id="multi-fog-seat2"),
    pytest.param({"action_space_type": "flat_discrete"}, id="flat"),
    pytest.param({"action_space_type": "flat_discrete", "fog_of_war": True}, id="flat-fog"),
    pytest.param({"action_space_type": "flat_discrete", "agent_seat": 2}, id="flat-seat2"),
    pytest.param({"action_space_type": "flat_discrete", "pad_to_size": (12, 12)}, id="flat-padded"),
    pytest.param(
        {
            "action_space_type": "flat_discrete",
            "agent_seat": "random",
            "fog_of_war": True,
            "pad_to_size": (12, 12),
            "include_action_descriptors": True,
            "per_turn_potential": True,
            "max_actions_per_turn": 8,
        },
        id="flat-everything",
    ),
]


@pytest.mark.filterwarnings("ignore:.*different from the unwrapped version.*:UserWarning")
@pytest.mark.filterwarnings("ignore:.*Not able to test alternative render modes.*:UserWarning")
class TestGymnasiumApi:
    @pytest.mark.parametrize("env_kwargs", CHECK_ENV_CASES)
    def test_factory_built_env_passes_check_env(self, env_kwargs):
        """The env MaskablePPO is handed: ``ActionMaskedEnv(StrategyGameEnv)``."""
        env = make_maskable_env(map_file=BEGINNER, opponent="bot", seed=0, **env_kwargs)
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_bare_env_passes_check_env_with_rendering(self, monkeypatch):
        """``check_env`` only looks at the frame's type, so the frame itself is checked here."""
        monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
        env = StrategyGameEnv(map_file=BEGINNER, opponent="bot", render_mode="rgb_array")
        try:
            check_env(env, skip_render_check=False)
            env.reset(seed=0)
            frame = env.render()
            assert frame.dtype == np.uint8 and frame.shape[2] == 3
            assert len(np.unique(frame.reshape(-1, 3), axis=0)) > 1
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Whole-episode invariants
# ---------------------------------------------------------------------------


def _legal_actions(base: StrategyGameEnv) -> list[tuple[int, ...]]:
    """The agent's legal actions as 6-tuples (end_turn alone once the per-turn budget is spent)."""
    if base._budget_exhausted():
        return [END_TURN]
    table = flat_action_table(base.game_state, base.agent_player, sys.maxsize, version=base.flat_action_version)
    return [tuple(int(v) for v in action) for action in table.actions]


def _read_fields(action: tuple[int, ...]) -> tuple[int, ...]:
    """The part of a 6-vector the env acts on: two vectors that agree on it are the same action.

    create_unit reads the unit type and the target cell, seize the source
    cell, end_turn nothing; every other action reads both cells and no unit
    type.
    """
    kind, unit_type, from_x, from_y, to_x, to_y = action
    if kind == 0:
        return (kind, unit_type, to_x, to_y)
    if kind == 3:
        return (kind, from_x, from_y)
    if kind == 5:
        return (kind,)
    return (kind, from_x, from_y, to_x, to_y)


def _game_snapshot(base: StrategyGameEnv) -> tuple:
    gs = base.game_state
    units = sorted((u.player, u.type, u.x, u.y, u.health, u.can_move, u.can_attack) for u in gs.units)
    return (gs.current_player, gs.turn_number, dict(gs.player_gold), units, gs.game_over)


def play_episode(env_kwargs: dict[str, Any], seed: int, *, raw_every: int = 0) -> dict[str, Any]:
    """Play one episode with random legal actions, checking the contract at every step.

    ``raw_every`` (multi_discrete only): every that-many-th step samples each
    dimension from its own mask instead, the way MaskablePPO does. Such an
    action may be refused; it must then cost the invalid-action penalty and
    change nothing in the game.
    """
    env = build_env(seed=seed, monitor=True, **env_kwargs)
    base = env.unwrapped
    assert isinstance(base, StrategyGameEnv)
    rewards = base.reward_config
    flat = base.action_space_type == "flat_discrete"
    rng = np.random.default_rng(seed)
    where = f"{env_kwargs} seed={seed}"

    obs, _ = env.reset(seed=seed)
    total, steps, terminal_payments, invalid = 0.0, 0, [], 0
    while True:
        assert base.observation_space.contains(obs), f"observation outside observation_space at step {steps}: {where}"
        assert base.game_state.current_player == base.agent_player, f"not the agent's turn at step {steps}: {where}"
        report = validate_action_mask(env)
        assert report["valid"], f"{report['errors']} at step {steps}: {where}"

        expect_valid = True
        if flat:
            (mask,) = base.action_masks()
            assert len(base._current_actions) <= base.max_flat_actions
            assert END_TURN in {tuple(int(v) for v in a) for a in base._current_actions}, f"end_turn not offered: {where}"
            action: Any = int(rng.choice(np.flatnonzero(mask)))
            chosen = tuple(int(v) for v in base._current_actions[action])
        elif raw_every and steps % raw_every == raw_every - 1:
            chosen = tuple(int(rng.choice(np.flatnonzero(dim))) for dim in base.action_masks())
            expect_valid = _read_fields(chosen) in {_read_fields(legal) for legal in _legal_actions(base)}
            action = np.array(chosen)
        else:
            legal = _legal_actions(base)
            chosen = legal[int(rng.integers(len(legal)))]
            action = np.array(chosen)

        before = _game_snapshot(base)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += float(reward)
        breakdown = info["reward_breakdown"]

        assert info["valid_action"] is expect_valid, f"step {steps}: {chosen} valid={info['valid_action']}: {where}"
        if not expect_valid:
            invalid += 1
            assert breakdown["invalid_penalty"] == rewards["invalid_action"]
            assert _game_snapshot(base) == before, f"refused action {chosen} changed the game: {where}"
        assert abs(sum(breakdown.values()) - float(reward)) < 1e-6, f"reward {reward} is not the sum of {breakdown}: {where}"
        if breakdown["terminal"] != 0:
            terminal_payments.append(breakdown["terminal"])
        if terminated or truncated:
            break
        assert info["episode_stats"] == {} and "episode" not in info

    stats = info["episode_stats"]
    assert stats["length"] == steps == info["episode"]["l"]
    assert stats["reward"] == pytest.approx(total, abs=1e-6)
    assert info["episode"]["r"] == pytest.approx(total, abs=1e-5)  # Monitor rounds to 6 decimals
    assert stats["invalid_actions"] == invalid
    assert len(terminal_payments) <= 1, f"terminal reward paid {len(terminal_payments)} times: {where}"

    winner = base.game_state.winner
    if terminated:
        assert stats["winner"] == winner == info["winner"]
        assert info["end_reason"] == base.game_state.end_reason
        paid = terminal_payments[0] if terminal_payments else 0.0
        if winner == base.agent_player:
            outcome = "win"
            assert paid > 0
        elif winner is None:
            outcome = "draw"
            assert paid == rewards["draw"]
        else:
            outcome = "loss"
            assert paid == rewards["loss"]
    else:
        outcome = "truncated"
        assert info["end_reason"] == "max_steps_truncate" and not terminal_payments
    env.close()
    return {"steps": steps, "outcome": outcome, "seat": base.agent_player, "invalid": invalid}


def _episode_kwargs(map_name: str, mode: str, version: int | None, seat, fog: bool, index: int, **limits) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "map_file": str(MAPS_DIR / f"{map_name}.csv"),
        "opponent": OPPONENTS[index % len(OPPONENTS)],
        "action_space_type": mode,
        "agent_seat": seat,
        "fog_of_war": fog,
        "max_flat_actions": 2048,
        # A per-turn action budget on every third episode.
        "max_actions_per_turn": 8 if index % 3 == 0 else None,
        "per_turn_potential": index % 2 == 1,
        **limits,
    }
    if version is not None:
        kwargs["flat_action_version"] = version
    return kwargs


class TestEpisodeInvariants:
    @pytest.mark.parametrize(("mode", "version"), MODES)
    @pytest.mark.parametrize("seat", [1, 2])
    @pytest.mark.parametrize("fog", [False, True], ids=["open", "fog"])
    def test_masked_in_actions_are_legal_and_rewards_add_up(self, mode, version, seat, fog):
        for index, map_name in enumerate(FAST_MAPS):
            kwargs = _episode_kwargs(map_name, mode, version, seat, fog, index + seat + 2 * fog, max_steps=120, max_turns=16)
            result = play_episode(kwargs, seed=100 + index)
            assert result["seat"] == seat and result["invalid"] == 0

    @pytest.mark.parametrize("fog", [False, True], ids=["open", "fog"])
    def test_multi_discrete_refusals_are_penalised_and_change_nothing(self, fog):
        """Per-dimension masks admit illegal combinations; the engine refuses them without raising."""
        refused = 0
        for index, map_name in enumerate(FAST_MAPS):
            kwargs = _episode_kwargs(map_name, "multi_discrete", None, 1 + index % 2, fog, index, max_steps=120, max_turns=16)
            refused += play_episode(kwargs, seed=200 + index, raw_every=2)["invalid"]
        assert refused > 0  # the case this test is about did occur

    def test_random_seat_padding_and_descriptors(self):
        seats = set()
        for seed in range(4):
            kwargs = _episode_kwargs("beginner", "flat_discrete", None, "random", True, seed, max_steps=80, max_turns=12)
            kwargs.update(pad_to_size=(10, 12), include_action_descriptors=True, max_flat_actions=256)
            seats.add(play_episode(kwargs, seed=seed)["seat"])
        assert seats == {1, 2}

    @pytest.mark.parametrize("version", FLAT_ACTION_VERSIONS)
    @pytest.mark.parametrize("cap", [1, 4, 16])
    def test_truncated_flat_table_stays_sound(self, version, cap):
        """Above ``max_flat_actions`` the table drops actions; what remains is legal and still holds end_turn."""
        kwargs = _episode_kwargs("beginner", "flat_discrete", version, 1 + cap % 2, False, 1, max_steps=60, max_turns=12)
        kwargs.update(max_flat_actions=cap, max_actions_per_turn=None)
        env = StrategyGameEnv(**kwargs)
        env.reset(seed=cap)
        assert env.action_masks()[0].sum() <= cap
        play_episode(kwargs, seed=cap * 7 + version)

    def test_truncation_does_happen_at_the_small_caps(self):
        """Otherwise the test above would not be testing truncation."""
        kwargs = _episode_kwargs("beginner", "flat_discrete", None, 1, False, 1, max_flat_actions=4)
        env = StrategyGameEnv(**kwargs)
        env.reset(seed=0)
        env.action_masks()
        assert env._flat_truncated and len(env._current_actions) == 4


@pytest.mark.slow
class TestEpisodeInvariantsEveryMap:
    """The same invariants on every shipped 1v1 map, with whole games (``pytest -m slow tests/test_env_contract.py``)."""

    @pytest.mark.parametrize("map_name", ALL_MAPS)
    @pytest.mark.parametrize(("mode", "version"), MODES)
    def test_whole_games(self, map_name, mode, version):
        for index, (seat, fog) in enumerate(itertools.product((1, 2, "random"), (False, True))):
            kwargs = _episode_kwargs(map_name, mode, version, seat, fog, index, max_steps=400, max_turns=40)
            play_episode(kwargs, seed=1000 + index, raw_every=3 if mode == "multi_discrete" else 0)

    @pytest.mark.parametrize("version", FLAT_ACTION_VERSIONS)
    @pytest.mark.parametrize("cap", [1, 2, 4, 16, 48])
    @pytest.mark.parametrize("map_name", ["beginner", "intermediate", "corner_points"])
    def test_truncated_tables(self, map_name, cap, version):
        for seat in (1, 2):
            kwargs = _episode_kwargs(map_name, "flat_discrete", version, seat, False, 1, max_steps=150, max_turns=25)
            kwargs.update(max_flat_actions=cap, max_actions_per_turn=None)
            play_episode(kwargs, seed=cap * 7 + version)


# ---------------------------------------------------------------------------
# The win terminal
# ---------------------------------------------------------------------------


def _march_on_the_hq(base: StrategyGameEnv, rng: np.random.Generator) -> int:
    """A flat index that seizes if it can, else steps towards the enemy HQ, else buys a unit or ends the turn."""
    hq = next(t for t in base.game_state.grid.get_capturable_tiles() if t.type == "h" and t.player != base.agent_player)
    actions = base._current_actions
    best, best_distance = None, None
    for index, action in enumerate(actions):
        kind, _, from_x, from_y, to_x, to_y = (int(v) for v in action)
        if kind == 3:
            return index
        if kind == 1:
            distance = abs(to_x - hq.x) + abs(to_y - hq.y)
            if distance < abs(from_x - hq.x) + abs(from_y - hq.y) and (best_distance is None or distance < best_distance):
                best, best_distance = index, distance
    if best is not None:
        return best
    creates = [index for index, action in enumerate(actions) if int(action[0]) == 0]
    if creates and rng.random() < 0.5:
        return creates[0]
    return next(index for index, action in enumerate(actions) if int(action[0]) == 5)


class TestWinTerminal:
    @pytest.mark.parametrize("seat", [1, 2])
    def test_hq_capture_pays_the_win_once_to_the_agents_seat(self, seat):
        max_turns, speed_bonus = 60, 50.0
        env = build_env(
            seed=seat,
            monitor=True,
            map_file=BEGINNER,
            opponent="noop",
            action_space_type="flat_discrete",
            agent_seat=seat,
            max_steps=3000,
            max_turns=max_turns,
            reward_config={"win_speed_bonus": speed_bonus},
        )
        base = env.unwrapped
        rng = np.random.default_rng(seat)
        env.reset(seed=seat)
        total, terminal_payments = 0.0, []
        while True:
            base.action_masks()
            _, reward, terminated, truncated, info = env.step(_march_on_the_hq(base, rng))
            assert info["valid_action"]
            total += reward
            if info["reward_breakdown"]["terminal"] != 0:
                terminal_payments.append(info["reward_breakdown"]["terminal"])
            if terminated or truncated:
                break

        assert terminated and info["end_reason"] == "hq_capture"
        assert base.agent_player == seat == base.game_state.winner == info["winner"] == info["episode_stats"]["winner"]
        win = base.reward_config.get("win_by_hq_capture", base.reward_config["win"])
        expected = win + speed_bonus * max(0, max_turns - base.game_state.turn_number) / max_turns
        assert terminal_payments == [pytest.approx(expected)]
        assert info["episode_stats"]["reward"] == pytest.approx(total, abs=1e-6)
        assert info["episode"]["r"] == pytest.approx(total, abs=1e-5)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def _trajectory_digest(env_kwargs: dict[str, Any], seed: int, n_steps: int = 150) -> str:
    env: Any = make_maskable_env(seed=seed, **env_kwargs)
    base = env.unwrapped
    assert isinstance(base, StrategyGameEnv)
    rng = np.random.default_rng(seed)
    digest = hashlib.sha256()

    def record(obs, *scalars) -> None:
        for key in sorted(obs):
            digest.update(np.ascontiguousarray(obs[key]).tobytes())
        digest.update(np.ascontiguousarray(env.action_masks()).tobytes())
        digest.update(repr(scalars).encode())

    obs, _ = env.reset(seed=seed)
    record(obs)
    for _ in range(n_steps):
        if base.action_space_type == "flat_discrete":
            action: Any = int(rng.choice(np.flatnonzero(env.action_masks())))
        else:
            action = np.array([int(rng.choice(np.flatnonzero(dim))) for dim in base.action_masks()])
        obs, reward, terminated, truncated, info = env.step(action)
        record(obs, float(reward), terminated, truncated, info["valid_action"])
        if terminated or truncated:
            obs, _ = env.reset()
            record(obs)
    env.close()
    return digest.hexdigest()


class TestDeterminism:
    @pytest.mark.parametrize("action_space_type", ["flat_discrete", "multi_discrete"])
    @pytest.mark.parametrize("opponent", ["random", "mixed"])
    def test_one_seed_one_trajectory(self, action_space_type, opponent):
        """Observations, masks, rewards and episode boundaries, over several episodes and auto-resets."""
        kwargs = {
            "map_file": BEGINNER,
            "opponent": opponent,
            "action_space_type": action_space_type,
            "agent_seat": "random",
            "fog_of_war": True,
            "max_steps": 60,
            "max_turns": 12,
        }
        first = _trajectory_digest(kwargs, seed=5)
        np.random.seed(999)  # the global RNGs are not part of the env's state
        assert _trajectory_digest(kwargs, seed=5) == first
        assert _trajectory_digest(kwargs, seed=6) != first

    def test_one_map_seed_one_trajectory_on_a_generated_map(self):
        kwargs = {"map_file": None, "map_seed": 11, "opponent": "bot", "action_space_type": "flat_discrete", "max_steps": 40}
        assert _trajectory_digest(kwargs, seed=5, n_steps=60) == _trajectory_digest(kwargs, seed=5, n_steps=60)
        other_map = {**kwargs, "map_seed": 12}
        assert _trajectory_digest(other_map, seed=5, n_steps=60) != _trajectory_digest(kwargs, seed=5, n_steps=60)
