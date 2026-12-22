"""Demonstrations are labels for the env the policy is then trained in.

The builder used to play every scenario with the scenario file's own roster
and from seat 1, whatever the curriculum config said:

- ``configs/ppo/bootstrap.yaml`` is flat_discrete with all eight units, the
  default scenario file hard-coded five. A flat label is an index into the
  table of legal actions, which the purchasable units shift: 18% of the
  labels (71% of the end_turn ones) named another action in the training env
  (review azbcv-m1).
- That config trains ``agent_seat: random``; every demonstration was seat 1
  (azbc-2).
- ``--build-bc`` read the table version out of the warm start it was about to
  replace, and crashed on a placeholder path (azbcv-m2).
- A dataset recorded for another env reached the first BC batch as a tensor
  shape error (azbc-10).
- The rows showed units as spent once the bot was done with them
  (``GameState.end_unit_turn``, which the training env never calls): the same
  actions stepped through the real env gave another observation on up to half
  of a game's rows, and sometimes another legal-action table or index (bc-4).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import random
import signal
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from reinforcetactics.core.game_state import GameState, derive_seed
from reinforcetactics.experiments import run_state
from reinforcetactics.rl import bootstrap, gym_env, imitation
from reinforcetactics.rl.config import config_from_dict, load_config
from reinforcetactics.rl.evaluation import FirstActionPolicy
from reinforcetactics.rl.imitation import (
    DemonstrationScenario,
    _check_dataset_matches_env,
    _reconcile_roster,
    _reconcile_scenarios_with_env,
    build_bc_warmstart_for_config,
    collect_demonstrations,
    evaluate_bc_against_bot_ladder,
    load_scenarios_from_yaml,
    make_warm_started_model,
)
from reinforcetactics.rules import ALL_UNIT_TYPES

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")  # 6x6
STARTER = str(REPO_ROOT / "maps" / "1v1" / "starter.csv")  # 6x6
SKIRMISH = str(REPO_ROOT / "maps" / "1v1" / "skirmish.csv")  # 8x8
FIVE = ["W", "M", "C", "A", "K"]


@pytest.fixture(autouse=True)
def _one_torch_thread():
    import torch

    torch.set_num_threads(1)


def _config(**changes) -> dict:
    """A flat_discrete curriculum with every unit, as configs/ppo/bootstrap.yaml is."""
    data: dict[str, Any] = {
        "seed": 1,
        "env": {"action_space_type": "flat_discrete", "max_flat_actions": 128, "max_turns": 12, "agent_seat": "random"},
        "ppo": {"device": "cpu", "n_steps": 16, "batch_size": 16},
        "curriculum": {"stages": [{"name": "s", "map_file": BEGINNER, "opponent": "random", "max_timesteps": 100}]},
    }
    for dotted, value in changes.items():
        section, _, key = dotted.partition(".")
        if key:
            data[section][key] = value
        else:
            data[section] = value
    return data


def _scenario_file(tmp_path: Path, **keys) -> Path:
    scenario = {
        "name": "tiny",
        "map_file": BEGINNER,
        "demonstrator": "medium",
        "opponent": "random",
        "n_episodes": 4,
        "max_turns": 6,
        **keys,
    }
    path = tmp_path / "scenarios.yaml"
    path.write_text(yaml.safe_dump({"scenarios": [scenario]}), encoding="utf-8")
    return path


def _no_episode(*args, **kwargs):
    raise AssertionError("an episode was played")


# ----------------------------------------------------------------------------- the scenario loader's defaults


def test_loader_defaults_fill_only_the_keys_an_entry_leaves_out(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "scenarios:\n"
        "  - name: follows\n"
        "  - name: pins\n    enabled_units: [W]\n    demonstrator_player: 2\n"
        "  - name: all\n    enabled_units: null\n",
        encoding="utf-8",
    )
    follows, pins, every = load_scenarios_from_yaml(str(path), defaults={"enabled_units": FIVE, "demonstrator_player": "both"})
    assert (follows.enabled_units, follows.demonstrator_player) == (FIVE, "both")
    assert (pins.enabled_units, pins.demonstrator_player) == (["W"], 2)
    assert every.enabled_units is None and every.demonstrator_player == "both"  # an explicit null is a value
    assert follows.enabled_units is not FIVE  # each scenario has its own list
    # Without defaults the dataclass's own apply, as before.
    assert load_scenarios_from_yaml(str(path))[0].demonstrator_player == 1
    with pytest.raises(ValueError, match="not scenario fields"):
        load_scenarios_from_yaml(str(path), defaults={"seat": 2})


def test_the_shipped_warm_start_scenarios_leave_roster_and_seat_to_the_curriculum():
    """They used to hard-code [W, M, C, A, K] and (by omission) seat 1."""
    for name in ("bc_beginner_warmstart.yaml", "bc_skirmish_warmstart.yaml"):
        raw = yaml.safe_load((REPO_ROOT / "configs" / "imitation" / name).read_text(encoding="utf-8"))
        for scenario in raw["scenarios"]:
            assert "enabled_units" not in scenario and "demonstrator_player" not in scenario, (name, scenario["name"])


def test_every_all_deterministic_shipped_scenario_sets_stochastic_tiebreak():
    """Without it the episodes of such a scenario are one game (bc_scenarios.yaml: 110 episodes, 4 games)."""
    from reinforcetactics.game.bot_registry import STOCHASTIC_BOTS, canonical_name

    for path in sorted((REPO_ROOT / "configs" / "imitation").glob("*.yaml")):
        for scenario in load_scenarios_from_yaml(str(path)):
            bots = {canonical_name(scenario.demonstrator), canonical_name(scenario.opponent)}
            if not bots & set(STOCHASTIC_BOTS):
                assert scenario.stochastic_tiebreak, (path.name, scenario.name)


# ----------------------------------------------------------------------------- roster, fog and seats against the env


def test_a_flat_roster_must_be_the_envs():
    assert _reconcile_roster("'s'", None, list(ALL_UNIT_TYPES), "flat_discrete") == list(ALL_UNIT_TYPES)
    # The same units in another order are the env's roster (and recorded in its order).
    assert _reconcile_roster("'s'", ["M", "W"], ["W", "M"], "flat_discrete") == ["W", "M"]
    with pytest.raises(ValueError, match=r"Scenario 's' enables units .*index into the table of legal actions"):
        _reconcile_roster("'s'", FIVE, list(ALL_UNIT_TYPES), "flat_discrete")
    with pytest.raises(ValueError, match="index into the table"):
        _reconcile_roster("'s'", None, FIVE, "flat_discrete")


def test_a_multi_discrete_roster_may_be_a_subset_of_the_envs():
    assert _reconcile_roster("'s'", ["W", "S"], list(ALL_UNIT_TYPES), "multi_discrete") == ["W", "S"]
    with pytest.raises(ValueError, match=r"enables units \['S'\] that the env .* does not"):
        _reconcile_roster("'s'", ["W", "S"], FIVE, "multi_discrete")


def test_fog_and_seats_are_checked_against_the_env(caplog):
    def reconcile(scenarios, **env):
        settings = {"env_units": FIVE, "env_seat": 1, "env_fog": False, "action_space_type": "multi_discrete", **env}
        return _reconcile_scenarios_with_env(scenarios, **settings)

    with pytest.raises(ValueError, match="sets fog_of_war, but the env"):
        reconcile([DemonstrationScenario(name="foggy", enabled_units=FIVE, fog_of_war=True)])
    assert reconcile([DemonstrationScenario(name="foggy", enabled_units=FIVE, fog_of_war=True)], env_fog=True)

    with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.imitation"):
        reconcile([DemonstrationScenario(name="one", enabled_units=FIVE, n_episodes=5)], env_seat="random")
    messages = [r.getMessage() for r in caplog.records]
    assert any("No scenario demonstrates seat(s) [2]" in m for m in messages)
    assert any("5 episode(s) from seat 1, 0 from seat 2" in m for m in messages)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.imitation"):
        reconcile([DemonstrationScenario(name="b", enabled_units=FIVE, n_episodes=5, demonstrator_player="both")])
    messages = [r.getMessage() for r in caplog.records]
    assert any("records seat(s) [2], but the env trains seat(s) [1] only" in m for m in messages)
    assert any("3 episode(s) from seat 1, 2 from seat 2" in m for m in messages)  # "both" starts with seat 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"):
        reconcile([DemonstrationScenario(name="b", enabled_units=FIVE, demonstrator_player="both")], env_seat="random")
    assert caplog.records == []


def test_make_warm_started_model_refuses_a_roster_before_any_episode(monkeypatch):
    from reinforcetactics.rl import make_maskable_env

    monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
    env = make_maskable_env(map_file=BEGINNER, opponent="noop", action_space_type="flat_discrete", max_flat_actions=64)
    try:
        with pytest.raises(ValueError, match="Scenario 'five' enables units"):
            make_warm_started_model(env, scenarios=[DemonstrationScenario(name="five", map_file=BEGINNER, enabled_units=FIVE)])
        # The single-source arguments are checked the same way...
        with pytest.raises(ValueError, match=r"Scenario \(single source\) enables units"):
            make_warm_started_model(env, map_file=BEGINNER, enabled_units=FIVE)
        # ...and so is their map (it was a torch shape error after every episode had been played).
        with pytest.raises(ValueError, match=r"grid \(8, 8\) exceeding pad_to_size=\(6, 6\)"):
            make_warm_started_model(env, map_file=SKIRMISH)
    finally:
        env.close()
    multi = make_maskable_env(map_file=BEGINNER, opponent="noop", action_space_type="multi_discrete")
    try:
        with pytest.raises(ValueError, match="yield 8x8 observations .* built for a 6x6 grid"):
            make_warm_started_model(multi, map_file=SKIRMISH)
    finally:
        multi.close()


def test_the_single_source_arguments_follow_the_env(monkeypatch):
    """Roster and seat used to default to every unit and seat 1, whatever the env trained."""
    from reinforcetactics.rl import make_maskable_env

    seen: dict = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(imitation, "collect_demonstrations", capture)
    env = make_maskable_env(map_file=BEGINNER, opponent="noop", enabled_units=["W", "A"], agent_seat="random")
    try:
        with pytest.raises(RuntimeError, match="captured"):
            make_warm_started_model(env, map_file=BEGINNER, n_episodes=2)
    finally:
        env.close()
    assert seen["enabled_units"] == ["W", "A"] and seen["demonstrator_player"] == "both"


def test_a_dummy_vec_env_is_read_through_its_first_env(monkeypatch):
    """bc-5: ``VecEnv.unwrapped`` is the VecEnv, so a flat DummyVecEnv was read as an env with no settings.

    Its demonstrations were multi_discrete, with any roster: the episodes were
    played, and the dataset refused once they had been.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv

    from reinforcetactics.rl import make_maskable_env

    flat = {"map_file": BEGINNER, "opponent": "noop", "action_space_type": "flat_discrete", "max_flat_actions": 64}
    monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
    vec = DummyVecEnv([lambda: make_maskable_env(**flat)])
    try:
        with pytest.raises(ValueError, match="Scenario 'five' enables units"):
            make_warm_started_model(vec, scenarios=[DemonstrationScenario(name="five", map_file=BEGINNER, enabled_units=FIVE)])
        seen: dict = {}

        def capture(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("captured")

        monkeypatch.setattr(imitation, "collect_demonstrations", capture)
        with pytest.raises(RuntimeError, match="captured"):
            make_warm_started_model(vec, map_file=BEGINNER, n_episodes=1)
    finally:
        vec.close()
    assert seen["action_space_type"] == "flat_discrete" and seen["max_flat_actions"] == 64
    assert seen["enabled_units"] == list(ALL_UNIT_TYPES)


def test_a_vec_env_whose_envs_are_in_other_processes_is_refused(monkeypatch):
    from stable_baselines3.common.vec_env import VecEnv

    from reinforcetactics.rl import make_maskable_env

    class _Remote(VecEnv):
        """What SubprocVecEnv looks like from here: spaces, and no ``envs``."""

        def _unused(self, *args, **kwargs):
            raise AssertionError("not used")

        reset = step_async = step_wait = close = set_attr = env_method = env_is_wrapped = _unused

        def get_attr(self, attr_name, indices=None):
            return [None] * self.num_envs  # VecEnv.__init__ asks for the render mode

    monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
    env = make_maskable_env(map_file=BEGINNER, opponent="noop")
    try:
        remote = _Remote(1, env.observation_space, env.action_space)
        with pytest.raises(
            ValueError, match="_Remote does not hold its envs in this process: pass a single env or a DummyVecEnv"
        ):
            make_warm_started_model(remote, map_file=BEGINNER, n_episodes=1)
    finally:
        env.close()


def test_a_generated_map_is_the_envs_when_its_seed_is_known(monkeypatch, caplog):
    from reinforcetactics.rl import make_maskable_env

    seen: dict = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(imitation, "collect_demonstrations", capture)
    seeded = make_maskable_env(opponent="noop", map_seed=21)
    unseeded = make_maskable_env(opponent="noop")
    try:
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"):
            with pytest.raises(RuntimeError, match="captured"):
                make_warm_started_model(seeded, n_episodes=1, seed=3)
            assert seen["map_seed"] == 21 and caplog.records == []
            # An env whose own map cannot be reproduced: said, not passed over.
            with pytest.raises(RuntimeError, match="captured"):
                make_warm_started_model(unseeded, n_episodes=1, seed=3)
        assert seen["map_seed"] == 3
        assert any("not on the env's map" in r.getMessage() for r in caplog.records)
    finally:
        seeded.close()
        unseeded.close()


def test_a_dataset_recorded_for_another_env_is_refused_by_name():
    from reinforcetactics.rl import make_maskable_env

    def dataset(**kwargs):
        return collect_demonstrations(n_episodes=1, demonstrator="medium", opponent="random", max_turns=4, seed=1, **kwargs)

    small = dataset(map_file=BEGINNER)
    flat = dataset(map_file=BEGINNER, action_space_type="flat_discrete", max_flat_actions=64)
    env_small = make_maskable_env(map_file=BEGINNER, opponent="noop")
    env_large = make_maskable_env(map_file=SKIRMISH, opponent="noop")
    env_flat = make_maskable_env(map_file=BEGINNER, opponent="noop", action_space_type="flat_discrete", max_flat_actions=32)
    env_descriptors = make_maskable_env(
        map_file=BEGINNER,
        opponent="noop",
        action_space_type="flat_discrete",
        max_flat_actions=64,
        include_action_descriptors=True,
    )
    try:
        _check_dataset_matches_env(small, env_small)
        with pytest.raises(ValueError, match=r"obs\['grid'\] has shape \(6, 6, .* the env's \(8, 8, "):
            _check_dataset_matches_env(small, env_large)
        with pytest.raises(ValueError, match=r"dimensions \(64,\) \(flat_discrete\), the env's action space \(32,\)"):
            _check_dataset_matches_env(flat, env_flat)
        with pytest.raises(ValueError, match="observation keys"):
            _check_dataset_matches_env(flat, env_descriptors)
    finally:
        for env in (env_small, env_large, env_flat, env_descriptors):
            env.close()


# ----------------------------------------------------------------------------- the builder, end to end


def _env_side_label_check(monkeypatch, env) -> dict[str, int]:
    """Check every recorded flat label against the table the training env builds for the same position.

    The env's own code builds the table (``action_masks``), from the game the
    row was taken from with the env's roster in place of the scenario's.
    """
    base = env.unwrapped
    counts = {"labels": 0, "different": 0}
    original = imitation._ActionRecorder._snapshot

    def snapshot(self, action):
        recorded = len(self.demos)
        result = original(self, action)
        if len(self.demos) == recorded:
            return result
        demo = self.demos[-1]
        game = self._env_game
        scenario_units = game.enabled_units
        game.enabled_units = list(base.enabled_units)
        game._invalidate_cache()
        saved = base.game_state, base.agent_player
        base.game_state, base.agent_player = game, self.demonstrator_player
        try:
            (mask,) = base.action_masks()
            entry = (
                base._current_actions[demo.flat_action_index] if demo.flat_action_index < len(base._current_actions) else None
            )
        finally:
            base.game_state, base.agent_player = saved
            game.enabled_units = scenario_units
            game._invalidate_cache()
        counts["labels"] += 1
        same_type = entry is not None and int(entry[0]) == int(action[0])
        same_cells = entry is not None and (int(action[0]) == 5 or [int(v) for v in entry[2:]] == [int(v) for v in action[2:]])
        same_unit = entry is not None and (int(action[0]) != 0 or int(entry[1]) == int(action[1]))
        if not (same_type and same_cells and same_unit and np.array_equal(mask, demo.flat_mask)):
            counts["different"] += 1
        return result

    monkeypatch.setattr(imitation._ActionRecorder, "_snapshot", snapshot)
    return counts


def _stage_env(cfg):
    resolved = bootstrap.resolve_config(cfg)
    return bootstrap.make_stage_env(resolved.curriculum.stages[0], resolved.env, seed=0, gamma=resolved.ppo.gamma)


def test_flat_labels_index_the_same_action_in_the_training_env(tmp_path, monkeypatch):
    """The all-units flat curriculum with a scenario file that names no roster: every label agrees."""
    cfg = config_from_dict(_config())
    env = _stage_env(cfg)
    try:
        counts = _env_side_label_check(monkeypatch, env)
        _model, dataset, stats, checkpoint = build_bc_warmstart_for_config(
            cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path, max_turns=12), n_epochs=1, batch_size=32
        )
    finally:
        env.close()
    assert counts["labels"] >= len(dataset) + len(dataset.heldout) > 50
    assert counts["different"] == 0
    assert checkpoint.is_file() and len(stats) == 1


def test_the_label_check_sees_the_old_mismatch(monkeypatch):
    """What the builder used to record: five units for an eight-unit env. The check above is not vacuous."""
    env = _stage_env(config_from_dict(_config()))
    try:
        counts = _env_side_label_check(monkeypatch, env)
        collect_demonstrations(
            n_episodes=2,
            demonstrator="medium",
            opponent="medium",
            map_file=BEGINNER,
            enabled_units=FIVE,
            max_turns=20,
            seed=7,
            stochastic_tiebreak=True,
            action_space_type="flat_discrete",
            max_flat_actions=128,
        )
    finally:
        env.close()
    assert counts["different"] > 0.05 * counts["labels"]


def _replay_in_the_training_env(
    monkeypatch, config: str, stage_name: str | None, demonstrator: str, opponent: str, seat: int, seed: int
) -> dict[str, int]:
    """Record a game for a stage of ``config``, then play its actions in that stage's real env and compare every row.

    Unlike ``_env_side_label_check``, nothing here reads the recorder's game:
    the env is a separate game that only the recorded actions move.
    """
    cfg = bootstrap.resolve_config(load_config(REPO_ROOT / "configs" / "ppo" / config))
    stage = next(s for s in cfg.curriculum.stages if stage_name in (None, s.name))
    max_turns = stage.resolve_max_turns(cfg.env)
    assert max_turns is not None
    env_cfg = dataclasses.replace(cfg.env, agent_seat=seat)
    env = bootstrap.make_stage_env(stage, env_cfg, seed=0, opponent=opponent, gamma=cfg.ppo.gamma)
    # The env's opponent must play as the recorded one, which breaks ties in order (no stochastic_tiebreak).
    build = gym_env.build_scripted_bot
    monkeypatch.setattr(gym_env, "build_scripted_bot", lambda *a, **k: build(*a, **(k | {"rng": None})))
    try:
        base = env.unwrapped
        demos, outcome = imitation._play_episode(
            demonstrator,
            opponent,
            stage.map_file,
            base.enabled_units,
            max_turns,
            base.fog_of_war,
            seed,
            seat,
            action_space_type=base.action_space_type,
            max_flat_actions=base.max_flat_actions,
            flat_action_version=base.flat_action_version,
            pad_to_size=(base.pad_height, base.pad_width) if base.action_space_type == "flat_discrete" else None,
            include_action_descriptors=base.include_action_descriptors,
        )
        # Every action of the game is a row, or the replay below would leave the recorded game.
        assert len(demos) == outcome.accepted
        counts = {"rows": 0, "observation": 0, "mask": 0, "label": 0}
        obs, _info = env.reset(seed=0)
        base.game_state.rng = random.Random(derive_seed(seed, "engine"))  # the recorded game's combat stream
        for i, demo in enumerate(demos):
            masks = base.action_masks()
            counts["rows"] += 1
            counts["observation"] += any(not np.array_equal(obs[key], demo.obs[key]) for key in {*obs, *demo.obs})
            if base.action_space_type == "flat_discrete":
                assert demo.flat_mask is not None
                counts["mask"] += not np.array_equal(masks[0], demo.flat_mask)
                table = [tuple(int(v) for v in entry) for entry in base._current_actions]
                kind = int(demo.action[0])
                unit = int(demo.action[1]) if kind == 0 else 0
                index = table.index((kind, unit, *(int(v) for v in demo.action[2:])))
                counts["label"] += index != demo.flat_action_index
                obs, _reward, terminated, truncated, info = env.step(index)
            else:
                # The action-type mask is recorded as it is; the recorder narrows the masks of placeholder dimensions.
                assert demo.at_mask is not None
                counts["mask"] += not np.array_equal(masks[0], demo.at_mask)
                obs, _reward, terminated, truncated, info = env.step(demo.action)
            assert info["valid_action"] and not truncated
            assert terminated == (i == len(demos) - 1)
        assert base.game_state.winner == outcome.winner and base.game_state.turn_number == outcome.n_turns
    finally:
        env.close()
    return counts


@pytest.mark.parametrize("seat", [1, 2])
@pytest.mark.parametrize(
    ("config", "stage", "demonstrator", "opponent"),
    [
        ("bootstrap.yaml", "starter_medium", "medium", "simple"),
        ("bootstrap.yaml", "beginner_advanced", "difficulty_master", "medium"),
        ("bootstrap.yaml", "intermediate_medium", "master", "medium"),
        # SimpleBot may end a unit's turn before its first action of the turn,
        # so a copy of the game taken at that action would be too late.
        ("bootstrap.yaml", "beginner_advanced", "simple", "difficulty_medium"),
        # With action descriptors, as SpatialPointerPolicy reads them.
        ("bootstrap_phase_b.yaml", "skirmish_advanced", "difficulty_master", "difficulty_advanced"),
        ("bootstrap_phase_b.yaml", "corner_points_medium", "advanced", "medium"),
        # multi_discrete
        ("skirmish_bc_selfplay.yaml", None, "medium", "simple"),
    ],
)
def test_a_recorded_game_replayed_in_the_training_env_shows_the_recorded_rows(
    monkeypatch, config, stage, demonstrator, opponent, seat
):
    """Observation, mask and label of every row are the env's after the same actions (bc-4)."""
    counts = _replay_in_the_training_env(monkeypatch, config, stage, demonstrator, opponent, seat, seed=3)
    assert counts.pop("rows") > 20
    assert counts == {"observation": 0, "mask": 0, "label": 0}


@pytest.mark.parametrize("action_space_type", ["flat_discrete", "multi_discrete"])
def test_a_turn_the_env_cannot_follow_is_dropped_from_there_on(action_space_type):
    """A hasted unit that moves and waits may move again in the bots' game only: ``end_unit_turn`` spends the haste.

    The env has no such call, so the second move is illegal there, and what
    the env would show for the rest of the turn is unknown.
    """
    map_data = np.array([["p"] * 10 for _ in range(10)], dtype=object)
    map_data[0][0] = "h_1"
    map_data[9][9] = "h_2"
    game = GameState(map_data, num_players=2)
    sorcerer = game.place_unit("S", 5, 5, player=1)
    warrior = game.place_unit("W", 5, 6, player=1)
    archer = game.place_unit("A", 2, 2, player=1)
    recorder = imitation._ActionRecorder(
        game, 1, 10, 10, list(game.enabled_units), fog_of_war=False, action_space_type=action_space_type
    )
    recorder.install()
    recorder.begin_turn()

    assert game.haste(sorcerer, warrior)
    assert game.move_unit(warrior, 6, 6)
    assert game.end_unit_turn(warrior) is True  # the haste is spent on a fresh action
    assert len(recorder.demos) == 2 and not recorder.dropped
    assert game.move_unit(warrior, 7, 6)
    assert game.move_unit(archer, 2, 3)
    game.end_turn()
    assert len(recorder.demos) == 2
    assert dict(recorder.dropped) == {imitation.DROP_NOT_IN_ENV: 3} and recorder.accepted == 5
    game.end_turn()

    # The next turn is recorded again, from where the bots' game stands.
    recorder.begin_turn()
    assert game.move_unit(warrior, 8, 6)
    game.end_turn()
    assert [demo.action.tolist()[:1] + demo.action.tolist()[2:] for demo in recorder.demos[2:]] == [
        [1, 7, 6, 8, 6],
        [5, 0, 0, 0, 0],
    ]
    assert dict(recorder.dropped) == {imitation.DROP_NOT_IN_ENV: 3}


def test_the_builder_refuses_a_scenario_roster_the_flat_env_would_decode_differently(tmp_path, monkeypatch):
    monkeypatch.setattr(imitation, "collect_demonstrations", _no_episode)
    cfg = config_from_dict(_config())
    with pytest.raises(ValueError, match=r"Scenario 'tiny' enables units \['W', 'M', 'C', 'A', 'K'\], but the env"):
        build_bc_warmstart_for_config(cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path, enabled_units=FIVE))
    assert not (tmp_path / "run" / "bc_warmstart.zip").exists()
    assert cfg.warm_start_path is None


@pytest.mark.parametrize(("agent_seat", "seats"), [("random", [1, 2]), (2, [2]), (1, [1])])
def test_demonstrations_cover_the_seats_the_curriculum_trains(tmp_path, agent_seat, seats):
    cfg = config_from_dict(_config(**{"env.agent_seat": agent_seat}))
    _model, dataset, stats, _checkpoint = build_bc_warmstart_for_config(
        cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path), n_epochs=1, batch_size=32
    )
    assert sorted(np.unique(dataset.seats)) == seats
    (scenario,) = dataset.scenario_stats
    assert sorted(scenario.seat_games) == seats and scenario.unique_games == 4
    # A tenth of the episodes, at least one per seat, is held out and measured per seat.
    assert dataset.heldout is not None and sorted(np.unique(dataset.heldout.seats)) == seats
    assert not set(np.unique(dataset.episode_ids)) & set(np.unique(dataset.heldout.episode_ids))
    assert sorted(stats[-1].val_by_seat) == seats
    assert stats[-1].val_loss is not None


def test_a_scenario_that_pins_its_seat_keeps_it(tmp_path, caplog):
    cfg = config_from_dict(_config())
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"):
        _model, dataset, _stats, _checkpoint = build_bc_warmstart_for_config(
            cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path, demonstrator_player=1), n_epochs=1, val_fraction=0.0
        )
    assert sorted(np.unique(dataset.seats)) == [1] and dataset.heldout is None
    assert any("No scenario demonstrates seat(s) [2]" in r.getMessage() for r in caplog.records)


def test_the_builders_statistics_carry_the_new_fields(tmp_path):
    cfg = config_from_dict(_config())
    _model, dataset, stats, _checkpoint = build_bc_warmstart_for_config(
        cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path), n_epochs=1, batch_size=32
    )
    saved = imitation.save_bc_diagnostics(dataset, stats, tmp_path / "run" / "charts")
    scenarios = json.loads(saved["scenario_stats_json"].read_text(encoding="utf-8"))
    assert scenarios["dataset"]["heldout_rows"] == len(dataset.heldout) > 0
    assert sorted(scenarios["dataset"]["rows_by_seat"]) == ["1", "2"]
    (epoch,) = json.loads(saved["bc_training_stats_json"].read_text(encoding="utf-8"))["epochs"]
    # A flat config without action descriptors: the action-type accuracy is a real one, not the exact-match number.
    assert epoch["accuracy_action_type"] > epoch["accuracy_full"]
    assert epoch["val_accuracy_action_type"] >= epoch["val_accuracy_full"]
    assert sorted(epoch["val_by_seat"]) == ["1", "2"]


def test_the_checkpoint_loads_as_the_curriculums_warm_start(tmp_path):
    """Built from cfg.ppo on the stage's own env: the parameters fit the model the curriculum builds."""
    cfg = config_from_dict(_config())
    _model, _dataset, _stats, checkpoint = build_bc_warmstart_for_config(
        cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path), n_epochs=1, batch_size=32
    )
    resolved = bootstrap.resolve_config(cfg)
    env = bootstrap.make_stage_env(resolved.curriculum.stages[0], resolved.env, seed=0, gamma=resolved.ppo.gamma)
    try:
        model = bootstrap._default_model_factory(env, resolved, tmp_path)
        model.set_parameters(str(checkpoint), exact_match=True, device="cpu")
    finally:
        env.close()


# ----------------------------------------------------------------------------- a placeholder warm start (azbcv-m2)


def test_the_builder_does_not_read_the_warm_start_it_replaces(tmp_path):
    """A flat config with flat_action_version unset looked for the table version inside it: FileNotFoundError."""
    placeholder = "benchmarks/bc/YYYYMMDD_HHMMSS/bc_warmstart.zip"
    cfg = config_from_dict({**_config(), "warm_start_path": placeholder})
    assert cfg.env.flat_action_version is None
    _model, _dataset, _stats, checkpoint = build_bc_warmstart_for_config(
        cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path, n_episodes=2), n_epochs=1, batch_size=32
    )
    assert cfg.warm_start_path == str(checkpoint) and checkpoint.is_file()
    # The run that follows resolves the table version from the new checkpoint.
    assert bootstrap.resolve_config(cfg).env.flat_action_version == imitation.FLAT_ACTION_VERSION_LATEST


@pytest.fixture
def train_bootstrap(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location(
        "train_bootstrap_bc_agreement", REPO_ROOT / "scripts" / "train" / "train_bootstrap.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = signal.getsignal(signal.SIGTERM)  # main() installs a process-wide handler
    yield module
    signal.signal(signal.SIGTERM, original)


def test_build_bc_accepts_a_flat_config_whose_warm_start_does_not_exist_yet(train_bootstrap, tmp_path, capsys):
    config = tmp_path / "flat.yaml"
    config.write_text(
        yaml.safe_dump({**_config(), "warm_start_path": "benchmarks/bc/YYYYMMDD_HHMMSS/bc_warmstart.zip"}), encoding="utf-8"
    )
    common = ["--config", str(config), "--output-dir", str(tmp_path / "run"), "--device", "cpu", "--no-gcs", "--check-only"]
    assert train_bootstrap.main([*common, "--build-bc"]) == 0
    assert "--build-bc replaces the configured warm_start_path" in capsys.readouterr().out
    # Without --build-bc the missing file is still an error: nothing would build it.
    with pytest.raises((SystemExit, FileNotFoundError, ValueError)):
        train_bootstrap.main(common)


# ----------------------------------------------------------------------------- the sanity eval's seats (azbc-2)


@pytest.mark.parametrize(("env", "eval_seats", "expected"), [("random", None, [1, 2]), (1, None, [1]), (1, [1, 2], [1, 2])])
def test_the_sanity_eval_plays_the_seats_the_curriculum_evaluates(monkeypatch, env, eval_seats, expected):
    import reinforcetactics.rl.evaluation as evaluation

    data = _config(**{"env.agent_seat": env})
    data["eval"] = {"eval_seats": eval_seats}
    cfg = bootstrap.resolve_config(config_from_dict(data))
    calls: list = []

    def evaluate_model(model, env, **kwargs):
        calls.append(kwargs["seats"])
        return {"win_rate": 0.0}

    monkeypatch.setattr(evaluation, "evaluate_model", evaluate_model)
    results = evaluate_bc_against_bot_ladder(object(), cfg, n_episodes=1, opponents=("simple", "medium"))
    assert calls == [expected, expected] and sorted(results) == ["medium", "simple"]


@pytest.mark.parametrize(
    ("space", "policy", "warned"),
    [
        ("flat_discrete", "MultiInputPolicy", True),
        ("flat_discrete", "SpatialPointerPolicy", False),
        ("multi_discrete", "MultiInputPolicy", False),
    ],
)
def test_the_builder_warns_when_the_policy_cannot_read_what_a_flat_label_names(
    tmp_path, monkeypatch, caplog, space, policy, warned
):
    class Reached(Exception):
        pass

    def stop(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(imitation, "make_warm_started_model", stop)  # the warning comes before any episode
    cfg = config_from_dict({**_config(**{"env.action_space_type": space}), "ppo": {"policy": policy}})
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"), pytest.raises(Reached):
        build_bc_warmstart_for_config(cfg, tmp_path / "run", scenarios_path=_scenario_file(tmp_path))
    warnings = [r.getMessage() for r in caplog.records if "does not read the action descriptors" in r.getMessage()]
    assert len(warnings) == int(warned)
    if warned:
        assert policy in warnings[0] and "configs/ppo/bootstrap_pointer.yaml" in warnings[0]


def test_the_sanity_eval_scores_the_first_legal_action_rule_beside_the_clone(tmp_path, capsys):
    """A clone's win rate is printed and saved next to the rule's over the same games."""
    sb3_contrib = pytest.importorskip("sb3_contrib")
    cfg = config_from_dict({**_config(), "eval": {"eval_seats": [1, 2]}})
    env = _stage_env(cfg)
    try:
        model = sb3_contrib.MaskablePPO("MultiInputPolicy", env, n_steps=8, batch_size=8, seed=0, device="cpu")
    finally:
        env.close()
    results = imitation.run_bc_sanity_eval(model, cfg, n_episodes=1, opponents=("noop",), charts_dir=tmp_path)
    rule = evaluate_bc_against_bot_ladder(FirstActionPolicy(), cfg, n_episodes=1, opponents=("noop",))
    assert set(results) == {"greedy", "sampling", "first_action"}
    assert results["first_action"]["noop"]["outcomes"] == rule["noop"]["outcomes"]
    assert results["first_action"]["noop"]["lengths"] == rule["noop"]["lengths"]
    printed = capsys.readouterr().out
    assert printed.count(f"(first-legal-action baseline {rule['noop']['win_rate']:.1%})") == 2  # greedy and sampling
    for name in ("bc_sanity_eval.json", "bc_sanity_eval_sampling.json"):
        saved = json.loads((tmp_path / "bc" / name).read_text(encoding="utf-8"))
        assert saved["first_action_baseline"]["noop"]["win_rate"] == rule["noop"]["win_rate"]
        assert set(saved["first_action_baseline"]) == set(saved["results"])


# ----------------------------------------------------------------------------- one marker name (arch-12)


def test_the_bc_pending_marker_is_defined_once(train_bootstrap):
    assert train_bootstrap.BC_PENDING_MARKER is run_state.BC_PENDING_MARKER is imitation.BC_PENDING_MARKER
    assert run_state.BC_PENDING_MARKER == "bc_warmstart.pending"  # run directories on disk and in buckets carry this name
    definitions = [
        str(path.relative_to(REPO_ROOT))
        for folder in ("reinforcetactics", "scripts")
        for path in (REPO_ROOT / folder).rglob("*.py")
        if "\nBC_PENDING_MARKER = " in path.read_text(encoding="utf-8")
    ]
    assert definitions == ["reinforcetactics/experiments/run_state.py"]


def test_the_shipped_bootstrap_config_pairs_with_the_default_scenarios():
    """The documented `--config configs/ppo/bootstrap.yaml --build-bc`: roster, seats and grid reconcile."""
    cfg = bootstrap.resolve_config(load_config(REPO_ROOT / "configs" / "ppo" / "bootstrap.yaml"))
    scenarios = load_scenarios_from_yaml(
        str(REPO_ROOT / "configs" / "imitation" / "bc_beginner_warmstart.yaml"),
        defaults={
            "enabled_units": cfg.env.enabled_units,
            "demonstrator_player": imitation._demonstrator_player_for(cfg.env.agent_seat),
        },
    )
    reconciled = _reconcile_scenarios_with_env(
        scenarios,
        env_units=cfg.env.enabled_units or list(ALL_UNIT_TYPES),
        env_seat=cfg.env.agent_seat,
        env_fog=cfg.env.fog_of_war,
        action_space_type=cfg.env.action_space_type,
    )
    assert cfg.env.action_space_type == "flat_discrete" and cfg.env.agent_seat == "random"
    assert all(sc.enabled_units == list(ALL_UNIT_TYPES) and sc.demonstrator_player == "both" for sc in reconciled)
