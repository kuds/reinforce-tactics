"""What a checkpoint player must tell whoever records its games.

* eval-r01: ModelBot and AlphaZeroBot end their turn on an exception, so the
  game goes on and looks clean. They count the fault, keep its text, and
  raise it in ``strict`` mode; the tournament runner reads the count.
* eval-r06: a stochastic ModelBot samples from its own seeded generator, not
  from torch's global stream.
* eval-v01: a checkpoint played on a roster, turn clock or rule set other
  than the one it was trained with is named (and refused in ``strict`` mode).
* eval-v03: a checkpoint trained without a per-turn action cap is not capped
  at the legacy fallback of 50.

The ladder's side of the same findings is in ``test_bot_ladder_models.py``.
"""

import copy
import logging

import numpy as np
import pytest
import torch
from gymnasium import spaces

from reinforcetactics.core.game_state import GameState
from reinforcetactics.game import alphazero_bot, model_bot
from reinforcetactics.game.alphazero_bot import AlphaZeroBot
from reinforcetactics.game.model_bot import (
    UNCAPPED_ACTIONS_PER_UNIT,
    ModelBot,
    board_mismatches,
    env_default_max_actions_per_turn,
)
from reinforcetactics.rl.observation import GLOBAL_FEATURES_DIM, GRID_CHANNELS, UNIT_CHANNELS
from reinforcetactics.utils.file_io import FileIO
from tests.helpers.model_checkpoints import BEGINNER_MAP, TRAINED_ENV, save_tiny_maskable_ppo

pytest.importorskip("sb3_contrib")


def _game(**kwargs) -> GameState:
    return GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, **kwargs)


def _trained_game(**overrides) -> GameState:
    """A game with the settings the tiny checkpoints record."""
    return _game(**{**TRAINED_ENV, **overrides})


@pytest.fixture(scope="module")
def flat_ckpt(tmp_path_factory):
    return save_tiny_maskable_ppo(tmp_path_factory.mktemp("flat"))


@pytest.fixture(scope="module")
def multi_ckpt(tmp_path_factory):
    return save_tiny_maskable_ppo(tmp_path_factory.mktemp("multi"), action_space_type="multi_discrete")


@pytest.fixture(scope="module")
def feudal_ckpt(tmp_path_factory):
    """An untrained feudal checkpoint that records its env's settings (no per-turn cap), as a rollout leaves it."""
    from reinforcetactics.rl.feudal_rl import FeudalRLAgent, env_settings_of
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent="noop", max_steps=20)
    env.reset(seed=0)
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=1,
        device="cpu",
    )
    agent.env_settings = env_settings_of(env)
    path = tmp_path_factory.mktemp("feudal") / "feudal.pt"
    agent.save_checkpoint(str(path))
    env.close()
    return path


@pytest.fixture(autouse=True)
def _forget_reported_mismatches():
    model_bot._reported_mismatches.clear()
    yield
    model_bot._reported_mismatches.clear()


def _obs_space(size: int = 6) -> spaces.Dict:
    return spaces.Dict(
        {
            "grid": spaces.Box(0.0, 1.0, shape=(size, size, GRID_CHANNELS), dtype=np.float32),
            "units": spaces.Box(0.0, 1.0, shape=(size, size, UNIT_CHANNELS), dtype=np.float32),
            "global_features": spaces.Box(0.0, 1.0, shape=(GLOBAL_FEATURES_DIM,), dtype=np.float32),
        }
    )


class _Stub:
    """A model with only ``predict``: what a plain PPO/A2C/DQN checkpoint looks like to ModelBot."""

    def __init__(self, predict, stamp=None):
        self.observation_space = _obs_space()
        self.action_space = spaces.MultiDiscrete([10, 8, 6, 6, 6, 6])
        if stamp is not None:
            self.action_space.policy_env_settings = stamp
        self._predict = predict

    def predict(self, obs, deterministic=True):
        return self._predict(), None


def _boom():
    raise RuntimeError("boom")


# --------------------------------------------------------------------------
# eval-r01: a turn exception is counted, described, and raised when strict
# --------------------------------------------------------------------------


class TestTurnErrors:
    def test_tolerant_bot_counts_and_describes_the_exception_and_ends_its_turn(self, caplog):
        gs = _game()
        bot = ModelBot(gs, player=1, preloaded_model=_Stub(_boom))
        with caplog.at_level(logging.ERROR, logger="reinforcetactics.game.model_bot"):
            bot.take_turn()
        assert bot.turn_errors == 1
        assert bot.last_turn_error == "RuntimeError: boom"
        assert gs.current_player == 2  # the game goes on: only the counter says the turn was not played
        assert any("Error during model bot turn" in r.message for r in caplog.records)

    def test_strict_bot_raises_out_of_take_turn(self):
        gs = _game()
        bot = ModelBot(gs, player=1, strict=True, preloaded_model=_Stub(_boom))
        with pytest.raises(RuntimeError, match="boom"):
            bot.take_turn()
        assert bot.turn_errors == 1 and bot.last_turn_error == "RuntimeError: boom"
        assert gs.current_player == 1  # nothing was papered over

    def test_an_engine_exception_is_a_turn_error_not_an_invalid_action(self, monkeypatch):
        """The executor copy turned any exception into "invalid action"; the env's executor lets it through."""
        gs = _game()
        gs.player_gold[1] = 1000
        bot = ModelBot(gs, player=1, preloaded_model=_Stub(lambda: np.array([0, 0, 0, 0, 1, 0])))

        def broken(kind, action):
            raise KeyError("engine fault")

        monkeypatch.setattr(gs, "apply_action", broken)
        with pytest.raises(KeyError):
            bot._execute_action([0, 0, 0, 0, 1, 0])
        bot.take_turn()
        assert bot.turn_errors == 1 and bot.invalid_actions == 0
        assert "engine fault" in bot.last_turn_error

    def test_a_malformed_vector_is_still_only_an_invalid_action(self):
        bot = ModelBot(_game(), player=1)
        for bad in ([1, 0, 0], "abcdef", 5, [None] * 6, ["a"] * 6, [0, 99, 0, 0, 1, 0], [0, -1, 0, 0, 1, 0]):
            assert bot._execute_action(bad) is False

    @staticmethod
    def _alphazero_bot(monkeypatch, **kwargs):
        gs = _game()
        bot = AlphaZeroBot(gs, player=1, num_simulations=2, **kwargs)
        monkeypatch.setattr(bot.mcts, "select_action_with_info", lambda *a, **k: (0, None, {"key": "move", "action": {}}))

        def broken(game_state, key, action):
            raise RuntimeError("az boom")

        monkeypatch.setattr(alphazero_bot, "_execute_action_on_state", broken)
        return gs, bot

    def test_alphazero_tolerant_counts_and_describes(self, monkeypatch, caplog):
        gs, bot = self._alphazero_bot(monkeypatch)
        with caplog.at_level(logging.ERROR, logger="reinforcetactics.game.alphazero_bot"):
            bot.take_turn()
        assert bot.turn_errors == 1 and bot.last_turn_error == "RuntimeError: az boom"
        assert gs.current_player == 2
        # It used to be a DEBUG line: nothing on the console at all.
        assert any("AlphaZero action failed" in r.message for r in caplog.records)

    def test_alphazero_strict_raises(self, monkeypatch):
        gs, bot = self._alphazero_bot(monkeypatch, strict=True)
        with pytest.raises(RuntimeError, match="az boom"):
            bot.take_turn()
        assert bot.turn_errors == 1 and gs.current_player == 1


class TestTournamentFlagsTurnErrors:
    def _run(self, tmp_path, ckpt):
        from reinforcetactics.tournament import BotDescriptor, MapConfig, TournamentConfig, TournamentRunner

        config = TournamentConfig(
            name="model_errors",
            maps=[MapConfig(path=BEGINNER_MAP, max_turns=TRAINED_ENV["max_turns"])],
            games_per_side=1,
            max_turns=TRAINED_ENV["max_turns"],
            enabled_units=list(TRAINED_ENV["enabled_units"]),
            save_replays=False,
            output_dir=str(tmp_path / "out"),
        )
        return TournamentRunner(config).run([BotDescriptor.simple_bot("Simple"), BotDescriptor.model_bot("Model", str(ckpt))])

    def test_a_crashing_model_is_an_errored_game_not_a_result(self, tmp_path, flat_ckpt, monkeypatch):
        monkeypatch.setattr(ModelBot, "_predict_sb3", lambda self, obs: _boom())
        results = self._run(tmp_path, flat_ckpt)
        assert len(results.game_results) == 2
        for game in results.game_results:
            assert game.error is not None and "bot 'Model'" in game.error and "RuntimeError: boom" in game.error
            assert game.winner == 0 and game.winner_name == "Error"
        standings = {s.bot_name: s for s in results.get_standings()}
        assert standings["Model"].errors == 2 and standings["Model"].total_games == 0

    def test_a_working_model_still_plays_to_a_result(self, tmp_path, flat_ckpt):
        results = self._run(tmp_path, flat_ckpt)
        assert [g.error for g in results.game_results] == [None, None]


# --------------------------------------------------------------------------
# eval-r06: the stochastic bot's samples come from its own seeded stream
# --------------------------------------------------------------------------


def _actions_of_a_turn(ckpt, *, seed, global_seed, deterministic=False):
    """The 6-vectors a bot executes in its first three turns, with torch's global stream at ``global_seed``."""
    gs = _trained_game()
    gs.player_gold[1] = 500
    bot = ModelBot(gs, player=1, model_path=str(ckpt), deterministic=deterministic, seed=seed)
    executed = []
    execute = bot._execute_action
    bot._execute_action = lambda action: executed.append(np.asarray(action).tolist()) or execute(action)
    torch.manual_seed(global_seed)
    torch.rand(global_seed % 7)  # a different amount of prior use, as between ladder workers
    for _ in range(3):
        bot.take_turn()
        gs.end_turn()  # the opponent passes
    assert bot.turn_errors == 0
    return executed


class TestSeededSampling:
    @pytest.mark.parametrize("ckpt_name", ["flat_ckpt", "multi_ckpt"])
    def test_same_seed_same_actions_whatever_the_global_stream_holds(self, ckpt_name, request):
        ckpt = request.getfixturevalue(ckpt_name)
        first = _actions_of_a_turn(ckpt, seed=1234, global_seed=1)
        assert len(first) >= 3
        assert first == _actions_of_a_turn(ckpt, seed=1234, global_seed=99)
        # ...and it is the seed that decides them.
        others = [_actions_of_a_turn(ckpt, seed=s, global_seed=1) for s in (1, 2, 3)]
        assert any(other != first for other in others)

    def test_the_seeded_bot_leaves_the_global_stream_alone(self, flat_ckpt):
        gs = _trained_game()
        bot = ModelBot(gs, player=1, model_path=str(flat_ckpt), deterministic=False, seed=7)
        torch.manual_seed(5)
        before = torch.get_rng_state()
        bot.take_turn()
        assert torch.equal(before, torch.get_rng_state())

    def test_an_unseeded_stochastic_bot_still_samples_from_the_global_stream(self, flat_ckpt):
        """The GUI default: no seed, ``model.predict`` as before."""
        first = _actions_of_a_turn(flat_ckpt, seed=None, global_seed=1)
        assert first == _actions_of_a_turn(flat_ckpt, seed=None, global_seed=1)
        assert any(_actions_of_a_turn(flat_ckpt, seed=None, global_seed=g) != first for g in (2, 3, 4))

    def test_a_greedy_bot_ignores_the_seed(self, flat_ckpt):
        """A deterministic bot chooses what it always chose: the seed must not reach it."""
        greedy = _actions_of_a_turn(flat_ckpt, seed=None, global_seed=1, deterministic=True)
        assert greedy == _actions_of_a_turn(flat_ckpt, seed=42, global_seed=9, deterministic=True)
        bot = ModelBot(_trained_game(), player=1, model_path=str(flat_ckpt), deterministic=True, seed=42)
        assert bot._sampling_generator() is None

    def test_greedy_choice_is_model_predict(self, flat_ckpt):
        """The argmax goes through ``model.predict`` with the exact legal-action mask, as before the change."""
        gs = _trained_game()
        bot = ModelBot(gs, player=1, model_path=str(flat_ckpt))
        calls = []
        predict = bot.model.predict

        def recording(obs, **kwargs):
            calls.append(kwargs)
            return predict(obs, **kwargs)

        bot.model.predict = recording
        bot.take_turn()
        assert calls and all(c["deterministic"] is True and c["action_masks"].dtype == bool for c in calls)

    def test_a_model_that_can_only_use_the_global_stream_is_run_on_a_seeded_fork_of_it(self):
        """No actor-critic distribution to hand a generator to: ``predict`` draws from torch's global stream."""

        def draws(seed, global_seed):
            seen = []

            def predict():
                seen.append(int(torch.randint(0, 10**6, (1,)).item()))
                return np.array([1, 0, 0, 0, 0, 0]) if len(seen) < 3 else np.array([5, 0, 0, 0, 0, 0])

            bot = ModelBot(
                _game(),
                player=1,
                deterministic=False,
                seed=seed,
                max_invalid_actions_per_turn=10,
                preloaded_model=_Stub(predict),
            )
            torch.manual_seed(global_seed)
            before = torch.get_rng_state()
            bot.take_turn()
            assert torch.equal(before, torch.get_rng_state())
            return seen

        first = draws(11, global_seed=1)
        assert len(first) == 3 and len(set(first)) == 3  # a fresh seed per call, not one repeated draw
        assert first == draws(11, global_seed=2)
        assert first != draws(12, global_seed=1)

    def test_a_stochastic_feudal_bot_is_seeded_too(self, feudal_ckpt):
        def actions(seed, global_seed):
            gs = _game()
            gs.player_gold[1] = 500
            bot = ModelBot(gs, player=1, model_path=str(feudal_ckpt), deterministic=False, seed=seed)
            executed = []
            execute = bot._execute_action
            bot._execute_action = lambda action: executed.append(np.asarray(action).tolist()) or execute(action)
            torch.manual_seed(global_seed)
            bot.take_turn()
            assert bot.turn_errors == 0
            return executed

        first = actions(3, global_seed=1)
        assert first == actions(3, global_seed=77)
        assert any(actions(s, global_seed=1) != first for s in (4, 5, 6))


# --------------------------------------------------------------------------
# eval-v01: the checkpoint's recorded board settings against the live game
# --------------------------------------------------------------------------


class TestBoardMismatches:
    def test_nothing_recorded_nothing_compared(self):
        assert board_mismatches({}, _game(max_turns=5, enabled_units=["W"])) == []
        assert board_mismatches({"gold_scale": 1.0, "max_actions_per_turn": 3}, _game()) == []

    def test_matching_settings(self):
        recorded = {"max_turns": 8, "enabled_units": ["A", "W"], "engine_overrides": None}
        assert board_mismatches(recorded, _game(max_turns=8, enabled_units=["W", "A"])) == []
        # None means "every unit" / "no limit" on both sides.
        assert board_mismatches({"max_turns": None, "enabled_units": None}, _game()) == []

    def test_each_difference_is_named(self):
        recorded = {"max_turns": 8, "enabled_units": ["W"], "engine_overrides": {"starting_gold": 400}}
        found = board_mismatches(recorded, _game(max_turns=30))
        assert len(found) == 3
        assert found[0] == "max_turns: the checkpoint trained with 8, this game has 30"
        assert found[1].startswith("enabled_units: the checkpoint trained with W, this game has ")
        assert found[2] == (
            "engine_overrides: the checkpoint trained with {'starting_gold': 400}, this game has {'starting_gold': None}"
        )

    def test_two_spellings_of_the_same_rules_are_the_same_rules(self):
        default_gold = _game().starting_gold
        assert board_mismatches({"engine_overrides": {"starting_gold": default_gold}}, _game()) == []
        assert board_mismatches({"engine_overrides": {}}, _game(engine_overrides={"starting_gold": default_gold})) == []

    def test_an_overlay_this_build_cannot_resolve_is_reported(self):
        (found,) = board_mismatches({"engine_overrides": {"no_such_rule": 1}}, _game())
        assert found.startswith("engine_overrides: the recorded overlay {'no_such_rule': 1} is not valid in this build")


class TestModelBotChecksTheBoard:
    def test_a_matching_game_has_no_mismatch(self, flat_ckpt, caplog):
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.game.model_bot"):
            bot = ModelBot(_trained_game(), player=1, model_path=str(flat_ckpt), strict=True)
            bot.take_turn()
        assert bot.board_mismatches == [] and not caplog.records
        assert bot.training_record == str(flat_ckpt.parent / "config.json")

    def test_a_different_roster_and_turn_clock_are_warned_about_once(self, flat_ckpt, caplog):
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.game.model_bot"):
            bot = ModelBot(_game(max_turns=30), player=1, model_path=str(flat_ckpt))
            assert len(bot.board_mismatches) == 2
            # Loading alone says nothing: tournament discovery loads on a placeholder game.
            assert not caplog.records
            bot.take_turn()
            warned = [r.getMessage() for r in caplog.records]
            assert len(warned) == 2
            assert all(str(flat_ckpt) in w and "was trained on other settings than this game" in w for w in warned)
            assert "max_turns: the checkpoint trained with 8, this game has 30" in warned[0]
            assert "enabled_units: the checkpoint trained with A,W" in warned[1]
            # The next game's bot (a ladder builds one per game) does not repeat them.
            second_game = _game(max_turns=30)
            ModelBot(second_game, player=1, model_path=str(flat_ckpt)).take_turn()
            assert len(caplog.records) == 2

    def test_strict_refuses_naming_every_difference(self, flat_ckpt):
        with pytest.raises(ValueError, match="was trained on other settings than this game") as exc:
            ModelBot(_game(max_turns=30), player=1, model_path=str(flat_ckpt), strict=True)
        assert "max_turns: the checkpoint trained with 8, this game has 30" in str(exc.value)
        assert "enabled_units: the checkpoint trained with A,W" in str(exc.value)

    def test_a_preloaded_model_is_compared_through_its_path(self, flat_ckpt):
        from reinforcetactics.rl.saved_policy import load_saved_policy

        model = load_saved_policy(flat_ckpt, device="cpu")
        bot = ModelBot(_game(max_turns=30), player=1, model_path=str(flat_ckpt), preloaded_model=model)
        assert len(bot.board_mismatches) == 2
        # Without a path there is no record to read, so nothing is known.
        assert ModelBot(_game(max_turns=30), player=1, preloaded_model=model).board_mismatches == []

    def test_an_unreadable_record_is_a_warning_unless_strict(self, tmp_path, caplog):
        ckpt = save_tiny_maskable_ppo(tmp_path)
        (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.game.model_bot"):
            bot = ModelBot(_trained_game(), player=1, model_path=str(ckpt))
        assert bot.board_mismatches == [] and bot.training_record is None
        assert any("Could not read the training record" in r.getMessage() for r in caplog.records)
        with pytest.raises(Exception, match="config.json"):
            ModelBot(_trained_game(), player=1, model_path=str(ckpt), strict=True)


# --------------------------------------------------------------------------
# eval-v03: "trained without a cap" is not "no cap recorded"
# --------------------------------------------------------------------------


class TestActionBudget:
    def test_a_checkpoint_trained_without_a_cap_gets_the_safety_bound(self, flat_ckpt):
        gs = _trained_game()
        bot = ModelBot(gs, player=1, model_path=str(flat_ckpt))
        assert bot.model.action_space.policy_env_settings["max_actions_per_turn"] is None
        assert bot._max_actions_per_turn == UNCAPPED_ACTIONS_PER_UNIT * gs.max_units_per_player == 500

    def test_the_safety_bound_follows_the_games_unit_cap(self, flat_ckpt):
        gs = _trained_game(engine_overrides={"max_units_per_player": 7})
        assert ModelBot(gs, player=1, model_path=str(flat_ckpt))._max_actions_per_turn == 70

    def test_a_recorded_cap_is_used(self, tmp_path):
        ckpt = save_tiny_maskable_ppo(tmp_path, max_actions_per_turn=9)
        assert ModelBot(_trained_game(), player=1, model_path=str(ckpt))._max_actions_per_turn == 9

    def test_a_checkpoint_with_no_record_plays_under_the_envs_default(self):
        """A learner's env has no cap unless one is set, so neither has a snapshot of it that records none."""
        from reinforcetactics.rl.config import EnvConfig
        from reinforcetactics.rl.gym_env import StrategyGameEnv

        env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent=None)
        try:
            assert env.max_actions_per_turn is None
        finally:
            env.close()
        assert env_default_max_actions_per_turn() is None is EnvConfig().max_actions_per_turn
        stub = _Stub(lambda: np.array([5, 0, 0, 0, 0, 0]))
        assert ModelBot(_game(), player=1, preloaded_model=stub)._max_actions_per_turn == 500

    def test_the_no_record_budget_follows_the_env_default(self, monkeypatch):
        monkeypatch.setattr(model_bot, "env_default_max_actions_per_turn", lambda: 12)
        stub = _Stub(lambda: np.array([5, 0, 0, 0, 0, 0]))
        assert ModelBot(_game(), player=1, preloaded_model=stub)._max_actions_per_turn == 12
        # A bot that has no checkpoint yet starts from the same default.
        assert ModelBot(_game(), player=1)._max_actions_per_turn == 12

    @pytest.mark.parametrize(
        ("stamp", "expected"),
        [({"max_actions_per_turn": None}, 500), ({"max_actions_per_turn": 60}, 60), ({"gold_scale": 500.0}, 500)],
    )
    def test_the_turn_runs_to_the_budget(self, monkeypatch, stamp, expected):
        gs = _game()
        bot = ModelBot(gs, player=1, preloaded_model=_Stub(lambda: np.array([1, 0, 0, 0, 0, 1]), stamp=stamp))
        taken = []
        monkeypatch.setattr(bot, "_execute_action", lambda action: taken.append(action) is None)
        bot.take_turn()
        assert len(taken) == expected
        assert gs.current_player == 2

    def test_a_record_stands_in_for_a_missing_stamp(self, tmp_path):
        """A checkpoint from before the env stamped its settings: the record's "no cap" counts."""
        from sb3_contrib import MaskablePPO

        ckpt = save_tiny_maskable_ppo(tmp_path, max_actions_per_turn=None)
        model = MaskablePPO.load(str(ckpt), device="cpu")
        del model.action_space.policy_env_settings
        bot = ModelBot(_trained_game(), player=1, model_path=str(ckpt), preloaded_model=model)
        assert bot._max_actions_per_turn == 500

    def test_a_feudal_checkpoint_with_env_settings_but_no_cap_was_trained_without_one(self, feudal_ckpt):
        blob = torch.load(str(feudal_ckpt), map_location="cpu", weights_only=True)
        assert blob["hyperparams"]["gold_scale"] and "max_actions_per_turn" not in blob["hyperparams"]
        assert ModelBot(_game(), player=2, model_path=str(feudal_ckpt))._max_actions_per_turn == 500

        for key in ("gold_scale", "turn_scale", "unit_count_scale"):
            blob["hyperparams"].pop(key)
        bare = copy.deepcopy(blob)
        # No record either: the env's default, which is no cap, like the learner's.
        assert ModelBot(_game(), player=2, preloaded_feudal_ckpt=bare)._max_actions_per_turn == 500
