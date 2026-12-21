"""ModelBot carries an action out exactly as ``StrategyGameEnv.step`` does (review eval-r11).

ModelBot used to keep its own copy of the env's action executor; it now calls
``gym_env.execute_game_action``, the function ``step`` runs. These tests are
the differential that justified dropping the copy, kept as the contract: the
same actions on the same state give the same validity and the same game,
through both action spaces.
"""

import collections
import copy

import numpy as np
import pytest

from reinforcetactics.game.model_bot import ModelBot
from reinforcetactics.rl.gym_env import StrategyGameEnv, build_flat_actions

BEGINNER = "maps/1v1/beginner.csv"
MAX_FLAT = 2048
# Every unit type affordable from turn one, so the casters' actions
# (heal/cure, paralyze, haste and the two buffs) come up in a short game.
RICH = {"starting_gold": 3000}


def fingerprint(gs):
    """Everything about a game the next action can depend on."""
    units = sorted(
        (
            u.player,
            u.type,
            u.x,
            u.y,
            tuple(sorted((k, v) for k, v in vars(u).items() if isinstance(v, (bool, int, float)) and k not in ("x", "y"))),
        )
        for u in gs.units
    )
    tiles = tuple((t.x, t.y, t.type, t.player, t.health) for row in gs.grid.tiles for t in row)
    return units, tiles, dict(gs.player_gold), gs.current_player, gs.turn_number, gs.game_over, gs.winner


def _pick(rng, table):
    """A legal action: an action type drawn first, so the rare ones are not drowned out by moves."""
    by_type = collections.defaultdict(list)
    for index, vector in enumerate(table):
        by_type[int(vector[0])].append(index)
    indices = by_type[int(rng.choice(sorted(by_type)))]
    return int(indices[rng.integers(len(indices))])


def _env(space, seat, opponent):
    return StrategyGameEnv(
        map_file=BEGINNER,
        opponent=opponent,
        action_space_type=space,
        agent_seat=seat,
        max_steps=100_000,
        max_turns=40,
        max_flat_actions=MAX_FLAT,
        engine_overrides=RICH,
    )


def test_each_action_does_what_the_env_step_does():
    """One action at a time, on a copy of the env's state just before the env takes the same action.

    The opponent is a live bot, so the states have combat in them. In
    multi_discrete the actions include illegal combinations (the per-dimension
    masks over-approximate) and arbitrary vectors: the refusals must agree too.
    """
    valid_by_type: collections.Counter = collections.Counter()
    refused = 0
    for space in ("flat_discrete", "multi_discrete"):
        for seat in (1, 2):
            env = _env(space, seat, "random")
            rng = np.random.default_rng(7)
            env.reset(seed=11)
            for step in range(300):
                gs = env.game_state
                table = build_flat_actions(gs, seat, MAX_FLAT, version=env.flat_action_version)
                index = _pick(rng, table)
                action = index
                vector = table[index]
                if space == "multi_discrete":
                    draw = rng.random()
                    if draw < 0.25:  # one legal value per dimension: often an illegal combination
                        vector = np.array([rng.choice(np.flatnonzero(m)) if m.any() else 0 for m in env.action_masks()])
                    elif draw < 0.4:  # anything the action space can express
                        vector = np.array([rng.integers(10), rng.integers(8), *rng.integers(0, gs.grid.width, 4)])
                    action = vector

                snapshot = copy.deepcopy(gs)
                bot_valid = ModelBot(snapshot, player=seat)._execute_action(np.asarray(vector))
                _, _, terminated, truncated, info = env.step(action)

                assert bot_valid == bool(info["valid_action"]), (space, seat, step, vector)
                if int(vector[0]) == 5:
                    # The env has gone on to play the opponent's turn; the bot's
                    # executor ended the turn, as the env's does.
                    assert snapshot.game_over or snapshot.current_player != seat
                else:
                    assert fingerprint(snapshot) == fingerprint(env.game_state), (space, seat, step, vector)
                if bot_valid:
                    valid_by_type[int(vector[0])] += 1
                else:
                    refused += 1
                if terminated or truncated:
                    env.reset(seed=100 + step)
            env.close()
    # The comparison means something only if every branch of the executor ran.
    assert set(valid_by_type) == set(range(10)), sorted(valid_by_type.items())
    assert refused > 50


class _Replay:
    """An SB3 stand-in whose ``predict`` plays back recorded raw actions, then only ends its turn."""

    def __init__(self, env, script):
        self.observation_space = env.observation_space
        self.action_space = env.action_space  # carries the flat table version and the env's stamp
        self.script = list(script)
        self.flat = env.action_space_type == "flat_discrete"

    def predict(self, obs, deterministic=True, action_masks=None):
        if self.script:
            return self.script.pop(0), None
        if self.flat:  # end_turn is the table's last entry
            return np.int64(np.flatnonzero(np.asarray(action_masks))[-1]), None
        return np.array([5, 0, 0, 0, 0, 0]), None


@pytest.mark.parametrize("space", ["flat_discrete", "multi_discrete"])
def test_a_recorded_action_sequence_plays_the_same_game_through_the_bot(space):
    """A whole recorded sequence: through ``env.step``, and through the bot's own ``take_turn`` loop.

    The env's raw actions (table indices in flat_discrete, 6-vectors in
    multi_discrete) are recorded over several turns against a no-op opponent,
    then fed to a ModelBot as its model's predictions on a copy of the
    initial state. The two games must be the same at every turn boundary,
    so the bot's decode (its own legal-action table) and its executor both
    match the env's.
    """
    env = _env(space, 1, "noop")
    rng = np.random.default_rng(3)
    env.reset(seed=5)
    start = copy.deepcopy(env.game_state)

    script, boundaries, kinds = [], [], collections.Counter()
    turn = []
    for _ in range(400):
        table = build_flat_actions(env.game_state, 1, MAX_FLAT, version=env.flat_action_version)
        index = _pick(rng, table)
        vector = table[index]
        if space == "multi_discrete" and rng.random() < 0.3:
            vector = np.array([rng.choice(np.flatnonzero(m)) if m.any() else 0 for m in env.action_masks()])
        raw = np.int64(index) if space == "flat_discrete" else np.asarray(vector)
        _, _, terminated, truncated, info = env.step(raw)
        turn.append(raw)
        if info["valid_action"]:
            kinds[int(vector[0])] += 1
        if int(vector[0]) == 5 or terminated or truncated:
            script.extend(turn)
            boundaries.append(fingerprint(env.game_state))
            turn = []
        if terminated or truncated:
            break
    assert len(boundaries) >= 5 and len(kinds) >= 6, (len(boundaries), sorted(kinds.items()))
    assert env.action_space.policy_env_settings["max_actions_per_turn"] is None

    # deterministic=False and a large retry budget: an invalid action costs the
    # env nothing but a penalty, so the bot must not cut its turn short on one.
    bot = ModelBot(
        start, player=1, deterministic=False, max_invalid_actions_per_turn=10**6, preloaded_model=_Replay(env, script)
    )
    replayed = []
    for _ in boundaries:
        bot.take_turn()
        if not start.game_over:
            start.end_turn()  # the no-op opponent
        replayed.append(fingerprint(start))
    env.close()

    assert bot.turn_errors == 0
    assert not bot.model.script, "the bot stopped before the recorded sequence ended"
    assert replayed == boundaries
