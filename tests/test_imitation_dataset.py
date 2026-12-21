"""What a behaviour-cloning dataset records about its rows, and what is measured on held-out episodes.

A dataset used to be bare (observation, action, mask) rows. Nothing said which
game or seat a row came from, so there was no split that kept a game on one
side, no per-seat number, and no count of the demonstrations that were lost or
merely repeated:

- the recorder dropped actions the engine had carried out whenever its
  placeholder unit type was not purchasable (review azbc-5);
- a flat_discrete run reported exact-match accuracy under the action_type
  name (azbc-8);
- deterministic bots without ``stochastic_tiebreak`` replayed one game for
  every episode (azbcv-m4);
- without a map file every episode was played on a new unseeded random map,
  where the env plays all its episodes on one (env-verify-4).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reinforcetactics.core.game_state import GameState
from reinforcetactics.experiments.run_summary import BC_SCENARIO_SETTINGS
from reinforcetactics.rl import imitation
from reinforcetactics.rl.imitation import (
    DROP_ENGINE_REFUSED,
    DROP_FLAT_TRUNCATED,
    END_TURN_ACTION_IDX,
    BCStats,
    DemonstrationDataset,
    DemonstrationScenario,
    _ActionRecorder,
    behavior_clone,
    collect_demonstrations,
    collect_demonstrations_multi,
    evaluate_bc,
    format_scenario_stats_table,
    record_episode,
    save_bc_diagnostics,
    split_by_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER = str(REPO_ROOT / "maps" / "1v1" / "beginner.csv")  # 6x6
STARTER = str(REPO_ROOT / "maps" / "1v1" / "starter.csv")  # 6x6


def _scenario(name: str, map_file: str = BEGINNER, **overrides) -> DemonstrationScenario:
    settings = {
        "name": name,
        "map_file": map_file,
        "demonstrator": "medium",
        "opponent": "random",
        "n_episodes": 4,
        "max_turns": 8,
        "demonstrator_player": "both",
    }
    return DemonstrationScenario(**{**settings, **overrides})


@pytest.fixture(scope="module")
def both_seats() -> DemonstrationDataset:
    return collect_demonstrations(
        n_episodes=4,
        demonstrator="medium",
        opponent="random",
        map_file=BEGINNER,
        max_turns=10,
        seed=3,
        demonstrator_player="both",
        action_space_type="multi_discrete",
    )


@pytest.fixture(scope="module")
def flat_both_seats() -> DemonstrationDataset:
    return collect_demonstrations(
        n_episodes=4,
        demonstrator="medium",
        opponent="random",
        map_file=BEGINNER,
        max_turns=10,
        seed=3,
        demonstrator_player="both",
        action_space_type="flat_discrete",
        max_flat_actions=128,
    )


# ----------------------------------------------------------------------------- the recorder (azbc-5)


def test_a_non_purchase_is_recorded_when_the_first_enabled_unit_is_not_affordable():
    """The unit dimension of a move or end_turn is a placeholder; it used to be the first enabled unit, mask or not."""
    dataset = collect_demonstrations(
        n_episodes=2,
        demonstrator="medium",
        opponent="medium",
        map_file=BEGINNER,
        max_turns=30,
        seed=3,
        stochastic_tiebreak=True,
        engine_overrides={"unit_data": {"W": {"cost": 300}}},  # a Cleric (200) is affordable when a Warrior is not
        action_space_type="multi_discrete",
    )
    stats = dataset.scenario_stats[0]
    # Every action the engine carried out is a row.
    assert stats.dropped_accepted == 0
    assert len(dataset) == stats.accepted_actions
    # The case arose: some non-purchase rows carry another placeholder than
    # the Warrior's index 0 (those rows are the ones that used to be dropped).
    not_a_purchase = dataset.actions[dataset.actions[:, 0] != 0]
    assert (not_a_purchase[:, 1] != 0).any()
    # And every recorded component is one its mask allows, the unit included.
    offsets = np.cumsum([0, *dataset.dim_sizes])
    for row, action in enumerate(dataset.actions):
        assert all(dataset.masks_concat[row, offsets[dim] + int(value)] for dim, value in enumerate(action))


def _recorder(**kwargs):
    map_data = np.array([["p"] * 10 for _ in range(10)], dtype=object)
    map_data[0][0] = "h_1"
    map_data[9][9] = "h_2"
    game = GameState(map_data, num_players=2)
    recorder = _ActionRecorder(game, 1, 10, 10, list(game.enabled_units), fog_of_war=False, **kwargs)
    recorder.install()
    return game, recorder


def test_the_recorder_counts_what_it_does_not_record():
    game, recorder = _recorder()
    unit = game.place_unit("W", 2, 2, player=1)
    game.place_unit("W", 2, 3, player=1)

    assert game.move_unit(unit, 2, 3) is False  # onto an ally: the engine refuses
    assert recorder.accepted == 0 and dict(recorder.dropped) == {DROP_ENGINE_REFUSED: 1}

    assert game.move_unit(unit, 1, 2) is True
    assert recorder.accepted == 1 and len(recorder.demos) == 1 and dict(recorder.dropped) == {DROP_ENGINE_REFUSED: 1}


def test_an_action_a_truncated_flat_table_has_no_room_for_is_counted_not_silently_lost():
    game, recorder = _recorder(action_space_type="flat_discrete", max_flat_actions=2)
    unit = game.place_unit("W", 2, 2, player=1)

    assert game.move_unit(unit, 3, 2) is True  # carried out, but the 2-entry table dropped the moves first
    assert recorder.demos == []
    assert recorder.accepted == 1 and dict(recorder.dropped) == {DROP_FLAT_TRUNCATED: 1}


def test_lost_actions_reach_the_scenario_statistics_and_the_log(monkeypatch, caplog):
    """Past 1% of the carried-out actions it is a WARNING."""
    original = _ActionRecorder._snapshot

    def lose_end_turns(self, action):
        if int(action[0]) == END_TURN_ACTION_IDX:
            return imitation.DROP_MASK_ILLEGAL
        return original(self, action)

    monkeypatch.setattr(_ActionRecorder, "_snapshot", lose_end_turns)
    with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.imitation"):
        dataset = collect_demonstrations(
            n_episodes=1,
            demonstrator="medium",
            opponent="random",
            map_file=BEGINNER,
            max_turns=6,
            seed=1,
            scenario_name="lossy",
        )
    stats = dataset.scenario_stats[0]
    assert stats.dropped_accepted == stats.dropped[imitation.DROP_MASK_ILLEGAL] > 0
    assert stats.accepted_actions == len(dataset) + stats.dropped_accepted
    (record,) = [r for r in caplog.records if "are not in the dataset" in r.getMessage()]
    assert record.levelno == logging.WARNING and "lossy" in record.getMessage() and "mask_illegal" in record.getMessage()
    assert format_scenario_stats_table([stats]).splitlines()[2].split()[-1] == str(stats.dropped_accepted)


# ----------------------------------------------------------------------------- unique games (azbcv-m4)


def test_episodes_that_replay_one_game_are_counted_and_warned_about(caplog):
    kwargs = {"n_episodes": 3, "demonstrator": "medium", "opponent": "medium", "map_file": BEGINNER, "max_turns": 6, "seed": 5}
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"):
        same = collect_demonstrations(scenario_name="deterministic", **kwargs)
    stats = same.scenario_stats[0]
    assert (stats.total_games, stats.unique_games) == (3, 1)
    (record,) = caplog.records
    assert "3 episodes gave 1 unique game" in record.getMessage() and "stochastic_tiebreak" in record.getMessage()
    # The rows of the three episodes are the same rows.
    assert len({same.actions[same.episode_ids == ep].tobytes() for ep in range(3)}) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.imitation"):
        different = collect_demonstrations(stochastic_tiebreak=True, **kwargs)
    assert different.scenario_stats[0].unique_games == 3
    assert caplog.records == []


def test_the_same_game_recorded_from_the_other_seat_is_not_a_duplicate():
    dataset = collect_demonstrations(
        n_episodes=2,
        demonstrator="medium",
        opponent="medium",
        map_file=BEGINNER,
        max_turns=6,
        seed=5,
        demonstrator_player="both",
    )
    stats = dataset.scenario_stats[0]
    assert stats.unique_games == 2 and stats.seat_games == {1: 1, 2: 1}


def test_the_statistics_table_shows_unique_games():
    dataset = collect_demonstrations(
        n_episodes=2, demonstrator="medium", opponent="medium", map_file=BEGINNER, max_turns=4, seed=5, scenario_name="twice"
    )
    header, _rule, row, *_ = format_scenario_stats_table(dataset.scenario_stats).splitlines()
    assert header.split()[2:4] == ["games", "uniq"]
    assert row.split()[:6] == ["twice", "medium", "vs", "medium", "2", "1"]


# ----------------------------------------------------------------------------- generated maps (env-verify-4)


def _first_grid_of_each_episode(dataset: DemonstrationDataset) -> list[np.ndarray]:
    assert dataset.episode_ids is not None
    return [dataset.obs["grid"][np.flatnonzero(dataset.episode_ids == ep)[0]] for ep in np.unique(dataset.episode_ids)]


def test_without_a_map_file_every_episode_is_played_on_the_one_map_of_the_seed():
    """As the env does: one generated map per construction. It used to be a new unseeded map per episode."""
    from reinforcetactics.rl import make_maskable_env

    kwargs = {"n_episodes": 2, "demonstrator": "medium", "opponent": "random", "max_turns": 2}
    dataset = collect_demonstrations(seed=5, **kwargs)
    first, second = _first_grid_of_each_episode(dataset)
    np.testing.assert_array_equal(first, second)

    # The env given the same map seed trains on that map.
    env = make_maskable_env(opponent="noop", map_seed=5)
    try:
        observation, _info = env.reset(seed=0)
        np.testing.assert_array_equal(observation["grid"], first)
    finally:
        env.close()

    other_seed = collect_demonstrations(seed=6, **kwargs)
    assert not np.array_equal(_first_grid_of_each_episode(other_seed)[0], first)
    pinned = collect_demonstrations(seed=6, map_seed=5, **kwargs)
    np.testing.assert_array_equal(_first_grid_of_each_episode(pinned)[0], first)


def test_an_unseeded_collection_still_plays_all_its_episodes_on_one_map():
    dataset = collect_demonstrations(n_episodes=2, demonstrator="medium", opponent="random", max_turns=2, seed=None)
    first, second = _first_grid_of_each_episode(dataset)
    np.testing.assert_array_equal(first, second)


def test_record_episode_takes_the_map_seed():
    one = record_episode(demonstrator="medium", opponent="random", max_turns=2, seed=1, map_seed=9)
    two = record_episode(demonstrator="medium", opponent="random", max_turns=2, seed=2, map_seed=9)
    np.testing.assert_array_equal(one[0].obs["grid"], two[0].obs["grid"])


# ----------------------------------------------------------------------------- provenance and the split (azbc-14)


def test_every_row_knows_its_episode_seat_and_scenario(both_seats):
    dataset = both_seats
    n = len(dataset)
    assert dataset.episode_ids.shape == dataset.seats.shape == dataset.scenario_ids.shape == (n,)
    assert sorted(np.unique(dataset.episode_ids)) == [0, 1, 2, 3]
    # "both" alternates: even episodes from seat 1, odd ones from seat 2.
    assert all((dataset.seats[dataset.episode_ids == ep] == 1 + ep % 2).all() for ep in range(4))
    assert (dataset.scenario_ids == 0).all()


def test_provenance_survives_weights_and_the_shuffle():
    scenarios = [_scenario("beginner", weight=2.0), _scenario("starter", STARTER, n_episodes=2, weight=0.5)]
    dataset = collect_demonstrations_multi(scenarios, seed=11)
    assert sorted(np.unique(dataset.scenario_ids)) == [0, 1]
    # Episode ids are unique across scenarios, and a row's seat and scenario are its episode's.
    for episode in np.unique(dataset.episode_ids):
        rows = dataset.episode_ids == episode
        assert len(np.unique(dataset.scenario_ids[rows])) == 1 and len(np.unique(dataset.seats[rows])) == 1
    assert set(np.unique(dataset.episode_ids[dataset.scenario_ids == 0])) <= {0, 1, 2, 3}
    assert set(np.unique(dataset.episode_ids[dataset.scenario_ids == 1])) <= {4, 5}
    assert dataset.action_types.shape == dataset.episode_ids.shape
    assert dataset.heldout is None


def test_split_by_episode_keeps_every_game_on_one_side(both_seats):
    train, heldout = split_by_episode(both_seats, val_fraction=0.25, seed=0)
    assert heldout is not None
    assert len(train) + len(heldout) == len(both_seats)
    assert not set(np.unique(train.episode_ids)) & set(np.unique(heldout.episode_ids))
    # One episode of each seat's two is held out, so both seats are measured.
    assert sorted(np.unique(heldout.seats)) == [1, 2] and len(np.unique(heldout.episode_ids)) == 2
    # The statistics describe the games and stay with the training set.
    assert train.scenario_stats == both_seats.scenario_stats and heldout.scenario_stats == []
    # Seeded.
    again, heldout_again = split_by_episode(both_seats, val_fraction=0.25, seed=0)
    np.testing.assert_array_equal(heldout.episode_ids, heldout_again.episode_ids)


def test_split_by_episode_edges(both_seats):
    same, nothing = split_by_episode(both_seats, val_fraction=0.0)
    assert same is both_seats and nothing is None
    with pytest.raises(ValueError, match=r"val_fraction must be in \[0, 1\)"):
        split_by_episode(both_seats, val_fraction=1.0)
    # A group with one episode stays whole in the training set.
    single = collect_demonstrations(
        n_episodes=1, demonstrator="medium", opponent="random", map_file=BEGINNER, max_turns=4, seed=1
    )
    train, heldout = split_by_episode(single, val_fraction=0.5)
    assert heldout is None and len(train) == len(single)
    # Nothing is known about the rows of a dataset stacked by hand.
    bare = DemonstrationDataset.from_list(record_episode(map_file=BEGINNER, max_turns=4, seed=1))
    with pytest.raises(ValueError, match="records the episode of every row"):
        split_by_episode(bare, val_fraction=0.5)


def test_the_multi_scenario_split_comes_before_the_weights():
    """Upsampling duplicates rows; split afterwards, copies of one row would sit on both sides."""
    scenarios = [_scenario("beginner", weight=3.0), _scenario("starter", STARTER, weight=1.0)]
    dataset = collect_demonstrations_multi(scenarios, seed=11, val_fraction=0.25)
    heldout = dataset.heldout
    assert heldout is not None and heldout.heldout is None
    assert not set(np.unique(dataset.episode_ids)) & set(np.unique(heldout.episode_ids))
    # Each (scenario, seat) pair gives one of its two episodes.
    assert sorted({(int(s), int(p)) for s, p in zip(heldout.scenario_ids, heldout.seats)}) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    # The held-out rows are not resampled, only the training rows are.
    unweighted = collect_demonstrations_multi(
        [_scenario("beginner"), _scenario("starter", STARTER)], seed=11, val_fraction=0.25
    )
    assert len(heldout) == len(unweighted.heldout)
    assert len(dataset) > len(unweighted)
    with pytest.raises(ValueError, match="val_fraction"):
        collect_demonstrations_multi(scenarios, val_fraction=1.5)


def test_no_val_fraction_gives_the_dataset_it_always_gave():
    scenarios = [_scenario("beginner", weight=1.5), _scenario("starter", STARTER)]
    plain = collect_demonstrations_multi(scenarios, seed=11)
    explicit = collect_demonstrations_multi(scenarios, seed=11, val_fraction=0.0)
    np.testing.assert_array_equal(plain.actions, explicit.actions)
    np.testing.assert_array_equal(plain.obs["grid"], explicit.obs["grid"])


# ----------------------------------------------------------------------------- metrics (azbc-8, azbc-14)


def _model(dataset_kind: str):
    import torch
    from sb3_contrib import MaskablePPO

    from reinforcetactics.rl import make_maskable_env

    torch.set_num_threads(1)
    space: dict[str, Any] = (
        {"action_space_type": "flat_discrete", "max_flat_actions": 128}
        if dataset_kind == "flat"
        else {"action_space_type": "multi_discrete"}
    )
    env = make_maskable_env(map_file=BEGINNER, opponent="noop", **space)
    return env, MaskablePPO("MultiInputPolicy", env, n_steps=16, batch_size=16, seed=0, verbose=0, device="cpu")


def test_a_flat_dataset_records_the_action_type_of_every_table_entry(flat_both_seats):
    dataset = flat_both_seats
    assert dataset.flat_action_types.shape == dataset.masks_concat.shape and dataset.flat_action_types.dtype == np.int8
    rows = np.arange(len(dataset))
    # The entry the label indexes has the label's action type...
    np.testing.assert_array_equal(dataset.flat_action_types[rows, dataset.actions], dataset.action_types)
    # ...and the types end where the table does.
    np.testing.assert_array_equal(dataset.flat_action_types >= 0, dataset.masks_concat)
    # The table always ends with end_turn.
    last = dataset.masks_concat.sum(axis=1) - 1
    assert (dataset.flat_action_types[rows, last] == END_TURN_ACTION_IDX).all()


def test_flat_action_type_accuracy_is_not_exact_match_accuracy(flat_both_seats):
    """It was the same expression as full-action accuracy unless the observation carried descriptors."""
    import torch

    env, model = _model("flat")
    try:
        stats = behavior_clone(model, flat_both_seats, n_epochs=3, batch_size=32, learning_rate=1e-3, seed=0)
        measured = evaluate_bc(model.policy, flat_both_seats)
        # Checked against the table, by hand.
        policy = model.policy
        policy.set_training_mode(False)
        with torch.no_grad():
            dist = policy.get_distribution(
                {k: torch.as_tensor(v) for k, v in flat_both_seats.obs.items()},
                action_masks=torch.as_tensor(flat_both_seats.masks_concat),
            )
            predicted = dist.get_actions(deterministic=True).numpy().reshape(-1)
    finally:
        env.close()
    rows = np.arange(len(flat_both_seats))
    predicted_types = flat_both_seats.flat_action_types[rows, predicted]
    by_hand = float((predicted_types == flat_both_seats.action_types).mean())
    exact = float((predicted == flat_both_seats.actions).mean())
    assert measured["accuracy_action_type"] == pytest.approx(by_hand)
    assert measured["accuracy_full"] == pytest.approx(exact)
    # A right type with a wrong index happens (another target, another unit): the two differ.
    assert by_hand > exact
    assert stats[-1].accuracy_action_type > stats[-1].accuracy_full


def test_a_flat_dataset_without_table_types_reports_no_action_type_accuracy(flat_both_seats, tmp_path):
    """Not the exact-match number under another name: NaN in the stats, n/a in the log, null in the JSON."""
    import dataclasses

    bare = dataclasses.replace(flat_both_seats, flat_action_types=None)
    env, model = _model("flat")
    try:
        stats = behavior_clone(model, bare, n_epochs=1, batch_size=32, seed=0, val_dataset=bare)
    finally:
        env.close()
    assert np.isnan(stats[0].accuracy_action_type) and np.isnan(stats[0].val_accuracy_action_type)
    assert np.isnan(stats[0].val_end_turn_recall)
    assert 0.0 <= stats[0].accuracy_full <= 1.0 and 0.0 <= stats[0].val_accuracy_full <= 1.0

    saved = save_bc_diagnostics(bare, stats, tmp_path)

    def no_constants(name):
        raise AssertionError(f"{name} is not JSON")

    recorded = json.loads(saved["bc_training_stats_json"].read_text(encoding="utf-8"), parse_constant=no_constants)
    assert recorded["epochs"][0]["accuracy_action_type"] is None
    assert recorded["epochs"][0]["val_accuracy_action_type"] is None


def test_held_out_episodes_are_measured_after_every_epoch_per_seat(both_seats):
    train, heldout = split_by_episode(both_seats, val_fraction=0.25, seed=0)
    env, model = _model("multi")
    try:
        before = evaluate_bc(model.policy, heldout)
        stats = behavior_clone(model, train, n_epochs=2, batch_size=32, learning_rate=1e-3, seed=0, val_dataset=heldout)
        after = evaluate_bc(model.policy, heldout)
        was_training = model.policy.training
    finally:
        env.close()
    assert not was_training  # behavior_clone leaves the policy in eval mode, evaluate_bc as it found it
    final = stats[-1]
    assert final.val_loss == pytest.approx(after["loss"]) and final.val_loss < before["loss"]
    assert final.val_accuracy_action_type == pytest.approx(after["accuracy_action_type"])
    assert final.val_accuracy_full == pytest.approx(after["accuracy_full"])
    assert 0.0 <= final.val_end_turn_recall <= 1.0
    assert sorted(final.val_by_seat) == [1, 2]
    assert sum(seat["n"] for seat in final.val_by_seat.values()) == len(heldout) == after["n"]
    # The overall accuracy is the row-weighted mean of the seats'.
    weighted = sum(seat["n"] * seat["accuracy_full"] for seat in final.val_by_seat.values()) / len(heldout)
    assert final.val_accuracy_full == pytest.approx(weighted)


def test_without_a_val_dataset_the_stats_are_the_in_sample_ones(both_seats):
    env, model = _model("multi")
    try:
        (stat,) = behavior_clone(model, both_seats, n_epochs=1, batch_size=32, seed=0)
    finally:
        env.close()
    assert stat.val_loss is None and stat.val_accuracy_full is None and stat.val_by_seat == {}
    assert BCStats(epoch=1, loss=0.0, accuracy_action_type=0.0, accuracy_full=0.0).val_by_seat == {}


def test_the_diagnostics_describe_the_dataset_and_the_held_out_metrics(both_seats, tmp_path):
    train, heldout = split_by_episode(both_seats, val_fraction=0.25, seed=0)
    train.heldout = heldout
    env, model = _model("multi")
    try:
        stats = behavior_clone(model, train, n_epochs=1, batch_size=32, seed=0, val_dataset=heldout)
    finally:
        env.close()
    saved = save_bc_diagnostics(train, stats, tmp_path, bc_config={"n_epochs": 1})

    scenarios = json.loads(saved["scenario_stats_json"].read_text(encoding="utf-8"))
    summary = scenarios["dataset"]
    assert summary["rows"] == len(train) and summary["heldout_rows"] == len(heldout)
    assert sum(summary["rows_by_seat"].values()) == len(train) and sorted(summary["rows_by_seat"]) == ["1", "2"]
    assert sum(summary["heldout_rows_by_seat"].values()) == len(heldout)
    assert sum(summary["rows_by_action_type"]) == len(train)
    (scenario,) = scenarios["scenarios"]
    # The replicate check compares these per scenario (run_summary); a key the writer does not write is never compared.
    assert set(BC_SCENARIO_SETTINGS) <= set(scenario)
    assert scenario["unique_games"] == 4 and scenario["seat_games"] == {"1": 2, "2": 2}
    assert scenario["dropped_accepted"] == 0 and scenario["accepted_actions"] == len(both_seats)
    assert set(scenario["dropped"]) <= {DROP_ENGINE_REFUSED}

    (epoch,) = json.loads(saved["bc_training_stats_json"].read_text(encoding="utf-8"))["epochs"]
    assert epoch["val_loss"] == pytest.approx(stats[0].val_loss)
    assert sorted(epoch["val_by_seat"]) == ["1", "2"]
    assert epoch["val_by_seat"]["1"]["n"] == stats[0].val_by_seat[1]["n"]
    assert "uniq" in saved["table"]


# ----------------------------------------------------------------------------- end_turn precision and share (bc-3)


class _AlwaysEndTurn:
    """A multi_discrete policy whose greedy action is always end_turn."""

    device = "cpu"
    training = False

    def __init__(self, width: int) -> None:
        self.width = width

    def set_training_mode(self, mode: bool) -> None:
        self.training = mode

    def get_distribution(self, obs, action_masks):
        import torch

        width = self.width

        class _Distribution:
            def log_prob(self, actions):
                return torch.zeros(actions.shape[0])

            def get_actions(self, deterministic=True):
                predicted = torch.zeros((action_masks.shape[0], width), dtype=torch.long)
                predicted[:, 0] = END_TURN_ACTION_IDX
                return predicted

        return _Distribution()


def test_end_turn_precision_and_share_expose_a_clone_that_always_ends_its_turn(both_seats):
    """Recall alone was reported, and it is 1.0 for this policy; the precision and the share show it."""
    labels = imitation._dataset_action_types(both_seats) == END_TURN_ACTION_IDX
    assert 0.0 < labels.mean() < 0.5
    measured = evaluate_bc(_AlwaysEndTurn(both_seats.actions.shape[1]), both_seats)
    assert sorted(measured["by_seat"]) == [1, 2]
    for metrics, rows in [(measured, np.ones(len(both_seats), dtype=bool))] + [
        (measured["by_seat"][seat], both_seats.seats == seat) for seat in (1, 2)
    ]:
        assert metrics["end_turn_recall"] == 1.0 and metrics["end_turn_predicted_share"] == 1.0
        assert metrics["end_turn_label_share"] == pytest.approx(labels[rows].mean())
        assert metrics["end_turn_precision"] == pytest.approx(labels[rows].mean())


def test_end_turn_precision_and_share_reach_the_stats_the_log_and_the_json(both_seats, tmp_path, caplog):
    train, heldout = split_by_episode(both_seats, val_fraction=0.25, seed=0)
    env, model = _model("multi")
    try:
        with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.imitation"):
            (stat,) = behavior_clone(model, train, n_epochs=1, batch_size=32, seed=0, val_dataset=heldout)
        measured = evaluate_bc(model.policy, heldout)
    finally:
        env.close()
    assert stat.val_end_turn_precision == pytest.approx(measured["end_turn_precision"], nan_ok=True)
    assert stat.val_end_turn_predicted_share == pytest.approx(measured["end_turn_predicted_share"])
    assert stat.val_end_turn_label_share == pytest.approx(measured["end_turn_label_share"])
    assert stat.val_end_turn_label_share > 0.0
    for seat in (1, 2):
        assert {"end_turn_precision", "end_turn_predicted_share", "end_turn_label_share"} <= set(stat.val_by_seat[seat])
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("BC epoch 1/1")]
    assert "end_turn_precision=" in line and "end_turn_share=" in line and "(labels " in line
    assert "seat 1: " in line and "end_turn R/P=" in line

    saved = save_bc_diagnostics(train, [stat], tmp_path)
    (epoch,) = json.loads(saved["bc_training_stats_json"].read_text(encoding="utf-8"))["epochs"]
    assert epoch["val_end_turn_predicted_share"] == pytest.approx(stat.val_end_turn_predicted_share)
    assert epoch["val_end_turn_label_share"] == pytest.approx(stat.val_end_turn_label_share)
    assert "val_end_turn_precision" in epoch and "end_turn_precision" in epoch["val_by_seat"]["1"]
