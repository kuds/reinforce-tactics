"""AlphaZeroTrainer: the arena gate, stop and resume, the replay buffer file, seeding, and the settings a checkpoint records."""

import dataclasses
import inspect
import logging
from typing import Any

import numpy as np
import pytest
import torch

from reinforcetactics.core.game_state import GameState
from reinforcetactics.core.unit import Unit
from reinforcetactics.rl import alphazero_trainer
from reinforcetactics.rl.alphazero_trainer import (
    FINAL_CHECKPOINT,
    INTERRUPTED_CHECKPOINT,
    REPLAY_BUFFER_FILE,
    AlphaZeroTrainer,
    ReplayBuffer,
    StopRequested,
    material_value,
    self_play_game,
    trainer_kwargs,
)
from reinforcetactics.rl.config import AlphaZeroConfig
from reinforcetactics.rl.mcts import MCTS
from reinforcetactics.rl.runtime import seed_everything
from reinforcetactics.utils.file_io import FileIO

BEGINNER_MAP = "maps/1v1/beginner.csv"


@pytest.fixture(autouse=True)
def _one_torch_thread():
    """These networks are tiny: more threads only fight over the cores (and a loaded machine makes that minutes)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _trainer(checkpoint_dir, **overrides) -> AlphaZeroTrainer:
    settings: dict[str, Any] = dict(
        map_file=BEGINNER_MAP,
        num_res_blocks=1,
        channels=8,
        num_simulations=2,
        batch_size=4,
        epochs_per_iteration=1,
        games_per_iteration=1,
        num_iterations=2,
        max_game_steps=6,
        eval_games=0,
        eval_batch_size=1,
        checkpoint_dir=str(checkpoint_dir),
        seed=3,
    )
    settings.update(overrides)
    return AlphaZeroTrainer(**settings)


def _weights(trainer: AlphaZeroTrainer) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in trainer.network.state_dict().items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def _examples_equal(a: tuple, b: tuple) -> bool:
    return len(a) == len(b) and all(
        np.array_equal(x, y) and x.dtype == y.dtype if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b, strict=True)
    )


# ----------------------------------------------------------------------------- the arena gate


class TestArenaGate:
    def test_an_all_draw_arena_keeps_the_training(self, tmp_path, monkeypatch):
        """Draws score 0.5, below the 0.55 threshold: the net used to go back to its initial weights every time."""
        trainer = _trainer(tmp_path, num_iterations=2, eval_games=2, eval_interval=1, eval_win_threshold=0.55)
        initial = _weights(trainer)
        monkeypatch.setattr(trainer, "_play_eval_game", lambda *args, **kwargs: None)  # every arena game a draw

        history = trainer.train()

        assert history["eval_score"] == [0.5, 0.5] and history["accepted"] == [False, False]
        assert not _same(_weights(trainer), initial), "the training was discarded"
        # The best network is still the one the arena last promoted: the initial one.
        assert _same(trainer._best_network_state, initial)
        final = torch.load(tmp_path / FINAL_CHECKPOINT, weights_only=True)
        assert not _same(final["model_state_dict"], initial)
        assert _same(final["best_model_state_dict"], initial)

    def test_revert_mode_still_goes_back_to_the_best_network(self, tmp_path, monkeypatch):
        trainer = _trainer(tmp_path, eval_games=2, eval_interval=1, gate_mode="revert")
        initial = _weights(trainer)
        monkeypatch.setattr(trainer, "_play_eval_game", lambda *args, **kwargs: None)

        trainer.train()

        assert _same(_weights(trainer), initial)
        assert trainer.optimizer.state_dict()["state"] == {}

    def test_a_score_at_the_threshold_promotes(self, tmp_path, monkeypatch):
        trainer = _trainer(tmp_path, num_iterations=1, eval_games=2, eval_interval=1, eval_win_threshold=0.5)
        initial = _weights(trainer)
        monkeypatch.setattr(trainer, "_play_eval_game", lambda *args, **kwargs: None)

        history = trainer.train()

        assert history["accepted"] == [True]
        assert _same(trainer._best_network_state, _weights(trainer)) and not _same(trainer._best_network_state, initial)

    def test_the_arena_runs_every_eval_interval_iterations(self, tmp_path, monkeypatch):
        """It was a hard-coded ``iteration % 5``, so a run shorter than 5 iterations never evaluated."""
        trainer = _trainer(tmp_path, num_iterations=4, eval_games=2, eval_interval=2)
        monkeypatch.setattr(trainer, "_play_eval_game", lambda *args, **kwargs: None)

        history = trainer.train()

        assert history["eval_score"] == [None, 0.5, None, 0.5]
        assert history["accepted"] == [None, False, None, False]

    def test_no_eval_games_means_no_arena(self, tmp_path, monkeypatch):
        trainer = _trainer(tmp_path, eval_games=0, eval_interval=1)
        monkeypatch.setattr(trainer, "_evaluation_phase", lambda *args: pytest.fail("the arena ran"))

        history = trainer.train()

        assert history["eval_score"] == [None, None] and history["accepted"] == [None, None]

    @pytest.mark.parametrize(
        "bad", [{"gate_mode": "none"}, {"truncation_value": "gold"}, {"eval_interval": 0}, {"checkpoint_interval": 0}]
    )
    def test_bad_settings_are_refused(self, tmp_path, bad):
        with pytest.raises(ValueError, match=next(iter(bad))):
            _trainer(tmp_path, **bad)


# ----------------------------------------------------------------------------- truncated games


class TestTruncationValue:
    def _game(self) -> GameState:
        return GameState(FileIO.load_map(BEGINNER_MAP), num_players=2, seed=0)

    def test_material_value_is_zero_sum_bounded_and_follows_material(self):
        game = self._game()
        assert material_value(game, 1) == pytest.approx(0.0) == material_value(game, 2)

        hq = next(tile for row in game.grid.tiles for tile in row if tile.type == "h" and tile.player == 1)
        for _ in range(3):
            game.units.append(Unit("W", hq.x, hq.y, player=1, stats=game.unit_data["W"]))
        ahead, behind = material_value(game, 1), material_value(game, 2)
        assert 0.0 < ahead < 0.5 and behind == pytest.approx(-ahead)

        for _ in range(200):
            game.units.append(Unit("W", hq.x, hq.y, player=1, stats=game.unit_data["W"]))
        assert 0.49 < material_value(game, 1) <= 0.5

    def test_a_damaged_unit_counts_for_less(self):
        game = self._game()
        unit = Unit("W", 0, 0, player=1, stats=game.unit_data["W"])
        game.units.append(unit)
        whole = material_value(game, 1)
        unit.health = unit.max_health // 2
        assert 0.0 < material_value(game, 1) < whole

    def _cut_game(self, truncation_value: str) -> list[tuple]:
        torch.manual_seed(0)
        trainer_net = _trainer_net()
        mcts = MCTS(trainer_net, grid_width=6, grid_height=6, num_simulations=2, seed=0)
        examples, winner = self_play_game(
            mcts,
            FileIO.load_map(BEGINNER_MAP),
            max_steps=12,
            temperature_threshold=30,
            seed=5,
            truncation_value=truncation_value,
        )
        assert winner is None and len(examples) == 12
        return examples

    def test_zero_gives_every_cut_game_a_zero_target(self):
        assert {example[5] for example in self._cut_game("zero")} == {0.0}

    def test_the_trainer_values_a_cut_game_by_material_by_default(self, tmp_path, monkeypatch):
        """The default was "zero": a new network's games are nearly all cut, so every value target was 0."""
        monkeypatch.setattr(alphazero_trainer, "material_value", lambda game_state, player: 0.25 if player == 1 else -0.25)
        trainer = _trainer(tmp_path)
        assert trainer.train()["self_play_draws"] == [1, 1]
        assert trainer.replay_buffer.buffer[0][5] == 0.25
        assert {example[5] for example in trainer.replay_buffer.buffer} <= {0.25, -0.25}

    def test_material_gives_each_player_of_a_cut_game_its_side_of_the_final_position(self, monkeypatch):
        monkeypatch.setattr(alphazero_trainer, "material_value", lambda game_state, player: 0.25 if player == 1 else -0.25)
        examples = self._cut_game("material")
        # Twelve actions: P1's turn, and P2's if P1 ended its own.
        assert examples[0][5] == 0.25
        assert {example[5] for example in examples} <= {0.25, -0.25}

    def test_a_decided_game_is_worth_its_outcome_in_either_mode(self, monkeypatch):
        monkeypatch.setattr(alphazero_trainer, "material_value", lambda game_state, player: pytest.fail("not a cut game"))

        class OneActionWin:
            """Stands in for a search: the first action ends the game."""

            grid_width = grid_height = 6
            fog_of_war = False
            reuse_tree = False

            def reset_tree(self):
                pass

            def select_action_with_info(self, game_state, temperature, add_noise):
                game_state._set_game_over(winner=2, end_reason="resign")
                return 0, np.zeros(18 * 36, dtype=np.float32), {"key": "end_turn", "action": {}}

        examples, winner = self_play_game(OneActionWin(), FileIO.load_map(BEGINNER_MAP), seed=0, truncation_value="material")
        assert winner == 2 and [example[5] for example in examples] == [-1.0]  # P1 moved, P2 won

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="truncation_value"):
            self_play_game(None, None, truncation_value="gold")


def _trainer_net():
    from reinforcetactics.rl.alphazero_net import AlphaZeroNet

    return AlphaZeroNet(grid_height=6, grid_width=6, num_res_blocks=1, channels=8).eval()


# ----------------------------------------------------------------------------- the replay buffer file


class TestReplayBufferFile:
    def _examples(self, n: int, *, fog: bool = False, seed: int = 0) -> list[tuple]:
        rng = np.random.default_rng(seed)
        size = 18 * 36
        examples = []
        for _ in range(n):
            mask = (rng.random(size) < 0.05).astype(np.float32)
            mask[13 * 36] = 1.0
            policy = np.zeros(size, dtype=np.float32)
            legal = np.flatnonzero(mask)
            policy[legal] = rng.dirichlet(np.ones(len(legal))).astype(np.float32)
            example: tuple = (
                rng.random((6, 6, 11)).astype(np.float32),
                rng.random((6, 6, 16)).astype(np.float32),
                rng.random(5).astype(np.float32),
                mask,
                policy,
                float(rng.choice([-1.0, 0.0, 1.0, 0.123456789])),
            )
            if fog:
                example = (*example, rng.integers(0, 3, (6, 6)).astype(np.uint8))
            examples.append(example)
        return examples

    @pytest.mark.parametrize("fog", [False, True])
    def test_save_and_load_give_back_the_same_buffer(self, tmp_path, monkeypatch, fog):
        monkeypatch.setattr(alphazero_trainer, "_BUFFER_CHUNK", 4)  # several chunks, the last one short
        buffer = ReplayBuffer(capacity=10)
        buffer.push(self._examples(14, fog=fog))  # wrapped: the ring position is 4
        path = tmp_path / REPLAY_BUFFER_FILE
        buffer.save(path, extra={"iteration": 7})

        restored = ReplayBuffer(capacity=10)
        record = restored.load(path)

        assert record["iteration"] == 7 and record["examples"] == 10
        assert restored._pos == buffer._pos == 4
        assert len(restored) == 10
        assert all(_examples_equal(a, b) for a, b in zip(restored.buffer, buffer.buffer, strict=True))
        assert not list(tmp_path.glob("*.partial"))
        # The same seeded shuffle draws the same batches from both.
        import random

        first = next(buffer.iter_epoch_batches(4, rng=random.Random(1)))
        again = next(restored.iter_epoch_batches(4, rng=random.Random(1)))
        assert all(_examples_equal(a, b) for a, b in zip(first, again, strict=True))

    def test_a_smaller_capacity_keeps_the_newest_examples(self, tmp_path):
        examples = self._examples(8)
        buffer = ReplayBuffer(capacity=6)
        buffer.push(examples)  # holds examples 2..7, wrapped
        buffer.save(tmp_path / "b.npz")

        smaller = ReplayBuffer(capacity=4)
        smaller.load(tmp_path / "b.npz")
        assert all(_examples_equal(a, b) for a, b in zip(smaller.buffer, examples[4:], strict=True))

        larger = ReplayBuffer(capacity=9)
        larger.load(tmp_path / "b.npz")
        assert all(_examples_equal(a, b) for a, b in zip(larger.buffer, examples[2:], strict=True))
        larger.push(examples[:1])
        assert len(larger) == 7

    def test_an_empty_buffer_round_trips(self, tmp_path):
        ReplayBuffer(capacity=3).save(tmp_path / "b.npz")
        restored = ReplayBuffer(capacity=3)
        restored.push(self._examples(2))
        assert restored.load(tmp_path / "b.npz")["examples"] == 0
        assert len(restored) == 0

    def test_a_file_that_is_not_a_buffer_is_refused(self, tmp_path):
        np.savez(tmp_path / "other.npz", a=np.zeros(3))
        with pytest.raises(ValueError, match="not a replay buffer"):
            ReplayBuffer(capacity=3).load(tmp_path / "other.npz")

    def test_the_file_is_much_smaller_than_the_examples(self, tmp_path):
        trainer = _trainer(tmp_path, num_iterations=1, max_game_steps=12)
        trainer.train()
        in_memory = sum(array.nbytes for example in trainer.replay_buffer.buffer for array in example[:5])
        assert (tmp_path / REPLAY_BUFFER_FILE).stat().st_size < in_memory / 5

    def test_the_shuffle_uses_the_given_generator(self):
        import random

        buffer = ReplayBuffer(capacity=50)
        buffer.push([(i,) for i in range(50)])
        order = [[ex[0] for ex in batch] for batch in buffer.iter_epoch_batches(10, rng=random.Random(4))]
        again = [[ex[0] for ex in batch] for batch in buffer.iter_epoch_batches(10, rng=random.Random(4))]
        other = [[ex[0] for ex in batch] for batch in buffer.iter_epoch_batches(10, rng=random.Random(5))]
        assert order == again != other


# ----------------------------------------------------------------------------- what a checkpoint records


class TestSettings:
    def test_a_checkpoint_records_every_constructor_argument(self, tmp_path):
        """The hand-written dict had fallen nine arguments behind the constructor."""
        trainer = _trainer(tmp_path, num_iterations=1, checkpoint_interval=3, max_batches_per_epoch=2)
        trainer.train()
        config = torch.load(tmp_path / FINAL_CHECKPOINT, weights_only=True)["config"]

        arguments = set(inspect.signature(AlphaZeroTrainer.__init__).parameters) - {"self", "start_iteration"}
        assert set(config) == arguments
        assert config == trainer.settings()
        assert (config["num_iterations"], config["games_per_iteration"], config["epochs_per_iteration"]) == (1, 1, 1)
        assert (config["checkpoint_interval"], config["max_batches_per_epoch"]) == (3, 2)
        assert config["checkpoint_dir"] == str(tmp_path) and config["grid_height"] == 6

    def test_every_config_field_is_a_trainer_argument(self):
        """A field added to AlphaZeroConfig reaches the trainer (and its checkpoints) or this fails."""
        arguments = set(inspect.signature(AlphaZeroTrainer.__init__).parameters)
        mapped = trainer_kwargs(AlphaZeroConfig())
        assert len(mapped) == len(dataclasses.fields(AlphaZeroConfig))
        assert set(mapped) <= arguments
        # What the section does not hold is what from_config() takes by keyword.
        assert arguments - set(mapped) == {
            "self",
            "map_file",
            "grid_height",
            "grid_width",
            "enabled_units",
            "fog_of_war",
            "seed",
            "checkpoint_dir",
            "device",
            "start_iteration",
        }

    def test_the_config_and_the_trainer_have_the_same_defaults(self):
        defaults = {
            name: parameter.default for name, parameter in inspect.signature(AlphaZeroTrainer.__init__).parameters.items()
        }
        assert {name: defaults[name] for name in trainer_kwargs(AlphaZeroConfig())} == trainer_kwargs(AlphaZeroConfig())

    def test_from_config_builds_the_trainer_the_section_describes(self, tmp_path):
        section = AlphaZeroConfig(
            res_blocks=1,
            channels=8,
            iterations=3,
            games_per_iter=2,
            epochs_per_iter=4,
            buffer_size=77,
            eval_threshold=0.6,
            eval_interval=2,
            gate_mode="revert",
            truncation_value="zero",
            max_batches_per_epoch=5,
        )
        trainer = AlphaZeroTrainer.from_config(section, map_file=BEGINNER_MAP, checkpoint_dir=str(tmp_path), seed=1)
        assert (trainer.num_res_blocks, trainer.channels, trainer.num_iterations) == (1, 8, 3)
        assert (trainer.games_per_iteration, trainer.epochs_per_iteration, trainer.replay_buffer_size) == (2, 4, 77)
        assert (trainer.eval_win_threshold, trainer.eval_interval, trainer.gate_mode) == (0.6, 2, "revert")
        assert (trainer.truncation_value, trainer.max_batches_per_epoch) == ("zero", 5)
        assert trainer.replay_buffer.capacity == 77

    def test_trainer_kwargs_can_name_a_subset(self):
        assert trainer_kwargs(AlphaZeroConfig(iterations=9, lr=0.5), only=["iterations", "lr"]) == {
            "num_iterations": 9,
            "lr": 0.5,
        }

    def test_long_phases_report_progress_at_info(self, tmp_path, caplog):
        """Nothing was logged between "Iteration n" and the end of a phase, which on 20x20 maps is hours."""
        trainer = _trainer(tmp_path, num_iterations=1, games_per_iteration=2, epochs_per_iteration=2)
        with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.alphazero_trainer"):
            trainer.train()
        assert "Self-play game 1/2: cut after 6 actions" in caplog.text and "Self-play game 2/2" in caplog.text
        assert "Training pass 1/2: 3 batches" in caplog.text and "Training pass 2/2" in caplog.text

    def test_training_moves_the_network_towards_its_targets(self, tmp_path):
        """No test failed when the sign of the policy loss was flipped."""
        trainer = _trainer(tmp_path, num_iterations=1, epochs_per_iteration=20, lr=1e-2)
        trainer.train()
        grid, units, features, mask, _policy, _value = trainer.replay_buffer.buffer[0]
        legal = np.flatnonzero(mask)
        assert len(legal) > 1

        def outputs() -> tuple[np.ndarray, float]:
            trainer.network.eval()
            with torch.no_grad():
                logits, value = trainer.network(
                    *(torch.as_tensor(x[None], dtype=torch.float32) for x in (grid, units, features))
                )
            return torch.softmax(logits[0, legal], dim=0).numpy(), float(value)

        before, value_before = outputs()
        target = np.zeros_like(mask, dtype=np.float32)
        target[legal[before.argmin()]] = 1.0  # the action it likes least
        value_target = -1.0 if value_before > 0 else 1.0
        trainer.replay_buffer.clear()
        trainer.replay_buffer.push([(grid, units, features, mask, target, value_target)] * trainer.batch_size)
        trainer.network.train()
        trainer._training_phase()

        after, value_after = outputs()
        assert after[before.argmin()] > before.min() + 0.2
        assert abs(value_after - value_target) < abs(value_before - value_target)

    def test_periodic_checkpoints_follow_checkpoint_interval(self, tmp_path):
        """It was a hard-coded ``iteration % 10``."""
        trainer = _trainer(tmp_path, num_iterations=5, checkpoint_interval=2)
        trainer.train()
        assert sorted(path.name for path in tmp_path.glob("alphazero_*.pt")) == [
            FINAL_CHECKPOINT,
            "alphazero_iter_0002.pt",
            "alphazero_iter_0004.pt",
        ]
        statuses = {path.name: torch.load(path, weights_only=True)["status"] for path in tmp_path.glob("alphazero_*.pt")}
        assert statuses == {
            FINAL_CHECKPOINT: "completed",
            "alphazero_iter_0002.pt": "in_progress",
            "alphazero_iter_0004.pt": "in_progress",
        }


# ----------------------------------------------------------------------------- resume


class TestResume:
    def test_a_resumed_run_has_the_buffer_and_the_run_length_settings(self, tmp_path, caplog):
        """The buffer was not saved at all, and the script reset the three run-length settings to its own defaults."""
        first = _trainer(tmp_path, num_iterations=2, games_per_iteration=2, epochs_per_iteration=3)
        first.train()
        assert len(first.replay_buffer) == 24

        with caplog.at_level(logging.INFO, logger="reinforcetactics.rl.alphazero_trainer"):
            resumed = AlphaZeroTrainer.load_checkpoint(tmp_path / FINAL_CHECKPOINT, num_iterations=3)

        assert resumed.start_iteration == 2
        assert (resumed.games_per_iteration, resumed.epochs_per_iteration, resumed.num_iterations) == (2, 3, 3)
        assert resumed.checkpoint_dir == tmp_path
        assert resumed.replay_buffer_restored is True
        assert f"Loaded checkpoint from iteration 2: {tmp_path / FINAL_CHECKPOINT} (replay buffer: 24 examples)" in caplog.text
        assert len(resumed.replay_buffer) == 24
        assert all(
            _examples_equal(a, b) for a, b in zip(resumed.replay_buffer.buffer, first.replay_buffer.buffer, strict=True)
        )
        assert _same(_weights(resumed), _weights(first))

        history = resumed.train()
        assert history["iteration"] == [1, 2, 3]
        assert len(resumed.replay_buffer) == 36

    def test_a_missing_buffer_file_is_a_warning_not_a_silent_restart(self, tmp_path, caplog):
        _trainer(tmp_path, num_iterations=1).train()
        (tmp_path / REPLAY_BUFFER_FILE).unlink()

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.alphazero_trainer"):
            resumed = AlphaZeroTrainer.load_checkpoint(tmp_path / FINAL_CHECKPOINT)

        assert resumed.replay_buffer_restored is False and len(resumed.replay_buffer) == 0
        assert "resuming with an empty buffer" in caplog.text

    def test_the_run_directory_can_move(self, tmp_path):
        _trainer(tmp_path / "a", num_iterations=1).train()
        (tmp_path / "a").rename(tmp_path / "b")
        resumed = AlphaZeroTrainer.load_checkpoint(tmp_path / "b" / FINAL_CHECKPOINT)
        assert resumed.checkpoint_dir == tmp_path / "b" and len(resumed.replay_buffer) == 6

    def test_keyword_arguments_replace_the_checkpoints_settings(self, tmp_path):
        first = _trainer(tmp_path, num_iterations=1, max_batches_per_epoch=1, lr=1e-3, replay_buffer_size=100)
        first.train()

        resumed = AlphaZeroTrainer.load_checkpoint(
            tmp_path / FINAL_CHECKPOINT,
            checkpoint_dir=str(tmp_path / "next"),
            lr=5e-4,
            weight_decay=0.01,
            max_batches_per_epoch=None,
            replay_buffer_size=4,
            num_simulations=3,
        )

        assert resumed.checkpoint_dir == tmp_path / "next"
        assert resumed.max_batches_per_epoch is None  # a None replaces too
        assert resumed.mcts_kwargs["num_simulations"] == 3
        # The optimizer's restored state would otherwise keep the old rate.
        assert [group["lr"] for group in resumed.optimizer.param_groups] == [5e-4]
        assert [group["weight_decay"] for group in resumed.optimizer.param_groups] == [0.01]
        assert [group["lr"] for group in resumed._best_optimizer_state["param_groups"]] == [5e-4]
        assert len(resumed.replay_buffer) == 4
        assert all(
            _examples_equal(a, b) for a, b in zip(resumed.replay_buffer.buffer, first.replay_buffer.buffer[2:], strict=True)
        )

    @pytest.mark.parametrize("change", [{"num_res_blocks": 2}, {"channels": 16}, {"fog_of_war": True}])
    def test_another_network_is_refused(self, tmp_path, change):
        _trainer(tmp_path, num_iterations=1).train()
        with pytest.raises(ValueError, match=f"keeps the checkpoint's network; cannot change {next(iter(change))}"):
            AlphaZeroTrainer.load_checkpoint(tmp_path / FINAL_CHECKPOINT, **change)

    def test_a_map_of_another_size_is_refused(self, tmp_path):
        _trainer(tmp_path, num_iterations=1).train()
        with pytest.raises(ValueError, match="trained on a 6x6 grid"):
            AlphaZeroTrainer.load_checkpoint(tmp_path / FINAL_CHECKPOINT, map_file="maps/1v1/cavalry_charge.csv")

    def test_a_checkpoint_from_before_the_new_keys_still_resumes(self, tmp_path, caplog):
        """Run directories written before this change: fewer config keys, no buffer file, a shorter history."""
        trainer = _trainer(tmp_path, num_iterations=1, games_per_iteration=1)
        trainer.train()
        checkpoint = torch.load(tmp_path / FINAL_CHECKPOINT, weights_only=True)
        old_keys = (
            "map_file grid_height grid_width num_simulations c_puct dirichlet_alpha dirichlet_epsilon num_res_blocks "
            "channels fog_of_war replay_buffer_size batch_size lr weight_decay max_game_steps temperature_threshold "
            "eval_games eval_win_threshold eval_batch_size reuse_tree enabled_units seed"
        ).split()
        checkpoint["config"] = {key: checkpoint["config"][key] for key in old_keys}
        for key in ("status", "replay_buffer"):
            del checkpoint[key]
        for key in ("eval_score", "accepted"):
            del checkpoint["history"][key]
        old_dir = tmp_path / "old"
        old_dir.mkdir()
        torch.save(checkpoint, old_dir / "alphazero_final.pt")

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.alphazero_trainer"):
            resumed = AlphaZeroTrainer.load_checkpoint(old_dir / "alphazero_final.pt", num_iterations=2)

        assert "does not record" in caplog.text and "games_per_iteration=25" in caplog.text
        assert "num_iterations" not in caplog.text.split("does not record")[1].split("; using")[0]  # it was given
        assert resumed.truncation_value == "zero"  # what those runs did, not the later default
        assert resumed.history["eval_score"] == [None] and resumed.history["accepted"] == [None]
        assert resumed.checkpoint_dir == old_dir and resumed.replay_buffer_restored is False
        resumed.games_per_iteration = 1
        assert resumed.train()["iteration"] == [1, 2]
        assert resumed.history["eval_score"] == [None, None]


# ----------------------------------------------------------------------------- stopping


class _StopAfter:
    """A ``should_stop`` that turns true once ``trigger()`` has been called."""

    def __init__(self):
        self.stop = False
        self.polls = 0

    def __call__(self) -> bool:
        self.polls += 1
        return self.stop


def _run_to_completion(directory) -> AlphaZeroTrainer:
    seed_everything(11)
    trainer = _trainer(directory, num_iterations=3, games_per_iteration=2, eval_games=2, eval_interval=1, seed=11)
    trainer.train()
    return trainer


class TestStopAndResume:
    def test_a_stop_during_self_play_drops_the_iteration_and_resumes_to_the_same_result(self, tmp_path):
        """Stop in the second game of iteration 2: the first game is not kept, and the resumed run replays both."""
        reference = _run_to_completion(tmp_path / "reference")

        seed_everything(11)
        trainer = _trainer(tmp_path / "run", num_iterations=3, games_per_iteration=2, eval_games=2, eval_interval=1, seed=11)
        stop = _StopAfter()
        games = []
        play = trainer._self_play_phase

        def self_play_that_gets_stopped():
            games.append(len(trainer.history["iteration"]))
            if len(games) == 2:  # iteration 2
                real_poll = trainer._should_stop

                def poll():
                    stop.stop = stop.polls >= 8  # a few actions into the second game
                    return real_poll()

                trainer._should_stop = poll
            return play()

        trainer._self_play_phase = self_play_that_gets_stopped
        history = trainer.train(should_stop=stop)

        assert trainer.stopped_early is True
        assert history["iteration"] == [1]
        assert len(trainer.replay_buffer) == 12  # iteration 1's two games only
        run = tmp_path / "run"
        assert (run / INTERRUPTED_CHECKPOINT).is_file() and not (run / FINAL_CHECKPOINT).exists()
        saved = torch.load(run / INTERRUPTED_CHECKPOINT, weights_only=True)
        assert (saved["iteration"], saved["status"]) == (1, "interrupted")
        assert saved["replay_buffer"]["pending_self_play"] is None

        resumed = AlphaZeroTrainer.load_checkpoint(run / INTERRUPTED_CHECKPOINT)
        assert (resumed.start_iteration, len(resumed.replay_buffer), resumed.num_iterations) == (1, 12, 3)
        resumed.train()

        assert resumed.stopped_early is False
        assert resumed.history == reference.history
        assert _same(_weights(resumed), _weights(reference))
        assert (run / FINAL_CHECKPOINT).is_file() and not (run / INTERRUPTED_CHECKPOINT).exists()

    @pytest.mark.parametrize("phase", ["training", "arena"])
    def test_a_stop_after_self_play_keeps_its_games_and_redoes_the_training(self, tmp_path, phase):
        """The games stay in the buffer, the weights go back to before the training, and the result is the same."""
        reference = _run_to_completion(tmp_path / "reference")

        seed_everything(11)
        trainer = _trainer(tmp_path / "run", num_iterations=3, games_per_iteration=2, eval_games=2, eval_interval=1, seed=11)
        stop = _StopAfter()
        before_training = {}
        original = {"training": trainer._training_phase, "arena": trainer._evaluation_phase}

        def training_phase():
            if len(trainer.history["iteration"]) == 1:  # iteration 2
                before_training.update(_weights(trainer))
                stop.stop = phase == "training"
            return original["training"]()

        def evaluation_phase(best):
            stop.stop = len(trainer.history["iteration"]) == 1
            return original["arena"](best)

        trainer._training_phase = training_phase
        if phase == "arena":
            trainer._evaluation_phase = evaluation_phase
        history = trainer.train(should_stop=stop)

        assert trainer.stopped_early is True and history["iteration"] == [1]
        assert len(trainer.replay_buffer) == 24  # iteration 2's games are kept
        assert _same(_weights(trainer), before_training), "the half-done training was kept"
        run = tmp_path / "run"
        saved = torch.load(run / INTERRUPTED_CHECKPOINT, weights_only=True)
        assert saved["iteration"] == 1 and _same(saved["model_state_dict"], before_training)
        assert saved["replay_buffer"]["pending_self_play"]["iteration"] == 2
        assert saved["replay_buffer"]["examples"] == 24

        resumed = AlphaZeroTrainer.load_checkpoint(run / INTERRUPTED_CHECKPOINT)
        resumed._self_play_phase = _counting(resumed, played := [])
        resumed.train()

        assert played == [3], "iteration 2's games were played again (or iteration 3's were not played)"
        assert resumed.history == reference.history
        assert _same(_weights(resumed), _weights(reference))

    def test_a_stop_before_the_first_iteration_saves_the_starting_point(self, tmp_path):
        trainer = _trainer(tmp_path)
        initial = _weights(trainer)
        history = trainer.train(should_stop=lambda: True)

        assert trainer.stopped_early is True and history["iteration"] == []
        saved = torch.load(tmp_path / INTERRUPTED_CHECKPOINT, weights_only=True)
        assert saved["iteration"] == 0 and _same(saved["model_state_dict"], initial)
        assert (tmp_path / "training_history.json").is_file()

    def test_a_crash_leaves_no_final_checkpoint(self, tmp_path, monkeypatch):
        """``alphazero_final.pt`` used to be written from a ``finally``: a crashed run looked like a finished one."""
        trainer = _trainer(tmp_path)

        def broken():
            raise RuntimeError("out of memory")

        monkeypatch.setattr(trainer, "_training_phase", broken)
        with pytest.raises(RuntimeError, match="out of memory"):
            trainer.train()

        assert not list(tmp_path.glob("alphazero_*.pt"))
        assert (tmp_path / "training_history.json").is_file()

    def test_the_trainer_installs_no_signal_handlers(self, tmp_path):
        import signal

        seen = []
        trainer = _trainer(tmp_path, num_iterations=1)
        play = trainer._self_play_phase

        def self_play():
            seen.append((signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)))
            return play()

        trainer._self_play_phase = self_play
        before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
        trainer.train()
        assert seen == [before]

    def test_self_play_game_stops_between_actions(self):
        polls = []

        def should_stop():
            polls.append(1)
            return len(polls) == 3

        mcts = MCTS(_trainer_net(), grid_width=6, grid_height=6, num_simulations=2, seed=0)
        with pytest.raises(StopRequested):
            self_play_game(mcts, FileIO.load_map(BEGINNER_MAP), max_steps=10, seed=0, should_stop=should_stop)
        assert len(polls) == 3


def _counting(trainer: AlphaZeroTrainer, played: list):
    """Wrap the trainer's self-play phase so ``played`` lists the iterations whose games were played."""
    phase = trainer._self_play_phase

    def wrapped():
        played.append(len(trainer.history["iteration"]) + 1)
        return phase()

    return wrapped


# ----------------------------------------------------------------------------- seeding


class TestSeeding:
    def test_two_runs_with_one_seed_end_with_the_same_weights(self, tmp_path):
        """The network's init, the replay shuffle and (on random maps) the maps used to be unseeded."""
        runs = []
        for name in ("a", "b"):
            seed_everything(5)
            trainer = _trainer(tmp_path / name, seed=5, eval_games=2, eval_interval=1, batch_size=2)
            trainer.train()
            runs.append(trainer)
        assert _same(_weights(runs[0]), _weights(runs[1]))
        assert runs[0].history == runs[1].history
        assert all(
            _examples_equal(a, b) for a, b in zip(runs[0].replay_buffer.buffer, runs[1].replay_buffer.buffer, strict=True)
        )

    def test_another_seed_gives_another_run(self, tmp_path):
        weights = []
        for seed in (5, 6):
            seed_everything(seed)
            trainer = _trainer(tmp_path / str(seed), seed=seed, num_iterations=1)
            trainer.train()
            weights.append(_weights(trainer))
        assert not _same(*weights)

    def test_random_maps_are_seeded(self, tmp_path, monkeypatch):
        """``map_file: null``: the arena's map and every self-play game's map come from the run's seed."""
        seeds = []
        generate = FileIO.generate_random_map

        def recording(width, height, num_players=2, *, seed=None):
            seeds.append(seed)
            return generate(width, height, num_players, seed=seed)

        monkeypatch.setattr(FileIO, "generate_random_map", staticmethod(recording))
        maps = []
        for name in ("a", "b"):
            trainer = _trainer(
                tmp_path / name, map_file=None, grid_height=8, grid_width=8, num_iterations=1, games_per_iteration=2, seed=9
            )
            maps.append(trainer.map_data.to_numpy().tolist())
            trainer.train()
        assert maps[0] == maps[1]
        assert None not in seeds and len(seeds) == 6
        assert seeds[:3] == seeds[3:] and len(set(seeds[:3])) == 3  # the arena map and two different game maps

    def test_an_unseeded_trainer_seeds_nothing(self, tmp_path, monkeypatch):
        seeds = []
        generate = FileIO.generate_random_map

        def recording(width, height, num_players=2, *, seed=None):
            seeds.append(seed)
            return generate(width, height, num_players, seed=seed)

        monkeypatch.setattr(FileIO, "generate_random_map", staticmethod(recording))
        trainer = _trainer(tmp_path, map_file=None, grid_height=8, grid_width=8, num_iterations=1, seed=None)
        trainer.train()
        assert seeds == [None, None]

    def test_the_constructor_does_not_seed_torch(self, tmp_path):
        """Seeding torch is the caller's (train_alphazero.py, on fresh runs only): a resume must not rewind it."""
        torch.manual_seed(123)
        first = _weights(_trainer(tmp_path / "a", seed=3))
        second = _weights(_trainer(tmp_path / "b", seed=3))  # the generator has moved on
        torch.manual_seed(123)
        again = _weights(_trainer(tmp_path / "c", seed=3))
        assert _same(first, again) and not _same(first, second)
