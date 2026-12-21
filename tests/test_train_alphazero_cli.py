"""scripts/train/train_alphazero.py: settings, run directories, resume, stop signals, and a seeded run.

The script used to write every run into one ``checkpoints/alphazero``, state
its defaults a second time, restart a resumed run from the command-line
defaults with an empty replay buffer, and die on SIGTERM without a
checkpoint.
"""

import importlib.util
import json
import re
import signal
from pathlib import Path

import pytest
import torch

from reinforcetactics.rl.alphazero_trainer import (
    FINAL_CHECKPOINT,
    INTERRUPTED_CHECKPOINT,
    REPLAY_BUFFER_FILE,
    AlphaZeroTrainer,
)
from reinforcetactics.rl.config import AlphaZeroConfig, config_from_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
BEGINNER_MAP = "maps/1v1/beginner.csv"

# A run of a few seconds: a one-block network, two simulations a move, six-action games.
TINY = [
    "--map-file",
    BEGINNER_MAP,
    "--res-blocks",
    "1",
    "--channels",
    "8",
    "--num-simulations",
    "2",
    "--batch-size",
    "4",
    "--epochs-per-iter",
    "1",
    "--games-per-iter",
    "1",
    "--max-game-steps",
    "6",
    "--eval-games",
    "0",
    "--set",
    "alphazero.eval_batch_size=1",
    "--torch-threads",
    "1",
]


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "train" / "train_alphazero.py"
    spec = importlib.util.spec_from_file_location("train_alphazero_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _one_torch_thread():
    """These networks are tiny: more threads only fight over the cores. Also undoes ``--torch-threads``."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def stop_signals():
    """Put the SIGTERM / SIGINT handlers back (a test below raises SIGTERM for real)."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _usage_error(script, argv, capsys) -> str:
    with pytest.raises(SystemExit) as exit_info:
        script.parse_args(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


@pytest.fixture(scope="module")
def finished_run(script, tmp_path_factory):
    """A two-iteration run that ran to its end, through ``main``: (exit code, run directory)."""
    base = tmp_path_factory.mktemp("finished")
    threads = torch.get_num_threads()
    try:
        code = script.main([*TINY, "--iterations", "2", "--seed", "5", "--checkpoint-dir", str(base)])
    finally:
        torch.set_num_threads(threads)
    (run_dir,) = base.iterdir()
    return code, run_dir


# ----------------------------------------------------------------------------- settings


class TestSettings:
    def test_the_flags_take_the_config_defaults(self, script):
        """The parser stated every default again; they are the dataclass's now."""
        args = script.parse_args([])
        defaults = AlphaZeroConfig()
        assert args._cfg.alphazero == defaults
        for dest, path in script._ARG_TO_CONFIG_PATH.items():
            if path.startswith("alphazero."):
                assert getattr(args, dest) == getattr(defaults, path.split(".", 1)[1]), dest
        assert (args.checkpoint_dir, args.seed, args.device, args.torch_threads) == (
            "checkpoints/alphazero",
            None,
            "cpu",
            None,
        )

    def test_an_empty_config_file_changes_nothing(self, script, tmp_path):
        cfg = tmp_path / "empty.yaml"
        cfg.write_text("algorithm: alphazero\n", encoding="utf-8")
        with_file, without = script.parse_args(["--config", str(cfg)]), script.parse_args([])
        assert with_file._cfg.alphazero == without._cfg.alphazero
        assert {dest: getattr(with_file, dest) for dest in script._ARG_TO_CONFIG_PATH} == {
            dest: getattr(without, dest) for dest in script._ARG_TO_CONFIG_PATH
        }

    def test_the_whole_alphazero_section_reaches_the_trainer(self, script, tmp_path):
        """dirichlet_epsilon, eval_interval, gate_mode... were trainer arguments no config or flag could set."""
        cfg = tmp_path / "az.yaml"
        cfg.write_text(
            "algorithm: alphazero\n"
            "alphazero:\n"
            "  res_blocks: 1\n"
            "  channels: 8\n"
            "  eval_interval: 3\n"
            "  checkpoint_interval: 7\n"
            "  gate_mode: revert\n"
            "  dirichlet_epsilon: 0.1\n"
            "  reuse_tree: false\n"
            "env:\n"
            f"  map_file: {BEGINNER_MAP}\n"
            "  fog_of_war: true\n",
            encoding="utf-8",
        )
        args = script.parse_args(
            ["--config", str(cfg), "--strict", "--set", "alphazero.truncation_value=material", "--seed", "4"]
        )
        trainer = script.build_trainer(args, tmp_path / "run")

        assert (trainer.eval_interval, trainer.checkpoint_interval, trainer.gate_mode) == (3, 7, "revert")
        assert (trainer.dirichlet_epsilon, trainer.reuse_tree, trainer.truncation_value) == (0.1, False, "material")
        assert (trainer.fog_of_war, trainer.seed, trainer.map_file) == (True, 4, BEGINNER_MAP)
        assert trainer.checkpoint_dir == tmp_path / "run"

    def test_set_also_sets_a_field_that_has_a_flag(self, script):
        args = script.parse_args(["--set", "alphazero.iterations=7"])
        assert (args.iterations, args._cfg.alphazero.iterations) == (7, 7)

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--set", "alphazero.no_such_field=1"], "not a config field"),
            (["--set", "ppo.gamma=0.9"], "does not read this field"),
            (["--set", "alphazero.iterations=7", "--iterations", "8"], "set the same field"),
            (["--set", "alphazero.gate_mode=sometimes"], "gate_mode"),
            (["--set", "alphazero.eval_interval=0"], "eval_interval"),
            (["--set", "alphazero.eval_interval"], "KEY=VALUE"),
            (["--eval-games", "-1"], "eval_games"),
            (["--torch-threads", "0"], "--torch-threads must be >= 1"),
            (["--device", "gpu"], "invalid choice"),
        ],
    )
    def test_a_setting_that_cannot_be_used_is_a_usage_error(self, script, capsys, argv, message):
        assert message in _usage_error(script, argv, capsys)

    def test_no_eval_games_is_a_setting_not_an_error(self, script, tmp_path):
        """The trainer took eval_games=0 as "no arena" while the config refused it."""
        args = script.parse_args([*TINY, "--eval-games", "0"])
        assert args._cfg.alphazero.eval_games == 0
        assert script.build_trainer(args, tmp_path).eval_games == 0
        assert config_from_dict({"alphazero": {"eval_games": 0}}).alphazero.eval_games == 0
        with pytest.raises(ValueError, match="eval_games"):
            config_from_dict({"alphazero": {"eval_games": -1}})

    def test_device_auto_resolves_to_a_real_device(self, script, finished_run):
        _, run_dir = finished_run
        record = _json(run_dir / "config.json")
        assert record["device_requested"] == "cpu" and record["settings"]["device"] == "cpu"
        assert script.resolve_device("auto") in ("cpu", "cuda")


# ----------------------------------------------------------------------------- run directories


class TestRunDirectory:
    def test_every_run_gets_a_directory_of_its_own(self, script, tmp_path):
        """Two runs used to write alphazero_final.pt and training_history.json over each other."""
        argv = ["--checkpoint-dir", str(tmp_path), "--seed", "3"]
        first = script.run_directory(script.parse_args(argv))
        second = script.run_directory(script.parse_args(argv))
        assert first != second and first.parent == second.parent == tmp_path
        assert re.fullmatch(r"alphazero_\d{8}T\d{6}Z_s3(_\d+)?", first.name)

    def test_output_dir_is_the_directory_itself(self, script, tmp_path):
        target = tmp_path / "exactly" / "here"
        assert script.run_directory(script.parse_args(["--output-dir", str(target)])) == target and target.is_dir()

    def test_output_dir_holding_a_run_is_refused(self, script, finished_run, capsys):
        _, run_dir = finished_run
        assert "continue it with --resume" in _usage_error(script, ["--output-dir", str(run_dir)], capsys)

    def test_a_finished_run_leaves_its_records(self, finished_run):
        code, run_dir = finished_run
        assert code == 0 and re.fullmatch(r"alphazero_\d{8}T\d{6}Z_s5", run_dir.name)
        status = _json(run_dir / "run_status.json")
        assert (status["status"], status["exit_code"]) == ("completed", 0)
        assert (status["iterations_completed"], status["iterations_total"], status["checkpoint"]) == (2, 2, FINAL_CHECKPOINT)
        assert status["replay_buffer_examples"] == 12

        record = _json(run_dir / "config.json")
        assert (record["algorithm"], record["seed"], record["resume"]) == ("alphazero", 5, None)
        assert record["settings"]["num_iterations"] == 2 and record["settings"]["checkpoint_dir"] == str(run_dir)
        assert record["provenance"]["trainer"] == "train_alphazero.py" and "--seed" in record["provenance"]["argv"]

        names = {path.name for path in run_dir.iterdir()}
        assert {FINAL_CHECKPOINT, REPLAY_BUFFER_FILE, "training_history.json", "config.json", "run_status.json"} <= names
        assert INTERRUPTED_CHECKPOINT not in names
        assert len(_json(run_dir / "training_history.json")["iteration"]) == 2


# ----------------------------------------------------------------------------- resume


class TestResume:
    def test_a_finished_run_has_nothing_left_unless_the_total_is_raised(self, script, finished_run, capsys):
        """--resume used to train 100 more iterations (the flag default), whatever the run was started with."""
        _, run_dir = finished_run
        error = _usage_error(script, ["--resume", str(run_dir / FINAL_CHECKPOINT)], capsys)
        assert "is at iteration 2 and the run's total is 2 iterations" in error
        assert "pass one above 2" in _usage_error(
            script, ["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "2"], capsys
        )

    def test_only_the_settings_given_again_change(self, script, finished_run):
        _, run_dir = finished_run
        args = script.parse_args(["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "3"])
        assert args._resume_overrides == {"num_iterations": 3}
        assert args.seed == 5  # the checkpoint's, for the run's log context and record
        assert script.run_directory(args) == run_dir

        trainer = script.build_trainer(args, script.run_directory(args))
        assert (trainer.num_iterations, trainer.start_iteration) == (3, 2)
        # The settings the run was started with, not the flags' defaults:
        assert (trainer.games_per_iteration, trainer.epochs_per_iteration, trainer.batch_size) == (1, 1, 4)
        assert (trainer.num_simulations, trainer.max_game_steps, trainer.eval_games) == (2, 6, 0)
        assert (trainer.eval_batch_size, trainer.seed, trainer.map_file) == (1, 5, BEGINNER_MAP)
        assert trainer.replay_buffer_restored is True and len(trainer.replay_buffer) == 12

    def test_flags_set_and_a_config_file_are_honoured(self, script, finished_run, tmp_path):
        _, run_dir = finished_run
        cfg = tmp_path / "more.yaml"
        cfg.write_text(
            "algorithm: alphazero\nalphazero:\n  games_per_iter: 3\nlogging:\n  log_dir: somewhere/else\n", encoding="utf-8"
        )
        argv = ["--resume", str(run_dir / FINAL_CHECKPOINT), "--config", str(cfg), "--iterations", "4", "--lr", "0.01"]
        args = script.parse_args([*argv, "--set", "alphazero.gate_mode=revert", "--seed", "9"])
        expected = {"num_iterations": 4, "lr": 0.01, "gate_mode": "revert", "games_per_iteration": 3, "seed": 9}
        assert args._resume_overrides == expected

        trainer = script.build_trainer(args, tmp_path / "moved")
        assert (trainer.num_iterations, trainer.games_per_iteration, trainer.gate_mode, trainer.seed) == (4, 3, "revert", 9)
        assert trainer.lr == 0.01 and {group["lr"] for group in trainer.optimizer.param_groups} == {0.01}
        assert trainer.checkpoint_dir == tmp_path / "moved"  # the config file's log_dir is for new runs
        assert trainer.batch_size == 4  # not in the file, not a flag: the checkpoint's

    def test_the_same_network_settings_are_accepted(self, script, finished_run):
        _, run_dir = finished_run
        argv = ["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "3", "--res-blocks", "1", "--channels", "8"]
        overrides = script.parse_args([*argv, "--map-file", BEGINNER_MAP])._resume_overrides
        assert overrides == {"num_iterations": 3, "num_res_blocks": 1, "channels": 8, "map_file": BEGINNER_MAP}

    def test_the_resume_map_check_finds_the_map_the_trainer_plays(self, script, finished_run, monkeypatch, capsys):
        """The size check starts the game like the trainer (core.setup), which finds a repo map from any directory."""
        _, run_dir = finished_run
        monkeypatch.chdir(run_dir.parent)
        argv = ["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "3"]
        assert script.parse_args([*argv, "--map-file", BEGINNER_MAP])._resume_overrides["map_file"] == BEGINNER_MAP
        assert "map file not found: maps/1v1/nowhere.csv" in _usage_error(
            script, [*argv, "--map-file", "maps/1v1/nowhere.csv"], capsys
        )

    def test_a_map_that_does_not_exist_is_a_usage_error_without_a_recorded_grid(self, script, finished_run, tmp_path, capsys):
        """The size check above needs the checkpoint's grid. Without one, a missing map (the one given again, or
        the checkpoint's own) failed only once the resumed run had started, in the run's directory."""
        _, run_dir = finished_run
        checkpoint = torch.load(run_dir / FINAL_CHECKPOINT, map_location="cpu", weights_only=True)
        assert checkpoint["config"]["map_file"] == BEGINNER_MAP

        no_grid = tmp_path / "no_grid.pt"
        config = {k: v for k, v in checkpoint["config"].items() if k not in ("grid_height", "grid_width")}
        torch.save({**checkpoint, "config": config}, no_grid)
        argv = ["--resume", str(no_grid), "--iterations", "3"]
        error = _usage_error(script, [*argv, "--map-file", "maps/1v1/nowhere.csv"], capsys).partition(": error: ")[2]
        assert error.startswith("env.map_file: map file not found: maps/1v1/nowhere.csv"), error

        gone = tmp_path / "gone.pt"
        torch.save({**checkpoint, "config": {**config, "map_file": "maps/1v1/gone.csv"}}, gone)
        error = _usage_error(script, ["--resume", str(gone), "--iterations", "3"], capsys).partition(": error: ")[2]
        assert error.startswith(f"--resume {gone}: the checkpoint's map: map file not found: maps/1v1/gone.csv"), error
        # Given again, a map that exists replaces the checkpoint's.
        args = script.parse_args(["--resume", str(gone), "--iterations", "3", "--map-file", BEGINNER_MAP])
        assert args._resume_overrides["map_file"] == BEGINNER_MAP

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--res-blocks", "2"], "alphazero.res_blocks is 2 here and 1 in the checkpoint"),
            (["--channels", "16"], "alphazero.channels is 16 here and 8 in the checkpoint"),
            (["--set", "env.fog_of_war=true"], "env.fog_of_war is True here and False in the checkpoint"),
            (["--map-file", "maps/1v1/corner_points.csv"], "trained on a"),
            (["--checkpoint-dir", "elsewhere"], "a resumed run continues in its checkpoint's directory"),
            (["--set", "logging.log_dir=elsewhere"], "a resumed run continues in its checkpoint's directory"),
        ],
    )
    def test_a_flag_the_resume_cannot_honour_is_a_usage_error(self, script, finished_run, capsys, extra, message):
        """--res-blocks, --channels and --checkpoint-dir were accepted and ignored."""
        _, run_dir = finished_run
        argv = ["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "3", *extra]
        assert message in _usage_error(script, argv, capsys)

    def test_a_missing_or_foreign_checkpoint_is_a_usage_error(self, script, tmp_path, capsys):
        assert "does not exist" in _usage_error(script, ["--resume", str(tmp_path / "nothing.pt")], capsys)
        other = tmp_path / "other.pt"
        torch.save({"weights": torch.zeros(1)}, other)
        assert "not an AlphaZero checkpoint" in _usage_error(script, ["--resume", str(other)], capsys)

    def test_another_runs_directory_is_refused_as_the_output(self, script, finished_run, tmp_path, capsys):
        _, run_dir = finished_run
        other = tmp_path / "other_run"
        other.mkdir()
        (other / "alphazero_iter_0010.pt").write_bytes(b"")
        argv = ["--resume", str(run_dir / FINAL_CHECKPOINT), "--iterations", "3", "--output-dir", str(other)]
        assert "already holds another run's checkpoints" in _usage_error(script, argv, capsys)
        # The run's own directory is fine, and so is an empty one.
        script.parse_args([*argv[:-1], str(run_dir)])
        script.parse_args([*argv[:-1], str(tmp_path / "fresh")])


# ----------------------------------------------------------------------------- stop signals


class TestStopSignal:
    def test_sigterm_saves_a_checkpoint_exits_143_and_the_run_resumes(
        self, script, tmp_path, monkeypatch, stop_signals, caplog
    ):
        """SIGTERM used to end the process where it stood: no checkpoint, no record of how the run ended."""
        self_play = AlphaZeroTrainer._self_play_phase

        def self_play_with_sigterm(trainer):
            if len(trainer.history["iteration"]) == 1:  # iteration 2 is starting
                signal.raise_signal(signal.SIGTERM)
            return self_play(trainer)

        argv = [*TINY, "--iterations", "3", "--seed", "8"]
        with monkeypatch.context() as patched, caplog.at_level("WARNING"):
            patched.setattr(AlphaZeroTrainer, "_self_play_phase", self_play_with_sigterm)
            code = script.main([*argv, "--checkpoint-dir", str(tmp_path / "stopped")])

        assert code == 143
        (run_dir,) = (tmp_path / "stopped").iterdir()
        status = _json(run_dir / "run_status.json")
        assert (status["status"], status["exit_code"]) == ("interrupted", 143)
        assert status["signal"] == {"number": 15, "name": "SIGTERM"}
        assert (status["iterations_completed"], status["iterations_total"]) == (1, 3)
        assert status["checkpoint"] == INTERRUPTED_CHECKPOINT and status["replay_buffer_examples"] == 6
        assert (run_dir / INTERRUPTED_CHECKPOINT).is_file() and not (run_dir / FINAL_CHECKPOINT).exists()
        assert f"--resume {run_dir / INTERRUPTED_CHECKPOINT}" in caplog.text
        first_leg = _json(run_dir / "config.json")

        # The resume needs nothing but the checkpoint, and continues in the same directory.
        assert script.main(["--resume", str(run_dir / INTERRUPTED_CHECKPOINT), "--torch-threads", "1"]) == 0

        assert [path.name for path in (tmp_path / "stopped").iterdir()] == [run_dir.name]
        status = _json(run_dir / "run_status.json")
        assert (status["status"], status["iterations_completed"], status["replay_buffer_examples"]) == ("completed", 3, 18)
        assert (run_dir / FINAL_CHECKPOINT).is_file() and not (run_dir / INTERRUPTED_CHECKPOINT).exists()
        record = _json(run_dir / "config.json")
        assert record["seed"] == 8 and record["settings"]["num_iterations"] == 3
        resume = record["resume"]
        assert (resume["start_iteration"], resume["replay_buffer_restored"], resume["replay_buffer_examples"]) == (1, True, 6)
        assert resume["overrides"] == {}
        assert _json(run_dir / "config.before_iter_0002.json") == first_leg  # the first leg's record is kept

        # The stopped-and-resumed run ends where an uninterrupted one does.
        assert script.main([*argv, "--checkpoint-dir", str(tmp_path / "straight")]) == 0
        (straight,) = (tmp_path / "straight").iterdir()
        assert _same(_weights(run_dir / FINAL_CHECKPOINT), _weights(straight / FINAL_CHECKPOINT))
        assert _json(run_dir / "training_history.json") == _json(straight / "training_history.json")

    def test_a_failed_run_says_so_and_leaves_no_final_checkpoint(self, script, tmp_path, monkeypatch):
        def broken(trainer):
            raise RuntimeError("boom")

        monkeypatch.setattr(AlphaZeroTrainer, "_training_phase", broken)
        with pytest.raises(RuntimeError, match="boom"):
            script.main([*TINY, "--iterations", "2", "--checkpoint-dir", str(tmp_path)])

        (run_dir,) = tmp_path.iterdir()
        status = _json(run_dir / "run_status.json")
        assert status["status"] == "failed" and status["error"]["type"] == "RuntimeError"
        assert not list(run_dir.glob("alphazero_*.pt"))


# ----------------------------------------------------------------------------- seeding


class TestSeed:
    def test_two_runs_with_one_seed_end_with_the_same_weights(self, script, tmp_path):
        """--seed seeded the games only: the first weights and the replay shuffle differed from run to run."""
        finals = []
        for name in ("a", "b", "other"):
            seed = "21" if name != "other" else "22"
            argv = [*TINY, "--iterations", "2", "--seed", seed, "--checkpoint-dir", str(tmp_path / name)]
            assert script.main(argv) == 0
            (run_dir,) = (tmp_path / name).iterdir()
            finals.append(_weights(run_dir / FINAL_CHECKPOINT))

        assert _same(finals[0], finals[1])
        assert not _same(finals[0], finals[2])
