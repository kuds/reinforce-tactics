"""scripts/eval/bot_ladder.py with trained checkpoints among the opponents.

* eval-r01: a model that raises in its turn is an errored game, not a draw;
* eval-r06: a stochastic model's games are reproducible from the ladder seed;
* eval-v01: boards that differ from the checkpoint's training settings are
  recorded (and refused by a ``strict=true`` spec);
* eval-v02: ``ladder.json`` records which checkpoint bytes were played,
  and a file overwritten after it was hashed is not played under that hash.

The scripted-bot ladder is covered by ``test_bot_ladder.py``.
"""

import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from reinforcetactics.game.model_bot import ModelBot
from tests.helpers.model_checkpoints import BEGINNER_MAP, TRAINED_ENV, save_tiny_maskable_ppo

pytest.importorskip("sb3_contrib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "bot_ladder.py"


@pytest.fixture(scope="module")
def ladder():
    spec = importlib.util.spec_from_file_location("bot_ladder_models", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: dataclasses look their module up in sys.modules.
    sys.modules["bot_ladder_models"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("bot_ladder_models", None)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return save_tiny_maskable_ppo(tmp_path_factory.mktemp("run"))


@pytest.fixture
def trained_board(ladder):
    """The board the checkpoint records: same roster, same turn clock."""
    return ladder.Board(BEGINNER_MAP, TRAINED_ENV["max_turns"], enabled_units=tuple(TRAINED_ENV["enabled_units"]))


def _boom(self, obs):
    raise RuntimeError("boom")


# --------------------------------------------------------------------------
# eval-r01
# --------------------------------------------------------------------------


@pytest.mark.parametrize("strict", [False, True])
def test_a_model_that_raises_in_its_turn_is_an_errored_game(ladder, ckpt, trained_board, monkeypatch, strict):
    """Unless strict, the bot ends its own turn on the exception: the game used to finish as a clean draw."""
    monkeypatch.setattr(ModelBot, "_predict_sb3", _boom)
    model = ladder.OpponentSpec.parse(f"model:{ckpt},label=ppo" + (",strict=true" if strict else ""))
    noop = ladder.OpponentSpec.create("noop")
    pairing = ladder.Pairing(model, noop)
    for seed in (0, 1):
        for a_seat in (1, 2):
            record = ladder.play_game(trained_board, model, noop, seed, a_seat)
            assert record.end_reason == "error" and record.winner is None
            assert "RuntimeError: boom" in record.error
            if not strict:
                assert record.error.startswith(f"{model.label} gave up its turn on an exception")
            # The game stops at the model's first turn (which, unless strict, it has ended itself).
            assert record.turns <= 1 and record.forced_end_turns == 0
            pairing.records.append(record)
    assert pairing.total.n == 0 and len(pairing.errors) == 4


def test_a_working_model_plays_to_a_result(ladder, ckpt, trained_board):
    model = ladder.OpponentSpec.parse(f"model:{ckpt}")
    record = ladder.play_game(trained_board, model, ladder.OpponentSpec.create("noop"), 0, 1)
    assert record.error is None and record.end_reason in ("max_turns_draw", "hq_capture", "elimination")


def test_strict_is_an_opt_in_spec_setting(ladder, ckpt):
    assert "strict" not in ladder.OpponentSpec.parse(f"model:{ckpt}").kwargs
    assert ladder.OpponentSpec.parse(f"model:{ckpt},strict=false") == ladder.OpponentSpec.parse(f"model:{ckpt}")
    assert ladder.OpponentSpec.parse(f"model:{ckpt},strict=true").kwargs["strict"] is True
    assert ladder.OpponentSpec.parse("alphazero:az.pt,strict=true").kwargs["strict"] is True
    for text in (f"model:{ckpt},strict=maybe", "alphazero:az.pt,strict=1"):
        with pytest.raises(ValueError, match="'strict' must be a bool"):
            ladder.OpponentSpec.parse(text)


def test_the_ladder_builds_its_model_bots_through_the_registry(ladder, ckpt, tmp_path, monkeypatch):
    """bot_registry.build_model_bot picks the class that plays a file; the ladder hands it the spec and the loaded model."""
    az = tmp_path / "az.pt"
    az.write_bytes(b"")
    loaded = {str(az.resolve()): ("alphazero", "network", "sha-az"), str(Path(ckpt).resolve()): ("sb3", "policy", "sha-sb3")}
    calls = []

    def router(game_state, player, model_path, *, preloaded=None, **kwargs):
        calls.append((player, model_path, preloaded, kwargs))
        return "bot"

    monkeypatch.setattr(ladder, "_load_model_artifact", loaded.__getitem__)
    monkeypatch.setattr(ladder, "build_model_bot", router)
    seed = random.Random(0).getrandbits(64)
    for text in (f"alphazero:{az},num_simulations=2", f"model:{az},deterministic=false", f"model:{ckpt},strict=true"):
        assert ladder.OpponentSpec.parse(text).build("game", 2, random.Random(0)) == "bot"

    assert calls == [
        (
            2,
            str(az.resolve()),
            ("alphazero", "network"),
            {"num_simulations": 2, "c_puct": 1.5, "temperature": 0.0, "eval_batch_size": 8, "reuse_tree": True}
            | {"strict": False, "seed": seed},
        ),
        (
            2,
            str(az.resolve()),
            ("alphazero", "network"),
            {"num_simulations": 50, "temperature": 1.0, "strict": False, "seed": seed},
        ),
        (
            2,
            str(Path(ckpt).resolve()),
            ("sb3", "policy"),
            {"deterministic": True, "max_invalid_actions_per_turn": 3, "strict": True, "seed": seed},
        ),
    ]
    with pytest.raises(ValueError, match="Expected an AlphaZero .pt checkpoint"):
        ladder.OpponentSpec.parse(f"alphazero:{ckpt}").build("game", 2, random.Random(0))


def test_a_ladder_model_bot_plays_the_model_its_worker_loaded(ladder, ckpt, trained_board):
    ladder._load_model_artifact.cache_clear()
    spec = ladder.OpponentSpec.parse(f"model:{ckpt}")
    game = ladder._new_game(trained_board, seed=0)
    first, second = (spec.build(game, 1, random.Random(seed)) for seed in (0, 1))
    assert type(first) is ModelBot and first.model is second.model
    assert ladder._load_model_artifact(str(ckpt.resolve()))[2] == hashlib.sha256(ckpt.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# eval-r06
# --------------------------------------------------------------------------


def _games(ladder, board, model, other, global_seed, monkeypatch):
    """The records of six games and every action the model executed in them."""
    executed = []
    execute = ModelBot._execute_action

    def recording(self, action):
        executed.append([int(v) for v in action])
        return execute(self, action)

    with monkeypatch.context() as patch:
        patch.setattr(ModelBot, "_execute_action", recording)
        torch.manual_seed(global_seed)
        torch.rand(global_seed)  # workers differ in how much they drew before a given game
        records = [ladder.play_game(board, model, other, seed, a_seat) for seed in (0, 1, 2) for a_seat in (1, 2)]
    return records, executed


@pytest.mark.parametrize("deterministic", ["true", "false"])
def test_a_models_games_depend_on_the_ladder_seed_only(ladder, ckpt, trained_board, monkeypatch, deterministic):
    """``deterministic=false`` sampled from torch's global stream: results changed with --workers and --chunk.

    The untrained policy draws most of these short games whatever it does,
    so the comparison is on the actions it took, not only on the records.
    """
    model = ladder.OpponentSpec.parse(f"model:{ckpt},deterministic={deterministic}")
    other = ladder.OpponentSpec.create("random")
    records, executed = _games(ladder, trained_board, model, other, 1, monkeypatch)
    assert all(r.error is None for r in records) and len(executed) > 20
    assert (records, executed) == _games(ladder, trained_board, model, other, 5, monkeypatch)


def test_the_stochastic_models_sampling_seed_comes_from_the_bots_rng(ladder, ckpt, trained_board):
    model = ladder.OpponentSpec.parse(f"model:{ckpt},deterministic=false")
    other = ladder.OpponentSpec.create("noop")
    game = ladder._new_game(trained_board, seed=0)

    def seed_of(ladder_seed):
        return model.build(game, 1, ladder.bot_rng(ladder_seed, model, other))._sampling_seed

    assert seed_of(3) == seed_of(3) is not None
    assert seed_of(3) != seed_of(4)


# --------------------------------------------------------------------------
# eval-v01 / eval-v02
# --------------------------------------------------------------------------


def test_model_identity_names_the_bytes_and_the_boards_that_differ(ladder, ckpt, trained_board):
    other_board = ladder.Board(BEGINNER_MAP, 30)
    model = ladder.OpponentSpec.parse(f"model:{ckpt},label=ppo")
    identity = ladder.model_identity(model, [trained_board, other_board])

    assert identity["path"] == str(ckpt.resolve())
    assert identity["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert identity["kind"] == "sb3"
    assert identity["training"]["num_timesteps"] == 0 and identity["training"]["seed"] == 0
    assert identity["training"]["policy_env_settings"]["max_actions_per_turn"] is None
    assert identity["training_record"] == str(ckpt.parent / "config.json")
    assert identity["board_mismatches"] == {
        "beginner@30": [
            "max_turns: the checkpoint trained with 8, this game has 30",
            "enabled_units: the checkpoint trained with A,W, this game has A,B,C,K,M,R,S,W",
        ]
    }
    json.dumps(identity)

    scripted = [ladder.OpponentSpec.create("noop"), ladder.OpponentSpec.create("simple")]
    assert ladder.model_identities([*scripted, model], [trained_board]) == {
        "ppo": {**identity, "board_mismatches": {}},
    }
    assert ladder.model_identities(scripted, [trained_board]) == {}


def test_model_identity_of_a_pt_checkpoint(ladder, tmp_path, trained_board):
    from reinforcetactics.rl.feudal_rl import FeudalRLAgent
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent="noop", max_steps=20)
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=1,
        device="cpu",
    )
    path = tmp_path / "feudal.pt"
    agent.save_checkpoint(str(path))
    env.close()

    identity = ladder.model_identity(ladder.OpponentSpec.parse(f"model:{path}"), [trained_board])
    assert identity["kind"] == "feudal" and identity["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity["training"]["hyperparams"]["grid_width"] == 6
    assert identity["training_record"] is None and identity["board_mismatches"] == {}
    json.dumps(identity)


def test_a_strict_model_refuses_a_board_it_was_not_trained_on(ladder, ckpt, trained_board):
    other_board = ladder.Board(BEGINNER_MAP, 30)
    noop = ladder.OpponentSpec.create("noop")
    strict = ladder.OpponentSpec.parse(f"model:{ckpt},strict=true")
    record = ladder.play_game(other_board, strict, noop, 0, 1)
    assert record.end_reason == "error"
    assert "was trained on other settings than this game" in record.error
    assert "max_turns: the checkpoint trained with 8, this game has 30" in record.error
    assert ladder.play_game(trained_board, strict, noop, 0, 1).error is None
    # Without strict the mismatch is a warning: the game is played.
    assert ladder.play_game(other_board, ladder.OpponentSpec.parse(f"model:{ckpt}"), noop, 0, 1).error is None


def test_ladder_json_records_the_checkpoint_and_a_rerender_keeps_it(ladder, tmp_path, capsys):
    ckpt = save_tiny_maskable_ppo(tmp_path / "run")
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    out = tmp_path / "out"
    argv = ["--maps", BEGINNER_MAP, "--max-turns", "8", "--seeds", "1", "--workers", "1", "--quiet"]
    assert ladder.main([*argv, "--opponents", f"model:{ckpt},label=ppo", "noop", "--out-dir", str(out)]) == 0
    # --maps without --config plays every unit type: not the roster the checkpoint recorded.
    difference = "enabled_units: the checkpoint trained with A,W, this game has A,B,C,K,M,R,S,W"
    assert f"bot_ladder: warning: ppo on beginner@8: {difference}" in capsys.readouterr().err

    meta = json.loads((out / "ladder.json").read_text(encoding="utf-8"))["meta"]
    assert set(meta["models"]) == {"ppo"}
    recorded = meta["models"]["ppo"]
    assert recorded["path"] == str(ckpt.resolve()) and recorded["sha256"] == digest
    assert recorded["training"]["num_timesteps"] == 0
    assert recorded["board_mismatches"] == {"beginner@8": [difference]}

    # The file is overwritten (as best_model.zip is); re-rating the old games must not re-hash it.
    ckpt.write_bytes(b"another policy")
    rerendered = tmp_path / "rerendered"
    assert ladder.main(["--from-json", str(out / "ladder.json"), "--quiet", "--out-dir", str(rerendered)]) == 0
    assert json.loads((rerendered / "ladder.json").read_text(encoding="utf-8"))["meta"]["models"] == {"ppo": recorded}


def test_load_model_file_reads_the_bytes_it_is_given_not_the_file(tmp_path):
    """What the ladder hashes is what it loads: the bytes, read once (the file can be rewritten meanwhile)."""
    from reinforcetactics.game.bot_registry import load_model_file
    from reinforcetactics.rl.feudal_rl import FeudalRLAgent
    from reinforcetactics.rl.gym_env import StrategyGameEnv

    a = save_tiny_maskable_ppo(tmp_path / "a")
    b = save_tiny_maskable_ppo(tmp_path / "b", max_actions_per_turn=5)
    kind, from_b = load_model_file(a, data=b.read_bytes())
    assert kind == "sb3" and from_b.action_space.policy_env_settings["max_actions_per_turn"] == 5
    assert load_model_file(a)[1].action_space.policy_env_settings["max_actions_per_turn"] is None

    env = StrategyGameEnv(map_file=BEGINNER_MAP, opponent="noop", max_steps=20)
    agent = FeudalRLAgent(
        observation_space=env.observation_space,
        grid_width=env.grid_width,
        grid_height=env.grid_height,
        agent_player=1,
        device="cpu",
    )
    env.close()
    pt = tmp_path / "feudal.pt"
    agent.save_checkpoint(str(pt))
    data = pt.read_bytes()
    pt.write_bytes(b"not a checkpoint")
    kind, ckpt = load_model_file(pt, data=data)
    assert kind == "feudal" and ckpt["hyperparams"]["grid_width"] == 6


def test_a_checkpoint_overwritten_after_it_was_hashed_is_not_played(ladder, tmp_path, monkeypatch, capsys):
    """meta.models named the file as it was hashed; the workers loaded it later, as a trainer had rewritten it."""
    ckpt = save_tiny_maskable_ppo(tmp_path / "run")
    hashed = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    newer = save_tiny_maskable_ppo(tmp_path / "newer", max_actions_per_turn=5).read_bytes()
    played = hashlib.sha256(newer).hexdigest()
    assert played != hashed
    identities = ladder.model_identities

    def then_overwrite(opponents, boards):
        found = identities(opponents, boards)
        ckpt.write_bytes(newer)  # a trainer writes a new best_model.zip after the ladder started
        return found

    monkeypatch.setattr(ladder, "model_identities", then_overwrite)
    ladder._load_model_artifact.cache_clear()
    out = tmp_path / "out"
    argv = ["--maps", BEGINNER_MAP, "--max-turns", "8", "--seeds", "2", "--workers", "1", "--quiet"]
    assert ladder.main([*argv, "--opponents", f"model:{ckpt},label=ppo", "noop", "--out-dir", str(out)]) == 1
    assert "bot_ladder: 4 game(s) raised" in capsys.readouterr().err

    data = json.loads((out / "ladder.json").read_text(encoding="utf-8"))
    assert data["meta"]["models"]["ppo"]["sha256"] == hashed
    [pairing] = data["boards"][0]["pairings"]
    assert pairing["total"] == {"w": 0, "d": 0, "l": 0}
    errors = data["errors"]
    assert len(errors) == 4
    for error in errors:
        assert error["error"] == (
            f"ValueError: {ckpt.resolve()} was overwritten after the ladder hashed it: meta.models records sha256 "
            f"{hashed}, the file this worker loaded has sha256 {played}"
        )


def test_two_checkpoints_with_one_label_are_refused(ladder, tmp_path, capsys):
    """Review r4-tet-1: two runs' best_model.zip got one default label, and only one of them was hashed and pinned.

    The other was played under no recorded hash, and the tables showed two
    rows of the same name.
    """
    a = save_tiny_maskable_ppo(tmp_path / "a")
    b = save_tiny_maskable_ppo(tmp_path / "b", max_actions_per_turn=5)
    assert a.name == b.name
    argv = ["--maps", BEGINNER_MAP, "--max-turns", "8", "--seeds", "1", "--workers", "1", "--quiet"]
    out = tmp_path / "out"
    assert ladder.main([*argv, "--opponents", f"model:{a}", f"model:{b}", "noop", "--out-dir", str(out)]) == 1
    err = capsys.readouterr().err
    assert f"two checkpoint opponents are both labelled 'model:{a.stem}'" in err and "label=<name>" in err
    assert not out.exists()
    # With a label each, both are hashed (and so pinned).
    ladder._load_model_artifact.cache_clear()
    labelled = [f"model:{a},label=a", f"model:{b},label=b", "noop"]
    assert ladder.main([*argv, "--opponents", *labelled, "--out-dir", str(out)]) == 0
    models = json.loads((out / "ladder.json").read_text(encoding="utf-8"))["meta"]["models"]
    assert {label: m["sha256"] for label, m in models.items()} == {
        "a": hashlib.sha256(a.read_bytes()).hexdigest(),
        "b": hashlib.sha256(b.read_bytes()).hexdigest(),
    }


# Run in a fresh interpreter: this one has run torch ops, and a worker forked
# from it can hang in OpenMP when it builds the policy (the CLI's parent never does).
_POOL_DRIVER = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("bot_ladder", sys.argv[1])
ladder = importlib.util.module_from_spec(spec)
sys.modules["bot_ladder"] = ladder
spec.loader.exec_module(ladder)
board = ladder.Board(sys.argv[3], 8, enabled_units=("W", "A"))
opponents = [ladder.OpponentSpec.parse("model:" + sys.argv[2]), ladder.OpponentSpec.create("noop")]
for pinned in json.loads(sys.argv[4]):
    result = ladder.run_ladder([board], opponents, n_seeds=2, workers=2, chunk=1, pinned_sha256=pinned)
    print(json.dumps([record.error for *_, record in result.errors]))
"""


def test_the_hash_a_ladder_pins_reaches_its_pool_workers(ckpt):
    """Each worker process loads, hashes and checks the checkpoint itself."""
    path = str(ckpt.resolve())
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    pins = [{path: "0" * 64}, {path: digest}]
    proc = subprocess.run(
        [sys.executable, "-c", _POOL_DRIVER, str(SCRIPT), path, BEGINNER_MAP, json.dumps(pins)],
        cwd=SCRIPT.parents[2],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    refused, played = (json.loads(line) for line in proc.stdout.splitlines())
    message = (
        f"ValueError: {path} was overwritten after the ladder hashed it: meta.models records sha256 {'0' * 64}, "
        f"the file this worker loaded has sha256 {digest}"
    )
    assert refused == [message] * 4 and played == []


def test_a_scripted_ladder_records_no_models(ladder, tmp_path):
    """The key appears only with checkpoint opponents: a scripted ladder's JSON is unchanged."""
    out = tmp_path / "out"
    argv = ["--maps", BEGINNER_MAP, "--max-turns", "4", "--seeds", "1", "--workers", "1", "--quiet"]
    assert ladder.main([*argv, "--opponents", "noop", "simple", "--out-dir", str(out)]) == 0
    data = json.loads((out / "ladder.json").read_text(encoding="utf-8"))
    assert "models" not in data["meta"]
    assert data["meta"]["game_record_fields"] == [
        "seed",
        "a_seat",
        "winner",
        "end_reason",
        "turns",
        "forced_end_turns",
        "error",
    ]
