"""Execute the training notebooks' setup and run-record cells without a notebook server."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from reinforcetactics.experiments.seed_runs import run_lock_held
from reinforcetactics.rl.bootstrap import load_recorded_config
from reinforcetactics.rl.config import save_config

ROOT = Path(__file__).resolve().parents[1]


def _cell(notebook, marker):
    cells = json.loads((ROOT / "notebooks" / f"{notebook}.ipynb").read_text())["cells"]
    (source,) = [
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    ]
    return source


@pytest.mark.parametrize("notebook", ["ppo_bootstrap", "ppo_training", "feudal_rl_training"])
@pytest.mark.parametrize("start", ["checkout", "notebooks", "fresh"])
def test_setup_uses_checkout_and_assets(notebook, start, tmp_path, monkeypatch):
    repo = tmp_path / "reinforce-tactics"
    calls = []

    def make_checkout():
        (repo / "maps/1v1").mkdir(parents=True)
        (repo / "maps/1v1/starter.csv").touch()
        (repo / "pyproject.toml").touch()
        (repo / "notebooks").mkdir()

    def record_command(command, *, check):
        assert check
        calls.append(command)
        if command[:2] == ["git", "clone"]:
            assert command[-1] == str(repo)
            make_checkout()

    if start != "fresh":
        make_checkout()
    monkeypatch.chdir({"checkout": repo, "notebooks": repo / "notebooks", "fresh": tmp_path}[start])
    monkeypatch.setattr(subprocess, "run", record_command)
    monkeypatch.setattr(sys, "path", sys.path[:])

    setup = _cell(notebook, 'cwd / "reinforce-tactics"')
    for _ in range(2):
        exec(setup, {})
        assert Path.cwd() == repo
        assert Path("maps/1v1/starter.csv").is_file()
        assert calls[-1][:4] == [sys.executable, "-m", "pip", "install"]
    assert sum(c[0] == "git" for c in calls) == (start == "fresh")


@pytest.mark.parametrize("notebook", ["ppo_bootstrap", "ppo_training", "feudal_rl_training"])
def test_setup_reports_the_gpu(notebook, tmp_path, monkeypatch, capsys):
    """The feudal notebook asked for ``total_mem``, which torch's device properties do not have."""
    import torch

    (tmp_path / "maps/1v1").mkdir(parents=True)
    (tmp_path / "maps/1v1/starter.csv").touch()
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=0: "Test GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=0: SimpleNamespace(total_memory=16e9))

    setup: dict = {}
    exec(_cell(notebook, 'cwd / "reinforce-tactics"'), setup)
    if notebook == "feudal_rl_training":
        assert setup["DEVICE"] == "cuda"
        assert "Test GPU" in (out := capsys.readouterr().out) and "16.0 GB" in out


@pytest.mark.parametrize("use_prior_config", [False, True])
def test_bootstrap_notebook_records_overrides_and_reopens(tmp_path, monkeypatch, use_prior_config):
    monkeypatch.chdir(ROOT)
    imports = _cell("ppo_bootstrap", "import CurriculumStalled,")
    configure = _cell("ppo_bootstrap", "RESUME_DIR = None")
    train = _cell("ppo_bootstrap", "result = run_curriculum(")
    first = {"SAVE_DIR": tmp_path, "USE_GOOGLE_DRIVE": False}
    exec(imports, first)
    if use_prior_config:
        prior_config = tmp_path / "resolved_config.yaml"
        save_config(first["resolve_config"](first["load_config"]("configs/ppo/bootstrap.yaml")), prior_config)
        configure = configure.replace('Path("configs/ppo/bootstrap.yaml")', f"Path({str(prior_config)!r})")
    exec(configure, first)
    first["cfg"].ppo.gamma = 0.91
    run_dir = first["OUTPUT_DIR"]
    assert not (run_dir / "resolved_config.yaml").exists()
    if use_prior_config:
        assert (run_dir / "source_config.yaml").read_bytes() == prior_config.read_bytes()
    calls = []

    def interrupted(cfg, *, output_dir, resume):
        calls.append((cfg.ppo.gamma, output_dir, resume))
        assert run_lock_held(output_dir) is not False
        raise RuntimeError("interrupted")

    first["run_curriculum"] = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        exec(train, first)
    assert not run_lock_held(run_dir)
    record = run_dir / "resolved_config.yaml"
    recorded = record.read_bytes()
    assert load_recorded_config(record).ppo.gamma == 0.91
    assert load_recorded_config(record).env.flat_action_version is not None

    reopened = {"SAVE_DIR": tmp_path, "USE_GOOGLE_DRIVE": False}
    exec(imports, reopened)
    exec(configure.replace("RESUME_DIR = None", f"RESUME_DIR = {str(run_dir)!r}"), reopened)
    reopened["run_curriculum"] = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        exec(train, reopened)
    assert calls == [(0.91, run_dir, False), (0.91, run_dir, True)]
    assert record.read_bytes() == recorded


def test_sb3_notebooks_install_gui_extra_and_guard_colab_disconnect():
    """Both SB3 GPU notebooks install -[gui] once (for pygame/video) and guard Colab disconnect locally."""
    for name in ("ppo_bootstrap", "ppo_training"):
        cells = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())["cells"]
        code_cells = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        setup = _cell(name, 'cwd / "reinforce-tactics"')
        assert '".[gui]"' in setup
        # No redundant mid-notebook pygame-ce pip install.
        assert not any("!pip install -q pygame-ce" in src for src in code_cells)
        # Disconnect cell runs cleanly outside Colab.
        disconnect = _cell(name, "DISCONNECT_ON_FINISH")
        exec(disconnect, {})


def test_ppo_bootstrap_unlocks_flat_bc_confirmed_snapshot_and_resume_train_metrics(tmp_path):
    """Verify Phase B/C1 upgrades in ppo_bootstrap.ipynb and shared bootstrap helpers."""
    from types import SimpleNamespace

    from reinforcetactics.rl.bootstrap import load_curriculum_train_records, snapshot_stage_checkpoints

    # 1. BC warm-start cell no longer raises multi_discrete-only RuntimeError.
    bc_cell = _cell("ppo_bootstrap", "BUILD_BC_WARMSTART = False")
    assert "requires action_space_type=multi_discrete" not in bc_cell
    assert "build_bc_warmstart_for_config" in bc_cell

    # 2. Replay cell forwards cfg.eval.eval_deterministic.
    replay_cell = _cell("ppo_bootstrap", "record_curriculum_replays(")
    assert "deterministic=cfg.eval.eval_deterministic" in replay_cell

    # 3. snapshot_stage_checkpoints preserves two-stage confirmation gate metadata.
    stage_dir = tmp_path / "stage_a"
    stage_dir.mkdir()
    (stage_dir / "stage_final.zip").write_bytes(b"final-bytes")
    (stage_dir / "best_model.zip").write_bytes(b"best-bytes")
    cfg = SimpleNamespace(
        curriculum=SimpleNamespace(
            stages=[SimpleNamespace(name="stage_a", map_file="maps/1v1/starter.csv", opponent="random")]
        )
    )
    res = {
        "history": [
            {
                "stage": "stage_a",
                "promoted": True,
                "best_win_rate": 0.9,
                "gate": {"confirmed_checkpoint": "stage_final"},
            }
        ]
    }
    snapped = snapshot_stage_checkpoints(res, cfg, tmp_path)
    assert snapped["stage_a"]["confirmed_checkpoint"] == "stage_final"
    assert Path(snapped["stage_a"]["stage_final"]).read_bytes() == b"final-bytes"
    assert Path(snapped["stage_a"]["best_model"]).read_bytes() == b"best-bytes"

    # 4. load_curriculum_train_records prefers on-disk train_metrics.csv across resumed sessions.
    csv_path = tmp_path / "train_metrics.csv"
    csv_path.write_text(
        "timesteps,stage,attempt,rollout/ep_rew_mean,rollout/ep_len_mean,train/approx_kl,"
        "train/clip_fraction,train/entropy_loss,train/explained_variance,train/learning_rate,"
        "train/loss,train/policy_gradient_loss,train/value_loss,train/ent_coef\n"
        "2048,stage_a,0,12.0,40.0,0.015,0.12,-1.5,0.45,0.0003,0.5,-0.02,1.1,0.05\n",
        encoding="utf-8",
    )
    empty_cb = SimpleNamespace(records=[])
    loaded = load_curriculum_train_records(tmp_path, {"metrics_callback": empty_cb})
    assert loaded is not None and len(loaded) == 1
    assert loaded[0]["timesteps"] == 2048
    assert loaded[0]["train/approx_kl"] == pytest.approx(0.015)


def test_ppo_training_notebook_self_play_bootstrap_handoff_and_resume(tmp_path, monkeypatch):
    """Execute ppo_training.ipynb cells end-to-end: cold self-play, resume, SpatialPointerPolicy hand-off, its resume."""
    from stable_baselines3.common.callbacks import BaseCallback

    from reinforcetactics.rl.callbacks import save_model_atomically
    from reinforcetactics.rl.config import load_config, save_config
    from reinforcetactics.rl.masking import make_maskable_vec_env
    from reinforcetactics.rl.pointer_policy import SpatialPointerPolicy
    from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO

    monkeypatch.chdir(ROOT)

    # Create a tiny valid self-play YAML config so execution finishes in a couple seconds.
    cfg = load_config("configs/self_play/self_play.yaml")
    cfg.env.map_file = "maps/1v1/starter.csv"
    cfg.env.pad_to_size = (6, 6)
    cfg.env.max_turns = 4
    cfg.env.max_steps = 40
    cfg.env.max_actions_per_turn = 10
    cfg.env.n_envs = 2
    cfg.env.use_subprocess = False
    cfg.ppo.n_steps = 16
    cfg.ppo.batch_size = 16
    cfg.ppo.n_epochs = 1
    cfg.ppo.device = "cpu"
    cfg.ppo.policy_kwargs = {"net_arch": {"pi": [16], "vf": [16]}}
    cfg.total_timesteps = 32
    cfg.eval.eval_freq = 32
    cfg.eval.n_eval_episodes = 1
    cfg.eval.checkpoint_freq = 32
    cfg.self_play.opponent_update_freq = 16
    cfg.self_play.add_to_pool_freq = 32
    cfg.self_play.eval_opponent = "random"

    tiny_cfg_path = tmp_path / "tiny_self_play.yaml"
    save_config(cfg, tiny_cfg_path)

    imports_src = _cell("ppo_training", "from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO")
    configure_src = _cell("ppo_training", "BOOTSTRAP_CHECKPOINT = None")
    envs_src = _cell("ppo_training", "make_self_play_vec_env(")
    model_src = _cell("ppo_training", "algo_cls = TurnDiscountedMaskablePPO")
    train_src = _cell("ppo_training", "self_play_callback.prime_opponents(model)").replace(
        "progress_bar=True", "progress_bar=False"
    )
    save_src = _cell("ppo_training", "write_run_config(run_config, config_path)")

    # 1. Cold-start self-play run.
    ns: dict = {"SAVE_DIR": tmp_path / "out", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns)
    exec(configure_src.replace('Path("configs/self_play/self_play.yaml")', f"Path({str(tiny_cfg_path)!r})"), ns)
    exec(envs_src, ns)
    exec(model_src, ns)
    exec(train_src, ns)
    exec(save_src, ns)

    run_dir = ns["RUN_DIR"]
    assert ns["RESOLVED_MODE"] == "self_play"
    assert (run_dir / "resolved_config.yaml").is_file()
    assert (run_dir / "final_model.zip").is_file()
    assert (run_dir / "train_metrics.csv").is_file()
    assert (run_dir / "eval_results.jsonl").is_file()
    assert (run_dir / "final_stats.json").is_file()
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "benchmark_results.json").is_file()

    # 2. Resume the interrupted/completed run via RESUME_DIR (bump total_timesteps).
    ns_res: dict = {"SAVE_DIR": tmp_path / "out", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns_res)
    cfg_res_src = configure_src.replace("RESUME_DIR = None", f"RESUME_DIR = {str(run_dir)!r}").replace(
        "OVERRIDE_TOTAL_TIMESTEPS = None", "OVERRIDE_TOTAL_TIMESTEPS = 64"
    )
    exec(cfg_res_src, ns_res)
    exec(envs_src, ns_res)
    exec(model_src, ns_res)
    exec(train_src, ns_res)
    exec(save_src, ns_res)
    assert ns_res["IS_RESUME"] is True
    assert ns_res["model"].num_timesteps >= 64

    # 3. Phase B bootstrap hand-off (SpatialPointerPolicy + TurnDiscountedMaskablePPO).
    ptr_env = make_maskable_vec_env(
        n_envs=1,
        map_file="maps/1v1/starter.csv",
        opponent="random",
        max_steps=40,
        max_turns=4,
        max_actions_per_turn=10,
        action_space_type="flat_discrete",
        pad_to_size=(6, 6),
        include_action_descriptors=True,
        use_subprocess=False,
    )
    try:
        ptr_model = TurnDiscountedMaskablePPO(
            SpatialPointerPolicy,
            ptr_env,
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            gamma=0.97,
            ent_coef=0.01,
            seed=42,  # a curriculum's: the archive stores it
            device="cpu",
            policy_kwargs={"channels": 8, "num_res_blocks": 1, "global_hidden_dim": 16, "action_hidden_dim": 8},
        )
        ptr_model.num_timesteps = 5000  # a curriculum's steps: far past the self-play budget below
        handoff_ckpt = tmp_path / "bootstrap_phase_b_final.zip"
        save_model_atomically(ptr_model, handoff_ckpt)
    finally:
        ptr_env.close()

    # As the shipped self_play.yaml, the config does not say how to discount (a saved config names every field).
    raw = cfg.to_dict()
    del raw["ppo"]["turn_discounting"], raw["env"]["per_turn_potential"]
    raw["total_timesteps"] = 64
    handoff_cfg_path = tmp_path / "tiny_handoff.json"
    handoff_cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    ns_ho: dict = {"SAVE_DIR": tmp_path / "out_ho", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns_ho)
    cfg_ho_src = configure_src.replace('Path("configs/self_play/self_play.yaml")', f"Path({str(handoff_cfg_path)!r})").replace(
        "BOOTSTRAP_CHECKPOINT = None", f"BOOTSTRAP_CHECKPOINT = {str(handoff_ckpt)!r}"
    )
    exec(cfg_ho_src, ns_ho)
    assert ns_ho["INCLUDE_ACTION_DESCRIPTORS"] is True
    exec(envs_src, ns_ho)
    exec(model_src, ns_ho)

    # Killed after its first checkpoint, pool snapshot and eval, at step 5,032 of 5,064.
    class Disconnect(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps > 5040:
                raise KeyboardInterrupt
            return True

    ns_ho["Disconnect"] = Disconnect
    with pytest.raises(KeyboardInterrupt):
        exec(train_src.replace("CallbackList(callbacks)", "CallbackList([*callbacks, Disconnect()])"), ns_ho)
    ns_ho["vec_env"].close()
    ns_ho["eval_env"].close()
    assert isinstance(ns_ho["model"], TurnDiscountedMaskablePPO)
    assert isinstance(ns_ho["model"].policy, SpatialPointerPolicy)
    assert ns_ho["model"].seed == cfg.seed == 0  # the run's own
    # The envs pay the shaping reward as the checkpoint's critic discounts it (they paid it on every step).
    for env in (ns_ho["vec_env"].unwrapped.envs[0], ns_ho["eval_env"]):
        assert (env.unwrapped.per_turn_potential, env.unwrapped.gamma) == (True, 0.97)
    handed_off = load_config(ns_ho["RUN_DIR"] / "resolved_config.yaml")
    assert (handed_off.ppo.turn_discounting, handed_off.env.per_turn_potential) == (True, True)

    # 4. Resume the hand-off. Say its best model won every game: the resumed run's evals win none.
    ho_dir = ns_ho["RUN_DIR"]
    rows = [json.loads(line) for line in (ho_dir / "eval_results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["saved_best"] for row in rows)
    for row in rows:
        row["gate_win_rate"] = 1.0 if row["saved_best"] else 0.5
    (ho_dir / "eval_results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    best_model = (ho_dir / "best_model.zip").read_bytes()

    ns_ho_res: dict = {"SAVE_DIR": tmp_path / "out_ho", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns_ho_res)
    cfg_ho_res_src = configure_src.replace("RESUME_DIR = None", f"RESUME_DIR = {str(ho_dir)!r}")
    exec(cfg_ho_res_src, ns_ho_res)
    exec(envs_src, ns_ho_res)
    # The workers' pool already holds the snapshot on disk (it started empty).
    assert [d["pool_size"] for d in ns_ho_res["vec_env"].env_method("describe_opponent")] == [1, 1]
    exec(model_src, ns_ho_res)
    assert ns_ho_res["model"].num_timesteps == 5032
    exec(train_src, ns_ho_res)
    exec(save_src, ns_ho_res)
    # The rest of the budget is trained (none was: the curriculum's 5,000 steps counted against it).
    assert ns_ho_res["model"].num_timesteps == 5064
    # An eval ran, and it did not replace the better model (the first one after a resume always did).
    assert len(ns_ho_res["results"]) > len(rows)
    assert ns_ho_res["eval_callback"].best_win_rate == 1.0
    assert (ho_dir / "best_model.zip").read_bytes() == best_model
    # The record holds the settings that trained, which are the checkpoint's (it held the config's).
    record = json.loads((ho_dir / "config.json").read_text(encoding="utf-8"))
    assert (record["extra"]["policy"], record["extra"]["turn_discounting"]) == ("SpatialPointerPolicy", True)
    trained = record["hyperparams"]
    assert (
        (trained["n_steps"], trained["gamma"], trained["ent_coef"])
        == (8, 0.97, 0.01)
        != (
            cfg.ppo.n_steps,
            cfg.ppo.gamma,
            cfg.ppo.ent_coef,
        )
    )

    # 5. The budget is used up now, so another resume stops before it builds or writes anything.
    final_model = (ho_dir / "final_model.zip").stat().st_mtime_ns
    ns_done: dict = {"SAVE_DIR": tmp_path / "out_ho", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns_done)
    with pytest.raises(ValueError, match="Nothing left to train.*step 5,064.*started at step 5,000.*budget of 64") as stop:
        exec(cfg_ho_res_src, ns_done)
    assert "is missing" not in str(stop.value)
    # A hand-off from before the start step was recorded counts from 0, and the error says what to set.
    (ho_dir / "run_start.json").unlink()
    with pytest.raises(ValueError, match="started at step 0 with a budget of 64") as stop:
        exec(cfg_ho_res_src, ns_done)
    assert "run_start.json is missing" in str(stop.value)
    exec(cfg_ho_res_src.replace("OVERRIDE_TOTAL_TIMESTEPS = None", "OVERRIDE_TOTAL_TIMESTEPS = 5096"), ns_done)
    assert (ho_dir / "final_model.zip").stat().st_mtime_ns == final_model

    # 6. Against another eval opponent the old score says nothing, so the first eval's model becomes the best.
    ns_opp: dict = {"SAVE_DIR": tmp_path / "out_ho", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(imports_src, ns_opp)
    cfg_opp_src = cfg_ho_res_src.replace("OVERRIDE_TOTAL_TIMESTEPS = None", "OVERRIDE_TOTAL_TIMESTEPS = 5096").replace(
        "OVERRIDE_EVAL_OPPONENT = None", 'OVERRIDE_EVAL_OPPONENT = "simple"'
    )
    for source in (cfg_opp_src, envs_src, model_src, train_src, save_src):
        exec(source, ns_opp)
    assert [row["eval_opponent"] for row in ns_opp["results"]][-2:] == ["random", "simple"]
    assert ns_opp["results"][-1]["saved_best"] and (ho_dir / "best_model.zip").read_bytes() != best_model


@pytest.mark.parametrize("label", ["feudal", "alphazero"])
def test_ppo_training_notebook_judges_the_pairing_for_what_it_trains(tmp_path, monkeypatch, label):
    """It trains MaskablePPO on env.reward_config whatever the label says, so unpaired shaping settings are refused.

    As train_self_play.py refuses them; validating the config judges them for the label, whose
    trainer reads neither setting.
    """
    from reinforcetactics.rl.config import load_config, save_config

    monkeypatch.chdir(ROOT)
    cfg = load_config("configs/self_play/self_play.yaml")
    cfg.algorithm = label
    cfg.env.per_turn_potential = True
    config = tmp_path / "labelled.yaml"
    save_config(cfg, config)

    ns: dict = {"SAVE_DIR": tmp_path / "out", "USE_GOOGLE_DRIVE": False, "DEVICE": "cpu"}
    exec(_cell("ppo_training", "from reinforcetactics.rl.ppo_extensions import TurnDiscountedMaskablePPO"), ns)
    configure_src = _cell("ppo_training", "BOOTSTRAP_CHECKPOINT = None")
    with pytest.raises(ValueError, match="must be set together"):
        exec(configure_src.replace('Path("configs/self_play/self_play.yaml")', f"Path({str(config)!r})"), ns)
    assert not list((tmp_path / "out").rglob("resolved_config.yaml"))


def test_bootstrap_run_analysis_notebook_uses_run_summary_with_phase_b_c1_fields(tmp_path):
    """Execute bootstrap_run_analysis.ipynb cells on a synthetic Phase B/C1 run dir."""
    import pandas as pd
    import yaml

    run_dir = tmp_path / "20261211_120000_phaseb_s42"
    stage_dir = run_dir / "starter_random"
    stage_dir.mkdir(parents=True)

    resolved_cfg = {
        "algorithm": "maskable_ppo",
        "seed": 42,
        "env": {
            "action_space_type": "flat_discrete",
            "flat_action_version": 4,
            "enabled_units": ["W", "M", "C", "A", "K"],
            "per_turn_potential": True,
            "include_action_descriptors": True,
            "reward_config": {"turn_penalty": -1.0},
        },
        "ppo": {"policy": "SpatialPointerPolicy", "turn_discounting": True},
        "eval": {"eval_deterministic": False, "pair_seat_seeds": True, "screen_episodes": 24},
        "curriculum": {
            "promotion_criterion": "wilson",
            "stages": [
                {
                    "name": "starter_random",
                    "map_file": "maps/1v1/starter.csv",
                    "opponent": "random",
                    "promotion_win_rate": 0.7,
                    "patience": 2,
                    "max_timesteps": 100000,
                }
            ],
        },
    }
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_cfg), encoding="utf-8")
    (run_dir / "run_status.json").write_text(json.dumps({"status": "completed_curriculum"}), encoding="utf-8")
    (run_dir / "train_metrics.csv").write_text(
        "timesteps,stage,attempt,rollout/ep_rew_mean,rollout/ep_len_mean,train/approx_kl,"
        "train/clip_fraction,train/entropy_loss,train/explained_variance,train/learning_rate,"
        "train/loss,train/policy_gradient_loss,train/value_loss,train/ent_coef\n"
        "4096,starter_random,0,25.0,30.0,0.012,0.08,-1.2,0.62,0.0003,0.4,-0.01,0.8,0.05\n",
        encoding="utf-8",
    )
    (stage_dir / "config.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "env_config": {"enabled_units": ["W", "M", "C", "A", "K"], "reward_config": {"turn_penalty": -1.0}},
                "extra": {
                    "promoted": True,
                    "eval_deterministic": False,
                    "stage_start_timesteps": 0,
                    "stage_end_timesteps": 10000,
                    "promotion": {"criterion": "wilson"},
                },
                "meta": {
                    "git": {"short": "abc1234", "dirty": False},
                    "libraries": {"reinforcetactics": "0.3.3", "torch": "2.11.0"},
                    "hardware": {"python": "3.12.0", "gpu_name": "NVIDIA L4"},
                },
            }
        ),
        encoding="utf-8",
    )
    (stage_dir / "eval_results.json").write_text(
        json.dumps(
            [
                {
                    "timesteps": 10000,
                    "episodes": 20,
                    "wins": 17,
                    "losses": 2,
                    "draws": 1,
                    "win_rate": 0.85,
                    "avg_reward": 40.0,
                    "avg_length": 35.0,
                    "deterministic": False,
                    "pair_seat_seeds": True,
                    "by_seat": {
                        "1": {"episodes": 10, "wins": 9, "losses": 1, "draws": 0, "win_rate": 0.9},
                        "2": {"episodes": 10, "wins": 8, "losses": 1, "draws": 1, "win_rate": 0.8},
                    },
                    "passive_turn_rate": 0.05,
                    "seize_available_rate": 0.25,
                    "policy_health": {
                        "mean_norm_entropy": 0.42,
                        "greedy_disagreement_rate": 0.15,
                        "value_mae": 3.5,
                        "value_bias": -0.2,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    from reinforcetactics.experiments.run_summary import discover_bootstrap_runs, summarize_run_dirs

    analyse_src = _cell("bootstrap_run_analysis", "summarize_run_dirs(")
    save_src = _cell("bootstrap_run_analysis", "detail_path = out_root")
    reach_src = _cell("bootstrap_run_analysis", "reach_view =")
    health_src = _cell("bootstrap_run_analysis", "health_view =")
    disconnect_src = _cell("bootstrap_run_analysis", "DISCONNECT_ON_FINISH")

    ns: dict = {
        "Path": Path,
        "json": json,
        "pd": pd,
        "discover_bootstrap_runs": discover_bootstrap_runs,
        "summarize_run_dirs": summarize_run_dirs,
        "DRIVE_BOOTSTRAP_ROOT": str(tmp_path),
        "OUTPUT_DIR": str(tmp_path / "out"),
        "CONFIDENCE": 0.95,
    }
    exec(analyse_src, ns)
    exec(save_src, ns)
    exec(reach_src, ns)
    exec(health_src, ns)
    exec(disconnect_src, ns)

    summary_df = ns["summary_df"]
    assert len(summary_df) == 1
    row = summary_df.iloc[0]
    assert row["policy"] == "SpatialPointerPolicy"
    assert bool(row["turn_discounting"]) is True
    assert bool(row["per_turn_potential"]) is True
    assert row["termination"] == "completed"
    assert row["stages_cleared"] == 1
    assert row["train_approx_kl_mean"] == pytest.approx(0.012)
    assert row["final_policy_norm_entropy"] == pytest.approx(0.42)
    assert row["ci_method"] == "paired_seat_bonferroni_wilson"
    assert (tmp_path / "out" / "runs_summary.csv").is_file()
    assert (tmp_path / "out" / "runs_per_stage.csv").is_file()
    assert (tmp_path / "out" / "runs_detail.json").is_file()
