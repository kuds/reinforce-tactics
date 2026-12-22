"""Review fixes on the curriculum runner's resume, gate and run-record edges.

* boot-1: a resume applies ``cfg.ppo`` to the loaded checkpoint (a forced
  resume with edited hyperparameters trained on with the old ones); a
  different policy or ``policy_kwargs`` is refused even when forced.
* boot-2: ``curriculum_feasibility`` counts the evals a stage's gate can judge.
* boot-3: ``run_curriculum`` writes ``resolved_config.yaml`` itself and
  refuses to resume a run directory that has none.
* boot-7: the default best-checkpoint window covers ``min_timesteps_before_promotion``.
* boot-8 / rep-10: ``stages_completed`` counts promoted stages, the best
  checkpoint's attempt and the stall verdict are recorded.
* boot-11: a real tiny model, killed mid-stage and resumed through the
  default loader, leaves artifacts that agree with each other and with an
  uninterrupted run.
* boot-v2: a resume does not need the warm-start file, unless stage 1 starts over.
* cfg-6: ``preflight_config`` rejects configs that crashed at run start.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from reinforcetactics.rl import bootstrap, callbacks
from reinforcetactics.rl.bootstrap import CurriculumStalled, ResumeError, run_curriculum
from reinforcetactics.rl.config import TrainingConfig, config_from_dict, load_config, save_config
from tests.test_curriculum_recovery import MAP, _cfg, _config_json, _Env, _fake_evaluate, _run, _ScriptedModel, _stage

REPO_ROOT = Path(__file__).resolve().parents[1]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resume(cfg: TrainingConfig, out: Path, programs: dict[str, list[list[float]]], **kwargs: Any):
    """``run_curriculum(resume=True)`` with a scripted model loaded from the checkpoint it names.

    ``programs`` names the stages still to train; the first of them is the one resumed.
    """
    names = [s.name for s in cfg.curriculum.stages]

    def loader(path, vec_env, cfg_arg, output_dir):
        model = _ScriptedModel(programs, names)
        model.stage_offset = min(names.index(name) for name in programs)
        model.num_timesteps = _json(Path(path))["num_timesteps"]
        return model

    return run_curriculum(
        cfg,
        out,
        train_env_factory=lambda s, c: _Env(),
        eval_env_factory=lambda s, c: _Env(),
        model_factory=lambda *a: _ScriptedModel(programs, names),
        model_loader=loader,
        resume=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# boot-3: the runner owns the run record
# ---------------------------------------------------------------------------


class TestRunRecord:
    def test_a_fresh_start_writes_the_resolved_record(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a"))
        _run(cfg, tmp_path / "run", {"a": [[0.95, 0.95]]}, monkeypatch)
        record = tmp_path / "run" / "resolved_config.yaml"
        save_config(bootstrap.resolve_config(cfg), tmp_path / "expected.yaml")
        assert record.read_text() == (tmp_path / "expected.yaml").read_text()
        assert not list((tmp_path / "run").glob("*.partial"))
        # eval_seats is one of the values only the resolved config has.
        assert load_config(record).eval.eval_seats == [1]

    def test_a_record_that_cannot_be_written_stops_the_run_before_training(self, tmp_path, monkeypatch):
        def refuse(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("os.replace", refuse)  # what the atomic writer renames the record into place with
        built = []
        with pytest.raises(OSError, match="disk full"):
            run_curriculum(
                _cfg(_stage("a")),
                tmp_path,
                train_env_factory=lambda s, c: built.append(s) or _Env(),
                eval_env_factory=lambda s, c: _Env(),
                model_factory=lambda *a: pytest.fail("no model may be built"),
            )
        assert built == [] and not list(tmp_path.glob("resolved_config.yaml*"))

    def test_a_resume_without_the_record_is_refused_unless_forced(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a"), _stage("b"))
        with pytest.raises(KeyboardInterrupt):
            _run(cfg, tmp_path, {"a": [[0.95, 0.95]], "b": [[0.5, 0.5, 0.95, 0.95]]}, monkeypatch, interrupt_at=("b", 0, 2))
        (tmp_path / "resolved_config.yaml").unlink()
        # A different seed, discount and gate: none of them is in the manifest's curriculum hash.
        other = _cfg(_stage("a"), _stage("b"), ppo={"gamma": 0.9}, eval={"eval_deterministic": True})
        other.seed = 99
        assert bootstrap.resume_mismatches(other, tmp_path) == []
        with pytest.raises(ResumeError, match=r"no resolved_config\.yaml.*force=True"):
            _resume(other, tmp_path, {"b": [[0.95, 0.95]]})
        assert not (tmp_path / "resolved_config.yaml").exists()
        # Forced, the config given becomes the record, so the next resume is checked against it.
        result = _resume(cfg, tmp_path, {"b": [[0.95, 0.95]]}, force=True)
        assert [h["promoted"] for h in result["history"]] == [True, True]
        assert load_config(tmp_path / "resolved_config.yaml").seed == cfg.seed

    def test_a_forced_resume_does_not_replace_an_existing_record(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a"), _stage("b"))
        with pytest.raises(KeyboardInterrupt):
            _run(cfg, tmp_path, {"a": [[0.95, 0.95]], "b": [[0.5, 0.5, 0.95, 0.95]]}, monkeypatch, interrupt_at=("b", 0, 2))
        before = (tmp_path / "resolved_config.yaml").read_text()
        forced = _cfg(_stage("a"), _stage("b"), ppo={"gamma": 0.9})
        _resume(forced, tmp_path, {"b": [[0.95, 0.95]]}, force=True)
        # train_bootstrap.py archives the old record and writes the new one; the library leaves it alone.
        assert (tmp_path / "resolved_config.yaml").read_text() == before


# ---------------------------------------------------------------------------
# boot-v2: the warm start on a resume
# ---------------------------------------------------------------------------


class TestWarmStartOnResume:
    def _interrupted(self, tmp_path, monkeypatch) -> tuple[TrainingConfig, Path]:
        warm = tmp_path / "bc" / "bc_warmstart.zip"
        warm.parent.mkdir()
        warm.write_bytes(b"weights")
        # multi_discrete: flat_discrete would read the flat version from this stand-in archive.
        cfg = _cfg(_stage("a"), env={"action_space_type": "multi_discrete"})
        cfg.warm_start_path = str(warm)
        with pytest.raises(KeyboardInterrupt):
            _run(cfg, tmp_path / "run", {"a": [[0.5, 0.5, 0.95, 0.95]]}, monkeypatch, interrupt_at=("a", 0, 2))
        shutil.rmtree(warm.parent)
        return cfg, tmp_path / "run"

    def test_a_resume_from_a_checkpoint_does_not_need_the_warm_start_file(self, tmp_path, monkeypatch):
        cfg, run = self._interrupted(tmp_path, monkeypatch)
        result = _resume(cfg, run, {"a": [[0.95, 0.95]]})
        assert result["history"][0]["promoted"] is True
        # Its provenance is still the run's, from the manifest.
        assert _json(run / "run_status.json")["warm_start"]["used"] is True

    def test_a_resume_that_starts_stage_1_over_still_needs_it(self, tmp_path, monkeypatch):
        cfg, run = self._interrupted(tmp_path, monkeypatch)
        (run / "a" / "latest.zip").unlink()
        with pytest.raises(ResumeError, match="stage 1 starts over from warm_start_path"):
            _resume(cfg, run, {"a": [[0.95, 0.95]]})

    def test_a_fresh_start_still_requires_it(self, tmp_path):
        cfg = _cfg(_stage("a"))
        cfg.warm_start_path = str(tmp_path / "gone.zip")
        with pytest.raises(FileNotFoundError, match="warm_start_path"):
            run_curriculum(cfg, tmp_path / "run")
        assert not (tmp_path / "run").exists()


# ---------------------------------------------------------------------------
# boot-7: the best checkpoint and the promotion window
# ---------------------------------------------------------------------------


class TestBestCheckpointWindow:
    # Evals every 10 steps. The first (95%) falls inside min_timesteps_before_promotion,
    # so the gate ignores it; the stage promotes on the evals at 30 and 40.
    PROGRAM = {"a": [[0.95, 0.5, 0.92, 0.92]]}

    def test_default_keeps_evals_the_gate_ignores_out_of_the_best_race(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a", min_timesteps_before_promotion=30))
        result, _ = _run(cfg, tmp_path, self.PROGRAM, monkeypatch)
        entry = result["history"][0]
        assert entry["promoted"] is True
        assert [(r["timesteps"], r["best_eligible"], r["saved_best"]) for r in entry["results"]] == [
            (10, False, False),
            (20, False, False),
            (30, True, True),
            (40, True, False),
        ]
        # The handed-on checkpoint is from inside the window (it used to be the 95% eval at step 10).
        assert entry["best_checkpoint_stage_steps"] == 30 and entry["best_win_rate"] == pytest.approx(0.9)
        assert entry["peak_win_rate"] == pytest.approx(0.95)

    def test_an_explicit_setting_is_taken_as_given(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a", min_timesteps_before_promotion=30), eval={"best_eligible_after": 0})
        result, _ = _run(cfg, tmp_path, self.PROGRAM, monkeypatch)
        assert result["history"][0]["best_checkpoint_stage_steps"] == 10

    def test_a_shorter_window_keeps_one_eval_interval(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a", min_timesteps_before_promotion=5), eval={"eval_freq": 20})
        result, _ = _run(cfg, tmp_path, {"a": [[0.95, 0.95, 0.95, 0.95]]}, monkeypatch)
        rows = result["history"][0]["results"]
        assert [(r["timesteps"], r["best_eligible"]) for r in rows] == [(10, False), (20, True)]


# ---------------------------------------------------------------------------
# boot-8 / rep-10: what a stall and a retry record
# ---------------------------------------------------------------------------


class TestRunRecordCounts:
    def test_a_stall_counts_the_promoted_stages_and_records_its_verdict(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a"), _stage("b", max_retries=0, promotion_criterion="wilson"))
        with pytest.raises(CurriculumStalled) as excinfo:
            _run(cfg, tmp_path, {"a": [[0.95, 0.95]], "b": [[0.95, 0.95, 0.95]]}, monkeypatch)
        status = _json(tmp_path / "run_status.json")
        # Stage b is the last of two and did not promote (len(history) said 2, as a finished run does).
        assert status["stages_completed"] == 1 and status["stage_count"] == 2 and status["stalled_stage"] == "b"
        assert status["verdict"].startswith("peak Wilson 95% lower bound of win_rate")
        assert status["verdict"] in str(excinfo.value)

    def test_a_completed_run_counts_every_stage(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a"), _stage("b"))
        _run(cfg, tmp_path, {"a": [[0.95, 0.95]], "b": [[0.95, 0.95]]}, monkeypatch)
        status = _json(tmp_path / "run_status.json")
        assert status["stages_completed"] == 2 and "verdict" not in status

    def test_the_best_checkpoints_attempt_is_recorded(self, tmp_path, monkeypatch, capsys):
        # Attempt 1 (10 steps each eval, 40-step budget) fails; the retry's second eval is the best.
        cfg = _cfg(_stage("a", max_timesteps=40), _stage("b"))
        result, _ = _run(cfg, tmp_path, {"a": [[0.4, 0.5, 0.3, 0.2], [0.6, 0.95, 0.95]], "b": [[0.95, 0.95]]}, monkeypatch)
        entry = result["history"][0]
        assert entry["retries"] == 1 and entry["promoted"] is True
        # 60 stage steps is past the 40-step budget of one attempt: the attempt says why.
        assert entry["best_checkpoint_stage_steps"] == 60 and entry["best_checkpoint_attempt"] == 1
        assert _config_json(tmp_path, "a")["extra"]["best_checkpoint_attempt"] == 1
        completed = _json(tmp_path / "run_manifest.json")["completed"]
        assert completed[0]["summary"]["best_checkpoint_attempt"] == 1
        out = capsys.readouterr().out
        assert "peak @ 60 stage steps in attempt 2 (2 attempts of 40 steps each)" in out
        assert "peak @ 60/40" not in out
        # A stage that needed no retry keeps the short form.
        assert result["history"][1]["best_checkpoint_attempt"] == 0

    def test_no_best_checkpoint_has_no_attempt(self):
        assert bootstrap._best_checkpoint_attempt(None, [], []) is None
        # The row that saved it is gone (a resume replayed that eval): the attempts' step ranges decide.
        attempts = [
            {"attempt": 0, "start_timesteps": 0, "end_timesteps": 40},
            {"attempt": 1, "start_timesteps": 40, "end_timesteps": 80},
        ]
        assert bootstrap._best_checkpoint_attempt(60, [{"timesteps": 60, "saved_best": False}], attempts) == 1
        assert bootstrap._best_checkpoint_attempt(500, [], attempts) is None

    def test_a_resumed_history_carries_the_attempt(self, tmp_path, monkeypatch):
        cfg = _cfg(_stage("a", max_timesteps=40), _stage("b"))
        programs = {"a": [[0.4, 0.5, 0.3, 0.2], [0.6, 0.95, 0.95]], "b": [[0.5, 0.5, 0.95, 0.95]]}
        with pytest.raises(KeyboardInterrupt):
            _run(cfg, tmp_path, programs, monkeypatch, interrupt_at=("b", 0, 2))
        result = _resume(cfg, tmp_path, {"b": [[0.95, 0.95]]})
        assert result["history"][0]["from_previous_session"] is True
        assert result["history"][0]["best_checkpoint_attempt"] == 1


# ---------------------------------------------------------------------------
# boot-2: can the budget reach the evals the gate needs
# ---------------------------------------------------------------------------


class TestCurriculumFeasibility:
    def _row(self, *, eval_freq: int = 1024, n_envs: int = 1, **stage: Any) -> dict[str, Any]:
        cfg = _cfg(_stage("a", **stage), eval={"eval_freq": eval_freq}, env={"n_envs": n_envs})
        return bootstrap.curriculum_feasibility(cfg)[0]

    def test_counts(self):
        # The reviewer's stalling run: one eval can count, two are needed.
        row = self._row(max_timesteps=1500, min_timesteps_before_promotion=600, patience=2)
        assert (row["needed"], row["gate_evals_aligned"], row["gate_evals_min"], row["feasible"]) == (2, 1, 0, False)
        # No window: the eval at the stage's first step counts, wherever the stage starts.
        row = self._row(max_timesteps=2048, patience=2)
        assert (row["gate_evals_aligned"], row["gate_evals_min"], row["feasible"]) == (3, 3, True)
        # A window: boundaries at 1024 and 2048 when aligned, only one of them otherwise.
        row = self._row(max_timesteps=2048, min_timesteps_before_promotion=1000, patience=2)
        assert (row["gate_evals_aligned"], row["gate_evals_min"], row["feasible"]) == (2, 1, True)
        # A window no longer than the first step is already open at the entry eval.
        assert self._row(max_timesteps=2048, min_timesteps_before_promotion=8, n_envs=8)["gate_evals_min"] == 3
        # A rolling gate needs a full window before its first comparison.
        row = self._row(max_timesteps=2048, patience=2, promotion_criterion="rolling", promotion_rolling_k=3)
        assert (row["needed"], row["feasible"]) == (4, False)
        # A window that opens with the last step, between two eval boundaries.
        assert self._row(max_timesteps=1500, min_timesteps_before_promotion=1500)["gate_evals_aligned"] == 0

    def test_warnings_tell_cannot_from_may_not(self):
        cannot = _cfg(_stage("a", max_timesteps=1500, min_timesteps_before_promotion=600), eval={"eval_freq": 1024})
        (message,) = bootstrap.feasibility_warnings(cannot)
        assert "stage 'a' cannot promote: at most 1 eval(s)" in message and "needs 2 (patience)" in message
        may_not = _cfg(_stage("a", max_timesteps=2048, min_timesteps_before_promotion=1000), eval={"eval_freq": 1024})
        (message,) = bootstrap.feasibility_warnings(may_not)
        assert "stage 'a' may not be able to promote: as few as 1 eval(s)" in message and "up to 2" in message
        assert bootstrap.feasibility_warnings(_cfg(_stage("a", max_timesteps=2048), eval={"eval_freq": 1024})) == []

    def test_a_learning_rate_that_reaches_zero_early_is_named(self):
        """curr-3: ``ppo.lr_schedule: linear`` froze a stage from its anneal_horizon on, and nothing said so."""
        cfg = _cfg(
            _stage("early", max_timesteps=4096, anneal_horizon=1024),
            _stage("whole", max_timesteps=4096),
            _stage("floor", max_timesteps=4096, learning_rate={"start": 3e-4, "end": 3e-5, "horizon": 1024}),
            _stage("own", max_timesteps=4096, learning_rate={"start": 3e-4, "end": 0.0, "horizon": 1000}),
            _stage("fixed", max_timesteps=4096, anneal_horizon=1024, learning_rate=1e-4),
            eval={"eval_freq": 1024},
        )
        assert [w.split(":")[0] for w in bootstrap.feasibility_warnings(cfg)] == [
            "stage 'own' stops learning at step 1,000 of its 4,096"
        ]
        cfg.ppo.lr_schedule = "linear"
        early, own = bootstrap.feasibility_warnings(cfg)
        assert early.startswith("stage 'early' stops learning at step 1,024 of its 4,096") and "last 3,072 steps" in early
        assert own.startswith("stage 'own' stops learning")

    @pytest.mark.parametrize(("critic_steps", "budget", "named"), [(0, 100, False), (3072, 4096, False), (3073, 4096, True)])
    def test_a_critic_phase_that_takes_every_rollout_of_the_first_stage_is_named(self, critic_steps, budget, named):
        """The phase covers whole rollouts, 1,024 steps each here: 3,073 steps take the fourth and last one too."""
        cfg = _cfg(_stage("a", max_timesteps=budget), eval={"eval_freq": 1}, env={"n_envs": 2}, ppo={"n_steps": 512})
        cfg.warm_start_critic_steps = critic_steps
        messages = bootstrap.feasibility_warnings(cfg)
        assert len(messages) == named
        assert all("stage 'a' does not train the policy after a warm start" in message for message in messages)

    def test_shipped_configs(self):
        """Only the pilot, unpromotable on purpose, is flagged; the finding's --set is caught."""
        for name in ("bootstrap", "bootstrap_validation", "bootstrap_phase_b", "advanced_bridge_handoff"):
            assert bootstrap.feasibility_warnings(load_config(REPO_ROOT / "configs" / "ppo" / f"{name}.yaml")) == [], name
        pilot = bootstrap.curriculum_feasibility(load_config(REPO_ROOT / "configs" / "ppo" / "advanced_bridge_pilot.yaml"))
        assert [(r["needed"], r["gate_evals_aligned"], r["gate_evals_min"]) for r in pilot] == [(2, 1, 0)]
        cfg = load_config(REPO_ROOT / "configs" / "ppo" / "bootstrap.yaml")
        cfg.eval.eval_freq = 400_000
        flagged = [r["stage"] for r in bootstrap.curriculum_feasibility(cfg) if not r["feasible"]]
        assert flagged == ["starter_simple", "starter_mixed_random_simple", "starter_random"]


# ---------------------------------------------------------------------------
# cfg-6: configs that crashed when the run started
# ---------------------------------------------------------------------------


class TestPreflight:
    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"ppo": {"device": "gpu"}}, "ppo.device 'gpu' is not a torch device"),
            ({"ppo": {"policy": "MlpPolicy"}}, "ppo.policy 'MlpPolicy' cannot read the game's dict observation space"),
            ({"ppo": {"policy": "nope.Policy"}}, "ppo.policy 'nope.Policy' cannot be imported"),
            (
                {"ppo": {"policy_kwargs": {"features_extractor_class": "nope.X"}}},
                "ppo.policy_kwargs.features_extractor_class cannot be imported",
            ),
            (
                {"ppo": {"policy_kwargs": {"features_extractor_class": "reinforcetactics.rl.bootstrap.Nope"}}},
                "ppo.policy_kwargs.features_extractor_class cannot be imported",
            ),
            (
                {"ppo": {"policy_kwargs": {"activation_fn": "torch.nn.Nope"}}},
                "ppo.policy_kwargs.activation_fn cannot be imported",
            ),
            (
                {"ppo": {"policy_kwargs": {"optimizer_class": "AdamW"}}},
                "ppo.policy_kwargs.optimizer_class string 'AdamW' is not dotted",
            ),
            (
                {"ppo": {"policy_kwargs": {"activation_fn": ".Tanh"}}},
                "ppo.policy_kwargs.activation_fn string '.Tanh' is not dotted",
            ),
            ({"seed": 2**32}, "seed must be at most 2\\*\\*32 - 1"),
        ],
    )
    def test_rejected_before_anything_is_written(self, tmp_path, change, message):
        cfg = _cfg(_stage("a"))
        cfg.seed = change.pop("seed", cfg.seed)
        for section, values in change.items():
            for key, value in values.items():
                setattr(getattr(cfg, section), key, value)
        with pytest.raises(ValueError, match=message):
            bootstrap.preflight_config(cfg)
        with pytest.raises(ValueError, match=message):
            run_curriculum(cfg, tmp_path / "run")
        assert not (tmp_path / "run").exists()

    def test_no_stages(self, tmp_path):
        cfg = config_from_dict({"env": {"n_envs": 1}})
        with pytest.raises(ValueError, match="curriculum.stages is empty"):
            bootstrap.preflight_config(cfg)
        with pytest.raises(ValueError, match="curriculum.stages is empty"):
            run_curriculum(cfg, tmp_path / "run")
        assert not (tmp_path / "run").exists()

    @pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "cuda:1", "mps"])
    def test_accepts_every_documented_device(self, device):
        cfg = _cfg(_stage("a"))
        cfg.ppo.device = device
        bootstrap.preflight_config(cfg)

    def test_accepts_the_shipped_policies(self):
        for name in ("bootstrap", "bootstrap_phase_b", "advanced_bridge_pilot"):
            bootstrap.preflight_config(load_config(REPO_ROOT / "configs" / "ppo" / f"{name}.yaml"))


# ---------------------------------------------------------------------------
# boot-1 / boot-11: a real model, killed and resumed through the default loader
# ---------------------------------------------------------------------------


class _Killed(Exception):
    """Ends the first session the way SIGKILL does: no interrupt handler, no last checkpoint."""


def _real_config(**ppo: Any) -> TrainingConfig:
    """Two real stages; every eval passes (threshold 0), so each promotes at its window's first eval."""
    stage = {"map_file": MAP, "opponent": "noop", "promotion_win_rate": 0.0, "patience": 1}
    return config_from_dict(
        {
            "seed": 3,
            "env": {
                "n_envs": 1,
                "use_subprocess": False,
                "action_space_type": "flat_discrete",
                "max_flat_actions": 64,
                "max_steps": 20,
                "max_turns": 4,
                "enabled_units": ["W"],
            },
            "ppo": {
                "n_steps": 32,
                "batch_size": 16,
                "n_epochs": 1,
                "device": "cpu",
                "policy_kwargs": {"net_arch": [8]},
                **ppo,
            },
            # A checkpoint every 48 steps lands mid-rollout (rollouts are 32 steps), between two evals.
            "eval": {"eval_freq": 32, "n_eval_episodes": 1, "checkpoint_freq": 48, "eval_both_modes": False},
            "curriculum": {
                "stages": [
                    {**stage, "name": "s1", "min_timesteps_before_promotion": 96, "max_timesteps": 192},
                    {**stage, "name": "s2", "min_timesteps_before_promotion": 64, "max_timesteps": 128},
                ]
            },
        }
    )


def _kill_at(monkeypatch: pytest.MonkeyPatch, step: int) -> None:
    """Raise ``_Killed`` from inside ``learn()`` once the run has taken ``step`` env steps."""
    original = callbacks.RollingCheckpointCallback._on_step

    def on_step(self) -> bool:
        keep_going = original(self)
        if self.num_timesteps >= step:
            raise _Killed
        return keep_going

    monkeypatch.setattr(callbacks.RollingCheckpointCallback, "_on_step", on_step)


def _eval_steps(run: Path, stage: str) -> list[int]:
    return [json.loads(line)["timesteps"] for line in (run / stage / "eval_results.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def real_runs(tmp_path_factory) -> dict[str, Path]:
    """An uninterrupted run, and the same run killed at step 80 (its last checkpoint: step 48)."""
    root = tmp_path_factory.mktemp("real_runs")
    run_curriculum(_real_config(), root / "baseline")
    with pytest.MonkeyPatch.context() as patch:
        _kill_at(patch, 80)
        with pytest.raises(_Killed):
            run_curriculum(_real_config(), root / "killed")
    return {"baseline": root / "baseline", "killed": root / "killed"}


def _copy(real_runs: dict[str, Path], tmp_path: Path) -> Path:
    return Path(shutil.copytree(real_runs["killed"], tmp_path / "run"))


class TestRealResume:
    def test_the_kill_left_a_mid_rollout_checkpoint_and_later_rows(self, real_runs):
        run = real_runs["killed"]
        current = _json(run / "run_manifest.json")["current"]
        assert current["stage"] == "s1" and current["latest_timesteps"] == 48
        assert not (run / "run_status.json").exists()
        # The eval at 64 and the rollout ending there were written after that checkpoint.
        assert _eval_steps(run, "s1")[-1] == 64
        with (run / "train_metrics.csv").open(encoding="utf-8") as fh:
            assert [int(r["timesteps"]) for r in csv.DictReader(fh)] == [32, 64]

    def test_resumed_artifacts_agree_with_each_other_and_an_uninterrupted_run(self, real_runs, tmp_path):
        run, baseline = _copy(real_runs, tmp_path), real_runs["baseline"]
        result = run_curriculum(_real_config(), run, resume=True)

        status = _json(run / "run_status.json")
        assert status["status"] == "completed_curriculum" and status["resume_count"] == 1
        assert status["stages_completed"] == status["stage_count"] == 2
        manifest = _json(run / "run_manifest.json")
        assert manifest["current"] is None and [e["stage"] for e in manifest["completed"]] == ["s1", "s2"]
        assert [h["promoted"] for h in result["history"]] == [True, True]

        s1, s2 = (_json(run / s / "config.json")["extra"] for s in ("s1", "s2"))
        for stage in ("s1", "s2"):
            steps = _eval_steps(run, stage)
            # The timeline of the uninterrupted run: the evals after the checkpoint were replayed
            # at the same steps, once each.
            assert steps == _eval_steps(baseline, stage) and len(steps) == len(set(steps)), stage
            assert steps == sorted(steps)
            # The stage-end JSON is the JSONL's rows.
            assert [r["timesteps"] for r in _json(run / stage / "eval_results.json")] == steps
        assert _eval_steps(run, "s1") == [1, 32, 64, 96] and _eval_steps(run, "s2") == [97, 128, 160]
        assert s1["resumed"] is True and s2["resumed"] is False
        assert (s1["stage_start_timesteps"], s1["stage_end_timesteps"]) == (0, 96)
        assert (s2["stage_start_timesteps"], s2["stage_end_timesteps"]) == (96, 160)
        # Both best checkpoints come from inside their promotion windows.
        assert s1["best_checkpoint_stage_steps"] == 96 and s2["best_checkpoint_stage_steps"] == 64

        with (run / "bootstrap_results.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [(r["stage"], int(r["timesteps"])) for r in rows] == [
            *[("s1", t) for t in _eval_steps(run, "s1")],
            *[("s2", t) for t in _eval_steps(run, "s2")],
        ]
        with (run / "train_metrics.csv").open(encoding="utf-8") as fh:
            trained = [int(r["timesteps"]) for r in csv.DictReader(fh)]
        # The row written after the checkpoint (64) went; the timeline restarts from 48 and never repeats.
        assert trained == sorted(set(trained)) and trained[0] == 32 and 64 not in trained
        assert trained[1] == 48 + 32

        model = result["model"]
        assert model.num_timesteps == 160
        from reinforcetactics.rl.saved_policy import load_saved_policy

        assert load_saved_policy(run / "final_model.zip", device="cpu").num_timesteps == 160
        assert not (run / "s1" / "latest.zip").exists() and not (run / "s2" / "latest.zip").exists()

    def test_an_unforced_resume_trains_with_the_recorded_hyperparameters(self, real_runs, tmp_path):
        run = _copy(real_runs, tmp_path)
        cfg = _real_config()
        model = run_curriculum(cfg, run, resume=True)["model"]
        assert (model.gamma, model.n_steps, model.batch_size, model.seed) == (0.99, 32, 16, 3)
        with pytest.raises(ResumeError, match=r"differs from the run's at:\n  ppo\.gamma"):
            run_curriculum(_real_config(gamma=0.9), _copy(real_runs, tmp_path / "again"), resume=True)

    def test_a_forced_resume_trains_with_the_edited_hyperparameters(self, real_runs, tmp_path):
        """boot-1: the loaded model kept the checkpoint's values while the records claimed the new ones."""
        run = _copy(real_runs, tmp_path)
        edited = {
            "gamma": 0.9,
            "gae_lambda": 0.8,
            "n_steps": 16,
            "batch_size": 8,
            "n_epochs": 2,
            "clip_range": 0.1,
            "vf_coef": 0.25,
            "max_grad_norm": 2.0,
            "target_kl": 0.5,
            "clip_range_vf": 7.0,
            "normalize_advantage": False,
            "learning_rate": 1e-4,
            "ent_coef": 0.01,
        }
        cfg = _real_config(**edited)
        cfg.seed = 11
        model = run_curriculum(cfg, run, resume=True, force=True)["model"]
        for name in bootstrap.RESUME_APPLIED_PPO_FIELDS:
            value = getattr(model, name)
            value = value(1.0) if name.startswith("clip_range") else value
            assert value == pytest.approx(edited[name]), name
        buffer = model.rollout_buffer
        assert (buffer.gamma, buffer.gae_lambda, buffer.buffer_size) == (0.9, 0.8, 16)
        assert model.ent_coef == 0.01 and model.seed == 11
        assert [group["lr"] for group in model.policy.optimizer.param_groups] == [pytest.approx(1e-4)]
        # The run continued, it did not start over: the step axis and the timeline go on from the checkpoint.
        assert model.num_timesteps == 160 and _eval_steps(run, "s1") == [1, 32, 64, 96]
        # What the stage records as its hyperparameters is now what trained it.
        recorded = _json(run / "s1" / "config.json")["hyperparams"]
        assert {k: recorded[k] for k in ("gamma", "n_steps", "batch_size")} == {
            "gamma": 0.9,
            "n_steps": 16,
            "batch_size": 8,
        }

    @pytest.mark.parametrize(
        ("change", "path"),
        [
            ({"policy_kwargs": {"net_arch": [16]}}, "ppo.policy_kwargs.net_arch"),
            ({"policy": "SpatialPointerPolicy"}, "ppo.policy"),
        ],
    )
    def test_a_different_network_is_refused_even_when_forced(self, real_runs, tmp_path, change, path):
        run = _copy(real_runs, tmp_path)
        before = sorted(p.name for p in run.rglob("*"))
        with pytest.raises(ResumeError, match=rf"differs from the run's at {path}.*even with --force"):
            run_curriculum(_real_config(**change), run, resume=True, force=True)
        assert sorted(p.name for p in run.rglob("*")) == before

    def test_every_sb3_hyperparameter_has_a_resume_rule(self):
        """A field added to PPOConfig must be given one (see RESUME_APPLIED_PPO_FIELDS)."""
        elsewhere = {"learning_rate", "ent_coef", "device", "policy_kwargs"}
        assert set(_real_config().ppo.as_sb3_kwargs()) == set(bootstrap.RESUME_APPLIED_PPO_FIELDS) | elsewhere
        assert bootstrap.fixed_resume_differences(
            ["seed", "ppo.gamma", "ppo.policy", "ppo.policy_kwargs", "ppo.policy_kwargs.net_arch (1 -> 2 entries)"]
        ) == ["ppo.policy", "ppo.policy_kwargs", "ppo.policy_kwargs.net_arch (1 -> 2 entries)"]


def test_forced_resume_skips_the_network_check_when_the_record_cannot_be_read(tmp_path, monkeypatch, caplog):
    cfg = _cfg(_stage("a"), _stage("b"))
    with pytest.raises(KeyboardInterrupt):
        _run(cfg, tmp_path, {"a": [[0.95, 0.95]], "b": [[0.5, 0.5, 0.95, 0.95]]}, monkeypatch, interrupt_at=("b", 0, 2))
    (tmp_path / "resolved_config.yaml").write_text("curriculum: [not, a, mapping\n")
    monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _fake_evaluate)
    with caplog.at_level("WARNING", logger="reinforcetactics.rl.bootstrap"):
        result = _resume(cfg, tmp_path, {"b": [[0.95, 0.95]]}, force=True)
    assert [h["promoted"] for h in result["history"]] == [True, True]
    assert "could not compare the config with" in caplog.text
