"""--resume when run_manifest.json and <stage>/latest.zip disagree on the step (review infra-23).

The resume continues from latest.zip. A manifest that records a *later*
step than the zip holds (a GCS sync that stored the manifest but was cut
short before the zip; an older zip restored over a newer one) used to be
trusted: the resume trained from the zip's older weights while it kept the
eval rows, the promotion streak and the regression guard's count of the
lost steps, and evaluated nothing again until the manifest's eval block.
Now the resume rolls back to the zip: the later rows are dropped, the gate
is rebuilt from the rows it keeps, and the manifest records the rollback.
A manifest that is behind the zip, or level with it, resumes as before.

Also here: policy_summary.json, rewritten when a resumed run loads its
model, is written atomically.
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

from reinforcetactics.rl import bootstrap
from reinforcetactics.rl.bootstrap import ResumeError, _plan_resume, checkpoint_timesteps, run_curriculum
from tests.test_curriculum_recovery import _cfg, _Env, _fake_evaluate, _ScriptedModel, _stage


def _write_checkpoint(path: Path, num_timesteps: int) -> None:
    """An archive laid out like an SB3 save: a JSON ``data`` entry next to the weights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": num_timesteps, "gamma": 0.99}))
        archive.writestr("policy.pth", b"weights")


class TestCheckpointTimesteps:
    def test_reads_the_step_an_sb3_archive_records(self, tmp_path):
        _write_checkpoint(tmp_path / "latest.zip", 3072)
        assert checkpoint_timesteps(tmp_path / "latest.zip") == 3072

    def test_nothing_to_compare_is_none(self, tmp_path):
        assert checkpoint_timesteps(tmp_path / "missing.zip") is None
        (tmp_path / "fake.zip").write_text(json.dumps({"num_timesteps": 5}))  # not an archive
        assert checkpoint_timesteps(tmp_path / "fake.zip") is None
        with zipfile.ZipFile(tmp_path / "nodata.zip", "w") as archive:
            archive.writestr("policy.pth", b"weights")
        assert checkpoint_timesteps(tmp_path / "nodata.zip") is None
        with zipfile.ZipFile(tmp_path / "nostep.zip", "w") as archive:
            archive.writestr("data", json.dumps({"gamma": 0.99}))
        assert checkpoint_timesteps(tmp_path / "nostep.zip") is None


# ---------------------------------------------------------------------------
# The plan, from a hand-built run directory
# ---------------------------------------------------------------------------


def _row(ts: int, wr: float, attempt: int = 0) -> dict[str, Any]:
    return {"timesteps": ts, "attempt": attempt, "win_rate": wr, "gate_win_rate": wr, "eval_opponent": "random"}


def _in_progress_run(out: Path, *, zip_step: int, attempt: int = 0, attempt_start: int = 0):
    """Stage 'b' checkpointed at step 60 (manifest), its rows at 10..60, latest.zip at ``zip_step``."""
    cfg = _cfg(_stage("b", patience=3))
    rows = [_row(ts, 0.95 if ts >= 50 else 0.5, attempt) for ts in range(10, 70, 10)]
    stage_dir = out / "b"
    stage_dir.mkdir(parents=True)
    (stage_dir / "eval_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _write_checkpoint(stage_dir / "latest.zip", zip_step)
    current = {
        "stage": "b",
        "index": 0,
        "attempt": attempt,
        "stage_start_timesteps": 0,
        "attempt_start_timesteps": attempt_start,
        "attempts": [],
        "restored_from": None,
        "gate_record": None,
        "eval_state": {"best_win_rate": 0.95, "best_reward": 0.95, "best_timestep": 50, "peak_win_rate": 0.95},
        "latest_checkpoint": "b/latest.zip",
        "latest_timesteps": 60,
        "last_eval_block": 6,
        "promotion_state": {"consumed": 6, "streak": 2, "window": [], "promoted": False, "record": {"passes": 2}},
        "regression_guard_state": {"consumed": 6, "below": 1, "pending": None},
        "regression_restores": [{"timesteps": 30, "restored_at": 30}, {"timesteps": 50, "restored_at": 50}],
        "evals_at_checkpoint": 6,
    }
    manifest = {
        "version": bootstrap.MANIFEST_VERSION,
        "curriculum_hash": bootstrap._curriculum_hash(cfg),
        "stages": ["b"],
        "completed": [],
        "current": current,
        "resume_count": 0,
    }
    (out / bootstrap.MANIFEST_NAME).write_text(json.dumps(manifest))
    return cfg, current


class TestPlan:
    def test_level_with_the_checkpoint_resumes_as_recorded(self, tmp_path):
        cfg, current = _in_progress_run(tmp_path, zip_step=60)
        plan = _plan_resume(cfg, tmp_path)
        assert plan.rollback is None and plan.model_path == tmp_path / "b" / "latest.zip"
        assert [r["timesteps"] for r in plan.kept_rows] == [10, 20, 30, 40, 50, 60]
        assert plan.stage_state == current

    def test_behind_the_checkpoint_resumes_from_the_newer_zip_as_before(self, tmp_path):
        """Killed between the zip's save and the manifest write: the rows the manifest's gate state counts are kept."""
        cfg, current = _in_progress_run(tmp_path, zip_step=80)
        plan = _plan_resume(cfg, tmp_path)
        assert plan.rollback is None and plan.model_path == tmp_path / "b" / "latest.zip"
        assert [r["timesteps"] for r in plan.kept_rows] == [10, 20, 30, 40, 50, 60]
        assert plan.stage_state == current

    def test_ahead_of_the_checkpoint_rolls_back_to_it(self, tmp_path):
        cfg, current = _in_progress_run(tmp_path, zip_step=30)
        before = (tmp_path / bootstrap.MANIFEST_NAME).read_bytes()
        plan = _plan_resume(cfg, tmp_path)
        assert plan.model_path == tmp_path / "b" / "latest.zip"
        # Only the evals the zip's weights had been through.
        assert [r["timesteps"] for r in plan.kept_rows] == [10, 20, 30]
        state = plan.stage_state
        assert state is not None
        assert (state["latest_timesteps"], state["last_eval_block"], state["evals_at_checkpoint"]) == (30, 3, 3)
        # The streak and the guard's count were built on the dropped rows: rebuilt / restarted.
        assert state["promotion_state"] is None and state["regression_guard_state"] is None
        # A restore at 50 happened to the lost weights; the one at 30 is in the zip's past.
        assert state["regression_restores"] == [{"timesteps": 30, "restored_at": 30}]
        # best_model.zip on disk is what the recorded best describes; it stays.
        assert state["eval_state"] == current["eval_state"]
        assert plan.rollback == {
            "stage": "b",
            "attempt": 0,
            "manifest_timesteps": 60,
            "checkpoint_timesteps": 30,
            "evals_dropped": 3,
        }
        # Planning writes nothing (train_bootstrap.py --check-only plans too).
        assert (tmp_path / bootstrap.MANIFEST_NAME).read_bytes() == before

    def test_a_rollback_to_the_attempts_start_leaves_its_entry_block_open(self, tmp_path):
        """e2e-1: the attempt's starting zip precedes the entry eval in its own block, which must run again.

        Capping the block at the zip's step (here 0) marked block 0 done, so the
        entry eval at step 5 was dropped and never measured again.
        """
        cfg, _ = _in_progress_run(tmp_path, zip_step=0)
        rows = [_row(5, 0.5), *(_row(ts, 0.5) for ts in range(10, 70, 10))]
        (tmp_path / "b" / "eval_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        plan = _plan_resume(cfg, tmp_path)
        assert plan.kept_rows == []
        assert plan.stage_state is not None and plan.stage_state["last_eval_block"] == -1
        assert plan.rollback is not None and plan.rollback["evals_dropped"] == 7

    def test_a_rollback_leaves_an_eval_the_zip_did_not_go_through_open(self, tmp_path):
        """An eval that was still pending at the zip's step (no row at 40) is measured again, not skipped."""
        cfg, _ = _in_progress_run(tmp_path, zip_step=40)
        rows = [_row(ts, 0.5) for ts in (10, 20, 30, 50, 60)]
        (tmp_path / "b" / "eval_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        plan = _plan_resume(cfg, tmp_path)
        assert [r["timesteps"] for r in plan.kept_rows] == [10, 20, 30]
        assert plan.stage_state is not None and plan.stage_state["last_eval_block"] == 3

    def test_a_zip_from_before_the_attempt_began_is_refused(self, tmp_path):
        """The attempt's own checkpoint is gone: neither its rows nor its weights can be resumed honestly."""
        cfg, _ = _in_progress_run(tmp_path, zip_step=30, attempt=1, attempt_start=40)
        with pytest.raises(ResumeError, match=r"holds step 30, from before attempt 2 of stage 'b' began at step 40"):
            _plan_resume(cfg, tmp_path)

    def test_a_checkpoint_without_a_readable_step_is_trusted_as_before(self, tmp_path):
        cfg, current = _in_progress_run(tmp_path, zip_step=30)
        (tmp_path / "b" / "latest.zip").write_text(json.dumps({"num_timesteps": 30}))
        plan = _plan_resume(cfg, tmp_path)
        assert plan.rollback is None and plan.stage_state == current


# ---------------------------------------------------------------------------
# The runner: a run killed in stage 'b', resumed with each kind of skew
# ---------------------------------------------------------------------------


class _ZipModel(_ScriptedModel):
    """The scripted model, saving an SB3-like archive; every latest.zip it writes is kept by step."""

    def __init__(self, *args: Any, zips: dict[int, bytes], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.zips = zips

    def save(self, path: str) -> None:
        self.saved.append(str(path))
        _write_checkpoint(Path(path), self.num_timesteps)
        if Path(path).name.startswith("latest.zip"):
            self.zips[self.num_timesteps] = Path(path).read_bytes()


# Stage b evaluates every 10 steps (one scripted entry each) and checkpoints
# every 20; patience 2 at 0.9. The first session is killed after its eval at
# 60: the manifest's last checkpoint is at 60, with a pass at 60 (streak 1).
FIRST = {"b": [[0.5, 0.5, 0.5, 0.5, 0.5, 0.95, 0.5]]}
# The resumed session's evals, from wherever it continues.
RESUMED = {"b": [[0.95, 0.5, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]]}


def _first_session(tmp_path: Path, monkeypatch) -> tuple[Any, dict[int, bytes], dict[int, dict[str, Any]]]:
    monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _fake_evaluate)
    cfg = _cfg(_stage("b"))
    zips: dict[int, bytes] = {}
    manifests: dict[int, dict[str, Any]] = {}
    real_write = bootstrap._RunManifest.write

    def write(self):
        real_write(self)
        current = self.data.get("current") or {}
        if current.get("latest_timesteps") is not None:
            manifests[current["latest_timesteps"]] = copy.deepcopy(json.loads(self.path.read_text()))

    monkeypatch.setattr(bootstrap._RunManifest, "write", write)

    def factory(vec_env, cfg_arg, output_dir):
        model = _ZipModel(FIRST, ["b"], zips=zips)
        model.interrupt_at = ("b", 0, 6)
        return model

    with pytest.raises(KeyboardInterrupt):
        run_curriculum(
            cfg, tmp_path, train_env_factory=lambda s, c: _Env(), eval_env_factory=lambda s, c: _Env(), model_factory=factory
        )
    monkeypatch.setattr(bootstrap._RunManifest, "write", real_write)
    assert json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())["current"]["latest_timesteps"] == 60
    assert checkpoint_timesteps(tmp_path / "b" / "latest.zip") == 60
    assert sorted(zips) == [0, 20, 40, 60] and sorted(manifests) == [0, 20, 40, 60]
    return cfg, zips, manifests


def _resume(cfg: Any, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    loaded: dict[str, Any] = {}

    def loader(path, vec_env, cfg_arg, output_dir):
        model = _ZipModel(RESUMED, ["b"], zips={})
        model.num_timesteps = checkpoint_timesteps(path)
        loaded["path"], loaded["num_timesteps"] = Path(path), model.num_timesteps
        return model

    def must_not_build(*args):
        raise AssertionError("resume must load a checkpoint, not build a fresh model")

    result = run_curriculum(
        cfg,
        tmp_path,
        train_env_factory=lambda s, c: _Env(),
        eval_env_factory=lambda s, c: _Env(),
        model_factory=must_not_build,
        model_loader=loader,
        resume=True,
    )
    return result, loaded


def _timeline(result: dict[str, Any]) -> list[tuple[int, float]]:
    return [(r["timesteps"], r["win_rate"]) for r in result["history"][0]["results"]]


def _promoted_at(tmp_path: Path) -> int:
    return json.loads((tmp_path / "b" / "config.json").read_text())["extra"]["stage_end_timesteps"]


class TestRunner:
    def test_level_with_the_checkpoint(self, tmp_path, monkeypatch, caplog):
        cfg, _, _ = _first_session(tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.bootstrap"):
            result, loaded = _resume(cfg, tmp_path)
        assert loaded["num_timesteps"] == 60
        # The streak of 1 at 60 is the zip's own: one more pass (at 70) promotes.
        assert _timeline(result) == [(10, 0.5), (20, 0.5), (30, 0.5), (40, 0.5), (50, 0.5), (60, 0.95), (70, 0.95)]
        assert _promoted_at(tmp_path) == 70
        assert "resume_rollbacks" not in json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())
        assert "latest.zip holds step" not in caplog.text

    def test_manifest_ahead_of_the_checkpoint(self, tmp_path, monkeypatch, caplog):
        """The bucket's manifest is from step 60, its latest.zip from step 40."""
        cfg, zips, _ = _first_session(tmp_path, monkeypatch)
        (tmp_path / "b" / "latest.zip").write_bytes(zips[40])
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.bootstrap"):
            result, loaded = _resume(cfg, tmp_path)
        assert loaded["num_timesteps"] == 40
        # 50 and 60 are measured again on the weights that trained on from 40,
        # once each, and the gate counts only those: the pass the lost weights
        # scored at 60 does not combine with the resumed run's first pass (it
        # used to: promoted at 70, after no eval between 40 and 70).
        assert _timeline(result) == [
            (10, 0.5),
            (20, 0.5),
            (30, 0.5),
            (40, 0.5),
            (50, 0.95),
            (60, 0.5),
            (70, 0.95),
            (80, 0.95),
        ]
        assert _promoted_at(tmp_path) == 80
        rows = [json.loads(line) for line in (tmp_path / "b" / "eval_results.jsonl").read_text().splitlines()]
        assert [(r["timesteps"], r["win_rate"]) for r in rows] == _timeline(result)
        manifest = json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())
        (rollback,) = manifest["resume_rollbacks"]
        assert rollback.pop("at")
        assert rollback == {
            "stage": "b",
            "attempt": 0,
            "manifest_timesteps": 60,
            "checkpoint_timesteps": 40,
            "evals_dropped": 2,
        }
        assert "records step 60 of stage 'b', but its latest.zip holds step 40" in caplog.text

    def test_a_rollback_to_stage_start_measures_the_entry_eval_again(self, tmp_path, monkeypatch, caplog):
        """e2e-1: the stage's first eval falls in the block its starting checkpoint is in.

        The model steps 5 at a time against eval_freq 10, so the stage's entry
        eval runs at step 5, after stage_start.zip (and the attempt's first
        latest.zip) were saved at step 0. Rolled back to that zip, the resume
        marked block 0 done and the stage never had an entry eval again.
        """
        monkeypatch.setattr("reinforcetactics.rl.callbacks.evaluate_model", _fake_evaluate)
        cfg = _cfg(_stage("b"))
        envs = {"train_env_factory": lambda s, c: _Env(), "eval_env_factory": lambda s, c: _Env()}

        def first(vec_env, cfg_arg, output_dir):
            model = _ZipModel({"b": [[0.5] * 8]}, ["b"], zips={}, step=5)
            model.interrupt_at = ("b", 0, 6)  # killed at step 30, after the evals at 5, 10, 20 and 30
            return model

        with pytest.raises(KeyboardInterrupt):
            run_curriculum(cfg, tmp_path, model_factory=first, **envs)
        rows = [json.loads(line) for line in (tmp_path / "b" / "eval_results.jsonl").read_text().splitlines()]
        assert [r["timesteps"] for r in rows] == [5, 10, 20, 30]
        assert checkpoint_timesteps(tmp_path / "b" / "stage_start.zip") == 0
        shutil.copyfile(tmp_path / "b" / "stage_start.zip", tmp_path / "b" / "latest.zip")

        def loader(path, vec_env, cfg_arg, output_dir):
            model = _ZipModel({"b": [[0.95] * 8]}, ["b"], zips={}, step=5)
            model.num_timesteps = checkpoint_timesteps(path)
            return model

        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.bootstrap"):
            result = run_curriculum(
                cfg,
                tmp_path,
                model_factory=lambda *a: pytest.fail("resume must load"),
                model_loader=loader,
                resume=True,
                **envs,
            )
        assert "latest.zip holds step 0: resuming from the checkpoint without the 4 eval(s)" in caplog.text
        # Block 0's eval runs again, at the checkpoint's step, as a resume from
        # that checkpoint without a rollback replays it; then 10 and 20 promote.
        timeline = [ts for ts, _ in _timeline(result)]
        assert timeline == [0, 10, 20]
        rows = [json.loads(line) for line in (tmp_path / "b" / "eval_results.jsonl").read_text().splitlines()]
        assert [r["timesteps"] for r in rows] == timeline and _promoted_at(tmp_path) == 20

    def test_the_rollback_is_on_disk_before_training_resumes(self, tmp_path, monkeypatch):
        """A kill before the resumed session's first checkpoint does not leave the manifest ahead again."""
        cfg, zips, _ = _first_session(tmp_path, monkeypatch)
        (tmp_path / "b" / "latest.zip").write_bytes(zips[40])
        seen: dict[str, Any] = {}

        def loader(path, vec_env, cfg_arg, output_dir):
            seen["manifest"] = json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_curriculum(
                cfg,
                tmp_path,
                train_env_factory=lambda s, c: _Env(),
                eval_env_factory=lambda s, c: _Env(),
                model_factory=lambda *a: None,
                model_loader=loader,
                resume=True,
            )
        current = seen["manifest"]["current"]
        assert (current["latest_timesteps"], current["last_eval_block"], current["promotion_state"]) == (40, 4, None)
        assert len(seen["manifest"]["resume_rollbacks"]) == 1
        # Resumed again: level with the zip now, so no second rollback is recorded.
        result, loaded = _resume(cfg, tmp_path)
        assert loaded["num_timesteps"] == 40 and _promoted_at(tmp_path) == 80
        assert len(json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())["resume_rollbacks"]) == 1

    def test_manifest_behind_the_checkpoint(self, tmp_path, monkeypatch, caplog):
        """The manifest is from step 40, latest.zip from step 60 (the save landed, the manifest write did not)."""
        cfg, _, manifests = _first_session(tmp_path, monkeypatch)
        (tmp_path / bootstrap.MANIFEST_NAME).write_text(json.dumps(manifests[40]))
        with caplog.at_level(logging.WARNING, logger="reinforcetactics.rl.bootstrap"):
            result, loaded = _resume(cfg, tmp_path)
        # Training goes on from the zip's weights and step; the manifest's
        # gate state counts the rows up to 40, so those are what is kept, and
        # the zip's step is evaluated before the first step (its eval block
        # was not committed in that manifest).
        assert loaded["num_timesteps"] == 60
        timeline = _timeline(result)
        assert timeline[:4] == [(10, 0.5), (20, 0.5), (30, 0.5), (40, 0.5)]
        assert [ts for ts, _ in timeline[4:]] == [60, 70, 80, 90, 100]
        assert _promoted_at(tmp_path) == 100
        assert "resume_rollbacks" not in json.loads((tmp_path / bootstrap.MANIFEST_NAME).read_text())
        assert "latest.zip holds step" not in caplog.text


# ---------------------------------------------------------------------------
# policy_summary.json
# ---------------------------------------------------------------------------


class _Param:
    requires_grad = True

    def numel(self) -> int:
        return 10


class _Module:
    def parameters(self):
        return [_Param()]


class _Policy(_Module):
    features_extractor = _Module()
    mlp_extractor = _Module()
    action_net = _Module()
    value_net = _Module()


def test_policy_summary_is_written_atomically(tmp_path, monkeypatch):
    """A failed rewrite (a resumed run writes it again) leaves the previous file whole, not a torn one."""
    target = tmp_path / "policy_summary.json"
    target.write_text(json.dumps({"policy_class": "Earlier"}))
    real_open = Path.open

    class _DiskFull:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

        def write(self, text):
            self.fh.write(text[: len(text) // 2])
            raise OSError(28, "No space left on device")

    def open_(self, mode="r", *args, **kwargs):
        fh = real_open(self, mode, *args, **kwargs)
        if self.name.startswith("policy_summary.json") and "w" in mode:
            return _DiskFull(fh)
        return fh

    monkeypatch.setattr(Path, "open", open_)
    failures = bootstrap._MetadataFailures()
    model = type("Model", (), {"policy": _Policy()})()
    bootstrap._print_policy_summary(model, tmp_path, failures)
    monkeypatch.setattr(Path, "open", real_open)
    assert json.loads(target.read_text()) == {"policy_class": "Earlier"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["policy_summary.json"]
    assert failures.what == ["write policy_summary.json"]

    # And a write that works replaces it.
    bootstrap._print_policy_summary(model, tmp_path, failures)
    summary = json.loads(target.read_text())
    assert summary["policy_class"] == "_Policy" and summary["total_trainable_params"] == 10
