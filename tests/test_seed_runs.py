"""The seed launcher: reinforcetactics/experiments/seed_runs.py and scripts/train/run_seeds.py.

The scheduler tests run the real launcher with a stub in place of
train_bootstrap.py (``--train-script``): the stub records how it was called and
then completes, stalls, fails, is interrupted, or waits for a signal, as a
per-seed plan says. The Vertex tests replace the command runner and the GCS
reader; nothing touches the network.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from reinforcetactics.experiments import seed_runs as sr
from reinforcetactics.rl.config import TrainingConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = REPO_ROOT / "configs" / "ppo" / "bootstrap.yaml"
GROUP = "20260928_120000_t"


@pytest.fixture
def run_seeds(monkeypatch):
    monkeypatch.setattr(sys, "path", [*sys.path])
    spec = importlib.util.spec_from_file_location("run_seeds_under_test", REPO_ROOT / "scripts" / "train" / "run_seeds.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_config(path: Path, **eval_overrides) -> Path:
    data = {
        "seed": 0,
        "env": {"n_envs": 2, "use_subprocess": False, "action_space_type": "flat_discrete", "max_flat_actions": 64},
        "eval": {"eval_freq": 64, "n_eval_episodes": 4, **eval_overrides},
        "curriculum": {
            "stages": [
                {
                    "name": "s1",
                    "map_file": "maps/1v1/beginner.csv",
                    "opponent": "noop",
                    "promotion_win_rate": 0.0,
                    "patience": 1,
                    "max_timesteps": 128,
                }
            ]
        },
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Names and seeds
# ---------------------------------------------------------------------------


class TestNames:
    def test_group_and_run_names(self):
        group = sr.make_group_id("val-3", datetime(2026, 9, 28, 12, 0, 0))
        assert group == "20260928_120000_val-3"
        assert sr.parse_group_id(group) == ("20260928_120000", "val-3")
        assert sr.run_dir_name(group, 1042) == "20260928_120000_val-3_s1042"
        assert sr.parse_run_dir_name("20260928_120000_val-3_s1042") == (group, 1042)
        assert sr.parse_run_dir_name("20260601_172412") is None
        assert sr.vertex_job_name(group, 42) == "rt-val-3-20260928-120000-s42"
        assert sr.group_manifest_path("root", group) == Path("root/_groups") / group / "seed_group.json"

    @pytest.mark.parametrize("tag", ["", "Val", "-x", "a_b", "a" * 32, "a b"])
    def test_bad_tags(self, tag):
        with pytest.raises(ValueError, match="tag"):
            sr.make_group_id(tag)

    def test_bad_group_and_seed(self):
        with pytest.raises(ValueError, match="group"):
            sr.run_dir_name("val", 1)
        with pytest.raises(ValueError, match="seed"):
            sr.run_dir_name(GROUP, -1)

    def test_seeds(self):
        assert sr.parse_seeds(" 42, 1042 ,2042") == [42, 1042, 2042]
        assert sr.seeds_from_stride(42, 3) == [42, 1042, 2042]
        assert sr.seeds_from_stride(7, 2, stride=5) == [7, 12]
        for bad in ("42,42", "", "a,b", "-1"):
            with pytest.raises(ValueError):
                sr.parse_seeds(bad)
        with pytest.raises(ValueError):
            sr.seeds_from_stride(42, 0)
        with pytest.raises(ValueError):
            sr.seeds_from_stride(42, 2, stride=0)


class TestSeedCollisions:
    def test_the_defaults_match_the_config_dataclasses(self):
        cfg = TrainingConfig()
        assert sr._DEFAULTS == {
            "n_envs": cfg.env.n_envs,
            "n_eval_episodes": cfg.eval.n_eval_episodes,
            "eval_freq": cfg.eval.eval_freq,
            "seed_offset": cfg.eval.seed_offset,
            "max_retries": cfg.curriculum.max_retries,
            "max_timesteps": 1_000_000,
        }

    def test_consecutive_seeds_share_training_and_eval_streams(self):
        cfg = load_config(BOOTSTRAP)
        found = sr.seed_collisions([42, 43, 44], cfg)
        assert any("42 and 43: the training envs share 7 of 8" in f for f in found)
        assert any("42 and 43: the gate evals share 119 of 120" in f for f in found)
        assert any("42 and 44: the training envs share 6 of 8" in f for f in found)

    def test_between_n_envs_and_n_eval(self):
        found = sr.seed_collisions([42, 92], load_config(BOOTSTRAP))
        assert found == ["seeds 42 and 92: the gate evals share 70 of 120 episode seeds (difference 50 < gate seed range 120)"]

    def test_archived_config_keeps_paired_seat_seed_range(self):
        cfg = load_config(BOOTSTRAP).to_dict()
        del cfg["eval"]["pair_seat_seeds"]
        assert sr.seed_streams(cfg).n_eval == 60
        assert sr.seed_collisions([42, 112], cfg) == []

    def test_default_seeds_do_not_collide_with_bootstrap_yaml(self):
        cfg = load_config(BOOTSTRAP)
        assert sr.seed_collisions([42, 1042, 2042], cfg) == []
        assert sr.seed_collisions(sr.seeds_from_stride(cfg.seed, 3), cfg.to_dict()) == []

    def test_zero_seed_confirmation_is_above_another_runs_screening_games(self):
        cfg = load_config(BOOTSTRAP)
        cfg.seed = 0
        first_confirmation = min(batch.start for batch in sr.confirmation_seed_ranges(cfg).values())
        streams = sr.seed_streams(cfg)
        # The old reservation began at 2**32, precisely the screening base
        # for the other valid run seed 2**32 - 1_000_000.
        other_seed = 2**32 - streams.seed_offset
        assert sr.seed_collisions([0, other_seed], cfg) == []
        assert first_confirmation >= other_seed + streams.seed_offset + streams.n_eval
        assert first_confirmation >= (2**32 - 1) + streams.seed_offset + streams.n_eval

    def test_resampled_eval_sets_collide_on_the_1000_residue(self):
        cfg = load_config(BOOTSTRAP).to_dict()
        cfg["eval"]["resample_eval_seeds"] = True
        found = sr.seed_collisions([42, 1042], cfg)
        assert len(found) == 1 and "d mod 1000 = 0" in found[0]
        assert sr.seed_collisions([42, 542], cfg) == []  # 542 - 42 = 500: in [120, 880]
        assert sr.seed_collisions([42, 1172], cfg) == []  # residue 130: in [120, 880]
        assert sr.seed_collisions([42, 1112], cfg)  # residue 70 < 120

    def test_training_envs_meeting_another_seeds_eval_set(self):
        cfg = {"env": {"n_envs": 4}, "eval": {"n_eval_episodes": 10, "seed_offset": 1_000_000}}
        found = sr.seed_collisions([0, 1_000_005], cfg)
        assert found == ["seeds 0 and 1000005: the training envs of seed 1000005 reuse eval episode seeds of seed 0"]
        assert sr.seed_collisions([0], {"env": {"n_envs": 4}, "eval": {"seed_offset": 2}})


# ---------------------------------------------------------------------------
# Run states, CPUs, the child command
# ---------------------------------------------------------------------------


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class TestClassifyRun:
    # The run-dir states themselves (run_state.classify_run) are in tests/test_experiments_run_state.py.
    def test_states_after_an_exit_and_the_launcher_exit_code(self, tmp_path):
        assert sr.state_after_exit(tmp_path, 143) == sr.INTERRUPTED
        assert sr.state_after_exit(tmp_path, 1) == sr.FAILED
        assert sr.state_after_exit(tmp_path, 0) == sr.FAILED  # exit 0 without a finished record
        # A hard kill (kill -9, the OOM killer) or a hangup leaves a resumable run, not a failed one.
        assert sr.state_after_exit(tmp_path, 137) == sr.INTERRUPTED
        assert sr.state_after_exit(tmp_path, 129) == sr.INTERRUPTED
        assert sr.launcher_exit_code({1: sr.COMPLETED, 2: sr.COMPLETED}) == 0
        assert sr.launcher_exit_code({1: sr.COMPLETED, 2: sr.STALLED}) == 3
        assert sr.launcher_exit_code({1: sr.STALLED, 2: sr.FAILED}) == 1
        assert sr.launcher_exit_code({1: sr.STALLED, 2: sr.INTERRUPTED}, codes={2: 130}) == 130
        assert sr.launcher_exit_code({1: sr.STALLED, 2: sr.INTERRUPTED}, codes={2: 137}) == 143
        assert sr.launcher_exit_code({1: sr.COMPLETED, 2: sr.RUNNING}) == 1
        assert sr.launcher_exit_code({1: sr.COMPLETED}, signalled=signal.SIGTERM) == 143

    @pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "win32", reason="flock")
    def test_a_locked_run_dir_is_running_not_interrupted(self, tmp_path):
        import fcntl

        run = tmp_path / "run"
        _write(run / "resolved_config.yaml", "seed: 1\n")
        record = {"last_state": "running", "sessions": [{"pid": 1, "ended_at": None}]}
        assert sr.run_lock_held(run) is None  # no lock file: the record decides (pid 1 is not this run)
        assert sr.seed_state(run, record) == sr.INTERRUPTED
        # Another process (another open file description) holds the lock: the trainer is alive.
        fd = os.open(run / sr.RUN_LOCK, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert sr.run_lock_held(run) is True
            assert sr.seed_state(run, {"last_state": "interrupted"}) == sr.RUNNING
            assert sr.seed_state(run, {"last_state": "failed"}) == sr.RUNNING
            with pytest.raises(sr.RunLockedError, match="in use by another process"):
                sr.acquire_run_lock(run, attempts=2, wait=0.01)
        finally:
            os.close(fd)
        assert sr.run_lock_held(run) is False
        assert sr.seed_state(run, {"last_state": "interrupted"}) == sr.INTERRUPTED
        # This process takes it (and taking it again reuses the same lock); a finished run is never "running".
        held = sr.acquire_run_lock(run)
        assert held is not None and sr.acquire_run_lock(run) == held
        assert sr.lock_holder(run)["pid"] == os.getpid()
        _write(run / "run_status.json", json.dumps({"status": "curriculum_stalled"}))
        assert sr.seed_state(run, {}) == sr.STALLED
        sr.release_run_lock(run)
        assert sr.run_lock_held(run) is False

    @pytest.mark.skipif(not Path("/proc/self/cmdline").is_file(), reason="Linux procfs")
    @pytest.mark.parametrize("cmdline, expected", [(b"python\0--output-dir\0/tmp/run-7\0", True), (b"other-task\0", False)])
    def test_empty_cmdline_during_exec_is_rechecked(self, monkeypatch, cmdline, expected):
        reads = iter([b"", cmdline])
        monkeypatch.setattr(Path, "read_bytes", lambda path: next(reads))
        assert sr._pid_runs(os.getpid(), Path("/tmp/run-7")) is expected

    def test_a_live_unlocked_child_is_found_by_its_pid(self, tmp_path):
        """A trainer that takes no lock: the launcher's record, its pid alive and naming the run dir."""
        run = tmp_path / "20260928_120000_t_s7"
        _write(run / "resolved_config.yaml", "seed: 7\n")
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--output-dir", str(run)])
        try:
            session = {"pid": child.pid, "host": sr._hostname(), "ended_at": None}
            assert sr.seed_state(run, {"last_state": "running", "sessions": [session]}) == sr.RUNNING
            # Another host's pid, a session that ended, or a record not left running say nothing.
            assert sr.seed_state(run, {"last_state": "running", "sessions": [{**session, "host": "elsewhere"}]}) == (
                sr.INTERRUPTED
            )
            assert sr.seed_state(run, {"last_state": "running", "sessions": [{**session, "ended_at": "x"}]}) == (
                sr.INTERRUPTED
            )
            assert sr.seed_state(run, {"last_state": "interrupted", "sessions": [session]}) == sr.INTERRUPTED
            if Path("/proc").is_dir():  # a pid alive but running something else
                other = tmp_path / "20260928_120000_t_s8"
                _write(other / "resolved_config.yaml", "seed: 8\n")
                assert sr.seed_state(other, {"last_state": "running", "sessions": [session]}) == sr.INTERRUPTED
        finally:
            child.kill()
            child.wait()
        assert sr.seed_state(run, {"last_state": "running", "sessions": [session]}) == sr.INTERRUPTED

    def test_vertex_seed_states(self, tmp_path):
        run = tmp_path / "run"
        assert sr.seed_state(run, {"last_state": "submitted"}) == sr.SUBMITTED  # not fetched: not "pending"
        _write(run / "resolved_config.yaml", "seed: 1\n")
        assert sr.seed_state(run, {"last_state": "submitted"}) == sr.SUBMITTED  # a fetched copy of a live run
        _write(run / "run_status.json", json.dumps({"status": "completed_curriculum"}))
        _write(run / "final_model.zip")
        assert sr.seed_state(run, {"last_state": "submitted"}) == sr.COMPLETED

    def test_a_vertex_seed_finished_in_gcs_keeps_that_state_until_fetched(self, tmp_path):
        """A continuation found the run finished or stalled in GCS; the run dir here is missing or an old copy."""
        job = "projects/p/locations/us-central1/customJobs/101"
        missing = tmp_path / "missing"
        partial = tmp_path / "partial"
        _write(partial / "resolved_config.yaml", "seed: 1\n")  # fetched while it still ran
        for run in (missing, partial):
            for state in (sr.COMPLETED, sr.STALLED):
                assert sr.seed_state(run, {"last_state": state, "job_resource": job}) == state
        # A local record says nothing about a run dir that is gone: the run dir decides.
        assert sr.seed_state(missing, {"last_state": sr.COMPLETED}) == sr.PENDING
        assert sr.seed_state(partial, {"last_state": sr.STALLED}) == sr.INTERRUPTED
        # The fetched run dir, once finished, is the verdict.
        _write(partial / "run_status.json", json.dumps({"status": "curriculum_stalled"}))
        assert sr.seed_state(partial, {"last_state": sr.COMPLETED, "job_resource": job}) == sr.STALLED

    def test_a_run_in_gcs_is_classified_by_the_same_rule(self):
        """gcs_run_state feeds the bucket's run_status.json and final_model.zip to run_state.classify."""

        class NotFound(Exception):  # google.api_core.exceptions.NotFound carries the HTTP code
            code = 404

        class Forbidden(Exception):
            code = 403

        class Blob:
            def __init__(self, objects, name):
                self.objects, self.name = objects, name

            def download_as_text(self):
                if self.objects.get("forbidden"):
                    raise Forbidden("403 GET: caller does not have storage.objects.get access")
                if self.name not in self.objects:
                    raise NotFound(f"404 GET: no such object: {self.name}")
                return self.objects[self.name]

            def exists(self):
                if self.objects.get("fail_exists"):
                    raise RuntimeError("503")
                return self.name in self.objects

        class Client:
            def __init__(self, objects):
                self.objects = objects

            def bucket(self, name):
                assert name == "b"
                return self

            def blob(self, name):
                return Blob(self.objects, name)

        def state(**objects):
            return sr.gcs_run_state("gs://b/runs", "g_s1", client=Client(objects))

        status, model = "runs/g_s1/run_status.json", "runs/g_s1/final_model.zip"
        assert state(**{status: json.dumps({"status": "curriculum_stalled"})}) == sr.STALLED
        assert state(**{status: json.dumps({"status": "completed_curriculum"}), model: "zip"}) == sr.COMPLETED
        # Without its final model a completed run is not finished (a resume rebuilds it), as for a local run dir.
        assert state(**{status: json.dumps({"status": "completed_curriculum"})}) is None
        assert state() is None and state(**{status: "{torn"}) is None and state(**{status: "[]"}) is None
        assert state(**{status: json.dumps({"status": "failed_oom"})}) is None
        # A bucket that could not be read is not "not finished": that answer got a finished seed resubmitted
        # (any exception, a 403 from an expired login included, used to read as None).
        with pytest.raises(sr.GcsStateError, match="run_status.json .*storage.objects.get"):
            state(forbidden="1")
        with pytest.raises(sr.GcsStateError, match="final_model.zip .*503"):
            state(**{status: json.dumps({"status": "completed_curriculum"}), model: "zip", "fail_exists": "1"})

    def test_failed_job_exit_status(self):
        message = (
            "The replica workerpool0-0 exited with a non-zero status of 143. To find out more about why your job "
            "exited please check the logs: https://console.cloud.google.com/logs/viewer?project=1"
        )
        assert sr.job_exit_status(message) == 143
        assert sr.job_exit_status("Job exceeded the timeout") is None
        fake = SimpleNamespace(returncode=0, stdout=f"JOB_STATE_FAILED\t{message}\n", stderr="")
        job = "projects/p/locations/r/customJobs/1"
        assert sr.describe_job(job, runner=lambda *a, **k: fake) == sr.JobDescription("JOB_STATE_FAILED", message)

    def test_an_unknown_job_state_says_why(self):
        """gcloud's stderr used to be dropped, so an expired login read as "in an unknown state"."""
        job = "projects/p/locations/r/customJobs/1"
        stderr = "ERROR: (gcloud.ai.custom-jobs.describe) You do not currently have an active account selected.\n"
        failed = SimpleNamespace(returncode=1, stdout="", stderr=stderr + "Please run:\n\n  $ gcloud auth login\n")
        described = sr.describe_job(job, runner=lambda *a, **k: failed)
        assert described.state is None and described.problem == stderr.strip()
        other = SimpleNamespace(returncode=1, stdout="", stderr="Traceback ...\nsomething else broke\n")
        assert sr.describe_job(job, runner=lambda *a, **k: other).problem == "something else broke"
        silent = SimpleNamespace(returncode=1, stdout="", stderr="")
        assert sr.describe_job(job, runner=lambda *a, **k: silent) == sr.JobDescription(None, problem="gcloud exited 1")
        empty = SimpleNamespace(returncode=0, stdout="\n", stderr="")
        assert sr.describe_job(job, runner=lambda *a, **k: empty).problem == "gcloud printed no state"

        def no_gcloud(*args, **kwargs):
            raise FileNotFoundError(2, "No such file or directory", "gcloud")

        described = sr.describe_job(job, runner=no_gcloud)
        assert described.state is None and "gcloud could not be run" in described.problem


class TestCpus:
    def test_split(self):
        assert sr.split_cpus(range(10), 3) == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
        assert sr.split_cpus([3, 1, 2, 0], 2) == [[0, 1], [2, 3]]
        with pytest.raises(ValueError):
            sr.split_cpus([0, 1], 3)
        assert sr.parse_cpu_sets("0-9, 10-19,20") == [list(range(10)), list(range(10, 20)), [20]]
        with pytest.raises(ValueError):
            sr.parse_cpu_sets("3-1")
        assert sr.format_cpu_set([4, 5, 6]) == "4-6" and sr.format_cpu_set([1, 3]) == "1,3"

    def test_needed_and_warnings(self):
        cfg = load_config(BOOTSTRAP)
        # bootstrap.yaml runs its 8 eval envs in worker processes
        assert (cfg.eval.n_eval_envs, cfg.eval.eval_use_subprocess) == (8, True)
        assert sr.cpus_needed(cfg) == cfg.env.n_envs + 9
        data = cfg.to_dict()
        data["eval"].update(eval_use_subprocess=False)
        assert sr.cpus_needed(data) == cfg.env.n_envs + 1
        warnings = sr.cpu_warnings([list(range(17)), list(range(17, 25))], cfg)
        assert len(warnings) == 1 and warnings[0].startswith("CPU set 1 (8 CPU(s))")


class TestChildCommand:
    def test_command_and_env(self):
        cmd = sr.build_child_command(
            "c.yaml", 42, "runs/g_s42", "cuda", ["--strict", "--build-bc"], torch_threads=10, python="py"
        )
        assert cmd == [
            "py",
            str(REPO_ROOT / sr.TRAIN_SCRIPT),
            "--config",
            "c.yaml",
            "--seed",
            "42",
            "--output-dir",
            "runs/g_s42",
            "--resume-if-exists",
            "--device",
            "cuda",
            "--strict",
            "--build-bc",
            "--bc-seed",
            "42",
            "--torch-threads",
            "10",
        ]
        env = sr.build_child_env([0, 1], "1", base={"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0,1"})
        assert env == {
            "PATH": "/bin",
            "CUDA_VISIBLE_DEVICES": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "SDL_VIDEODRIVER": "dummy",
            "MPLBACKEND": "Agg",
        }
        assert sr.build_child_env(None, "", base={})["CUDA_VISIBLE_DEVICES"] == ""
        assert "CUDA_VISIBLE_DEVICES" not in sr.build_child_env(None, None, base={})

    @pytest.mark.parametrize(
        "args",
        [
            ["--config", "x"],
            ["--output-dir=d"],
            ["--resume", "d"],
            ["--resume-if-exists"],
            ["--seed", "1"],
            ["--set", "seed=1"],
            ["--set=seed=1"],
            ["--bc-seed", "3"],
        ],
    )
    def test_reserved_passthrough(self, args):
        with pytest.raises(ValueError):
            sr.build_child_command("c.yaml", 1, "d", None, ["--strict", *args])
        sr.check_passthrough(["--set", "eval.n_eval_episodes=4", "--set=env.max_steps=10", "--strict"])


class TestManifest:
    def test_round_trip_digest_and_mismatches(self, tmp_path):
        cfg = load_config(BOOTSTRAP)
        digest = sr.config_digest(cfg)
        # A pre-bridge seed group stored the digest without optional per-stage
        # gate settings. Loading its YAML must still find that exact group.
        legacy = cfg.to_dict()
        for stage in legacy["curriculum"]["stages"]:
            for field in ("eval_opponent", "eval_opponent_kwargs", "eval_seat_aggregate"):
                stage.pop(field, None)
        assert sr.config_digest(legacy) == digest
        legacy["curriculum"]["stages"][0]["eval_opponent"] = "difficulty_advanced"
        assert sr.config_digest(legacy) != digest
        other_seed = cfg.to_dict()
        other_seed["seed"], other_seed["ppo"]["device"] = 7, "cuda"
        assert sr.config_digest(other_seed) == digest
        changed = cfg.to_dict()
        changed["eval"]["n_eval_episodes"] = 5
        assert sr.config_digest(changed) != digest
        manifest = sr.new_group_manifest(
            group=GROUP,
            root="r",
            backend="local",
            config="c.yaml",
            digest=digest,
            seeds=[42, 1042],
            train_args=["--strict"],
            git={"commit": "a" * 40, "short": "a" * 7, "dirty": False},
        )
        path = tmp_path / "g" / "seed_group.json"
        sr.write_group(path, manifest)
        assert sr.read_group(path) == manifest and not list(path.parent.glob("*.partial"))
        assert manifest["runs"]["1042"]["run_dir"] == f"{GROUP}_s1042" and manifest["tag"] == "t"
        assert sr.manifest_mismatches(manifest, digest=digest, seeds=[42, 1042], train_args=["--strict"]) == []
        problems = sr.manifest_mismatches(manifest, digest="0" * 64, seeds=[42], train_args=[])
        assert len(problems) == 3

    def test_the_digest_scheme_is_recorded_and_an_older_one_is_not_compared(self):
        """A digest over the whole config dump (scheme 1, unrecorded) cannot be recomputed by code with another schema."""
        made = {"group": GROUP, "root": "r", "backend": "local", "config": "c.yaml", "seeds": [42], "train_args": []}
        manifest = sr.new_group_manifest(digest="a" * 64, **made)
        assert manifest["config_digest_scheme"] == sr.CONFIG_DIGEST_SCHEME == sr.digest_scheme(manifest) == 2
        assert sr.manifest_mismatches(manifest, digest="b" * 64, seeds=[42], train_args=[]) == [
            "config digest bbbbbbbbbbbb != the group's aaaaaaaaaaaa"
        ]
        # Written before the scheme was recorded: not refused on the digest; seeds and args are compared as ever.
        legacy = {k: v for k, v in manifest.items() if k != "config_digest_scheme"}
        assert sr.digest_scheme(legacy) == 1 and sr.digest_scheme({"config_digest_scheme": None}) == 1
        assert sr.manifest_mismatches(legacy, digest="b" * 64, seeds=[42], train_args=[]) == []
        assert len(sr.manifest_mismatches(legacy, digest="b" * 64, seeds=[7], train_args=["--strict"])) == 2
        # Written by a later tool: its digest means something this one does not compute.
        newer = {**manifest, "config_digest_scheme": sr.CONFIG_DIGEST_SCHEME + 1}
        assert sr.manifest_mismatches(newer, digest="a" * 64, seeds=[42], train_args=[]) == [
            "the group's config digest has scheme 3; this tool computes scheme 2"
        ]

    def test_the_launchers_digest_ignores_what_the_curriculum_runner_does_not_read(self, run_seeds):
        """It covered every section, so a default changed in another trainer's section changed every group's digest."""
        from reinforcetactics.rl.config import apply_overrides

        cfg = load_config(BOOTSTRAP)
        digest = sr.config_digest(run_seeds._consumed(cfg))
        unread = {"feudal.reward_scale": 0.5, "self_play.pool_size": 3, "alphazero.c_puct": 2.0, "logging.log_dir": "x"}
        assert sr.config_digest(run_seeds._consumed(apply_overrides(cfg, unread))) == digest
        assert sr.config_digest(run_seeds._consumed(apply_overrides(cfg, {"seed": 7, "ppo.device": "cuda"}))) == digest
        for read in ({"ppo.gamma": 0.9}, {"eval.n_eval_episodes": 5}, {"env.max_steps": 100}, {"curriculum.max_retries": 0}):
            assert sr.config_digest(run_seeds._consumed(apply_overrides(cfg, read))) != digest

    def test_a_manifest_that_cannot_be_read_says_which_file(self, tmp_path):
        """A torn manifest raised json.JSONDecodeError ('Expecting value: line 1 ...'), which names no file."""
        path = tmp_path / "seed_group.json"
        with pytest.raises(FileNotFoundError, match="seed_group.json"):
            sr.read_group(path)
        for text, why in (('{"group": "g", "ru', "is not valid JSON"), ("[]", "holds a list"), ("{}", "is not a seed_group")):
            path.write_text(text)
            with pytest.raises(ValueError, match=why) as raised:
                sr.read_group(path)
            assert str(raised.value).startswith(str(path))
        path.write_text(json.dumps({"group": "g", "runs": {}, "version": sr.MANIFEST_VERSION + 1}))
        with pytest.raises(ValueError, match="this tool reads version"):
            sr.read_group(path)


class TestStatus:
    def test_the_resumes_column_marks_a_seed_whose_resume_rolled_back(self, run_seeds, tmp_path, capsys):
        """It showed the resume count alone, so a seed that rolled back read as an ordinary resumed one."""
        from tests.helpers.run_dirs import eval_row, stage, write_run

        root = tmp_path / "root"
        made = {"group": GROUP, "root": str(root), "backend": "local", "config": "c.yaml", "train_args": []}
        sr.write_group(sr.group_manifest_path(root, GROUP), sr.new_group_manifest(digest="a" * 64, seeds=[42, 1042], **made))
        rollback = {"stage": "B", "attempt": 0, "manifest_timesteps": 400, "checkpoint_timesteps": 300, "evals_dropped": 1}
        for seed, rollbacks in ((42, None), (1042, [rollback])):
            a = stage("A", [eval_row(100, 9, 1, 0), eval_row(200, 9, 1, 0)], promoted=True, start=0, end=200)
            b = stage("B", [eval_row(300, 2, 0, 8)], promoted=None)
            name = sr.run_dir_name(GROUP, seed)
            write_run(root, name, [a, b], seed=seed, status="interrupted", resume_count=2, resume_rollbacks=rollbacks)
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0
        rows = {
            line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line.split()[:1] in (["42"], ["1042"])
        }
        assert "2 (1 rolled back)" in rows["1042"] and "rolled back" not in rows["42"]


# ---------------------------------------------------------------------------
# The local scheduler, with a stub train_bootstrap.py
# ---------------------------------------------------------------------------

STUB = r"""
import json, os, signal, sys, time
from pathlib import Path

args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1] if name in args else None

seed = int(opt("--seed"))
out = Path(opt("--output-dir"))
calls = out.parent / f"calls_{seed}.jsonl"
record = {
    "argv": args, "cwd": os.getcwd(), "omp": os.environ.get("OMP_NUM_THREADS"),
    "cuda": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
}
with calls.open("a") as fh:
    fh.write(json.dumps(record) + "\n")
n = len(calls.read_text().splitlines())
plan = json.loads(Path(os.environ["STUB_PLAN"]).read_text())[str(seed)]
action = plan[min(n, len(plan)) - 1]
out.mkdir(parents=True, exist_ok=True)
print(f"stub seed {seed} call {n}: {action}", flush=True)
if action != "fail":
    (out / "resolved_config.yaml").write_text(f"seed: {seed}\n")
if action == "complete":
    (out / "run_status.json").write_text(json.dumps({"status": "completed_curriculum"}))
    (out / "final_model.zip").write_bytes(b"zip")
    sys.exit(0)
if action == "stall":
    (out / "run_status.json").write_text(json.dumps({"status": "curriculum_stalled", "stalled_stage": "s1"}))
    sys.exit(3)
if action == "fail":
    sys.exit(1)
if action == "interrupt":
    sys.exit(143)
def on_signal(signum, frame):
    (out / "got_signal").write_text(str(signum))
    sys.exit(128 + signum)
if action == "wait":
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
else:  # "ignore": only SIGKILL ends it
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
(out / "waiting").write_text("1")
time.sleep(120)
sys.exit(1)
"""


@pytest.fixture
def stub(tmp_path, monkeypatch):
    script = tmp_path / "stub_train.py"
    script.write_text(STUB)
    plan_path = tmp_path / "plan.json"
    monkeypatch.setenv("STUB_PLAN", str(plan_path))

    def set_plan(plan: dict[int, list[str]]) -> None:
        plan_path.write_text(json.dumps({str(k): v for k, v in plan.items()}))

    return script, set_plan


def _calls(root: Path, seed: int) -> list[dict]:
    path = root / f"calls_{seed}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class TestLocalScheduler:
    def test_parallel_sessions_exit_codes_and_reruns(self, run_seeds, stub, tmp_path, capsys):
        script, set_plan = stub
        config = _tiny_config(tmp_path / "tiny.yaml")
        root = tmp_path / "root"
        set_plan({0: ["complete"], 1000: ["stall"], 2000: ["fail", "interrupt", "complete"]})
        base = ["--config", str(config), "--group", GROUP, "--root", str(root), "--train-script", str(script)]
        argv = [
            *base,
            "--seeds",
            "0,1000,2000",
            "--parallel",
            "2",
            "--no-pin",
            "--device",
            "cpu",
            "--",
            "--strict",
            "--skip-videos",
        ]
        assert run_seeds.main(argv) == 1  # seed 2000 failed

        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert manifest["seeds"] == [0, 1000, 2000] and manifest["train_args"] == ["--strict", "--skip-videos"]
        states = {s: manifest["runs"][str(s)]["last_state"] for s in (0, 1000, 2000)}
        assert states == {0: "completed", 1000: "stalled", 2000: "failed"}
        for seed, code in ((0, 0), (1000, 3), (2000, 1)):
            (session,) = manifest["runs"][str(seed)]["sessions"]
            assert session["exit_code"] == code and session["started_at"] and session["ended_at"] and session["pid"]
            assert session["cpu_set"] is None and session["gpu"] == ""
            log = Path(session["log"])
            assert log.parent == root / f"{GROUP}_s{seed}" / "logs" and log.name.startswith("train.")
            assert f"stub seed {seed} call 1" in log.read_text()
        (call,) = _calls(root, 0)
        assert call["argv"][:6] == [
            "--config",
            str(config.resolve()),
            "--seed",
            "0",
            "--output-dir",
            str((root / f"{GROUP}_s0").resolve()),
        ]
        assert call["argv"][6:] == ["--resume-if-exists", "--device", "cpu", "--strict", "--skip-videos"]
        assert call["cwd"] == str(sr.REPO_ROOT) and call["omp"] == "1" and call["cuda"] == ""

        # Re-run: finished seeds are left alone, the failed one is not retried.
        assert run_seeds.main(base) == 1
        assert [len(_calls(root, s)) for s in (0, 1000, 2000)] == [1, 1, 1]
        assert "--retry-failed" in capsys.readouterr().out
        # --retry-failed: the seed is interrupted this time (exit 143).
        assert run_seeds.main([*base, "--retry-failed"]) == 143
        assert sr.read_group(sr.group_manifest_path(root, GROUP))["runs"]["2000"]["last_state"] == "interrupted"
        # An interrupted seed is relaunched without asking; now every seed is done.
        assert run_seeds.main(base) == 3
        assert [len(_calls(root, s)) for s in (0, 1000, 2000)] == [1, 1, 3]
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert [s["exit_code"] for s in manifest["runs"]["2000"]["sessions"]] == [1, 143, 0]

        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0
        out = capsys.readouterr().out
        assert "completed" in out and "stalled" in out and "last exit" in out

    def test_without_device_or_gpus_the_config_decides_the_device(self, run_seeds, stub, tmp_path, monkeypatch, capsys):
        """No --device is passed on (it would override the config's ppo.device), and the GPUs are not hidden."""
        script, set_plan = stub
        set_plan({0: ["complete"]})
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        root = tmp_path / "root"
        base = ["--config", str(_tiny_config(tmp_path / "tiny.yaml")), "--seeds", "0", "--tag", "dev", "--root", str(root)]
        argv = [*base, "--train-script", str(script), "--", "--strict"]
        assert run_seeds.main([*argv[:-2], "--dry-run", *argv[-2:]]) == 0
        (line,) = [ln for ln in capsys.readouterr().out.splitlines() if "would run" in ln]
        assert "--device" not in line and line.endswith("--resume-if-exists --strict")
        assert run_seeds.main(argv) == 0
        (call,) = _calls(root, 0)
        assert call["argv"][6:] == ["--resume-if-exists", "--strict"] and call["cuda"] == "<unset>"
        (group_dir,) = (root / sr.GROUPS_DIR).iterdir()
        assert sr.read_group(group_dir / sr.GROUP_MANIFEST)["launch"]["device"] is None
        # --gpus still implies cuda.
        assert run_seeds.main([*base, "--new-group", "--gpus", "0", "--dry-run"]) == 0
        assert "--resume-if-exists --device cuda" in capsys.readouterr().out

    @pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU pinning is Linux-only")
    def test_pinned_slots_and_torch_threads(self, run_seeds, stub, tmp_path):
        script, set_plan = stub
        cpu = sr.available_cpus()[0]
        set_plan({0: ["complete"], 1000: ["complete"]})
        root = tmp_path / "root"
        argv = [
            "--config",
            str(_tiny_config(tmp_path / "tiny.yaml")),
            "--seeds",
            "0,1000",
            "--tag",
            "pin",
            "--root",
            str(root),
            "--train-script",
            str(script),
            "--parallel",
            "2",
            "--cpu-sets",
            f"{cpu},{cpu}",
            "--gpus",
            "3",
        ]
        assert run_seeds.main(argv) == 0
        for seed in (0, 1000):
            (call,) = _calls(root, seed)
            assert call["affinity"] == [cpu] and call["cuda"] == "3"
            assert call["argv"][-2:] == ["--torch-threads", "1"] and "cuda" in call["argv"]

    def test_relaunch_refusals(self, run_seeds, stub, tmp_path, capsys):
        script, set_plan = stub
        set_plan({0: ["complete"], 1000: ["complete"]})
        config = _tiny_config(tmp_path / "tiny.yaml")
        root = tmp_path / "root"
        base = ["--group", GROUP, "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main(["--config", str(config), "--seeds", "0,1000", *base]) == 0
        changed = _tiny_config(tmp_path / "changed.yaml", n_eval_episodes=6)
        assert run_seeds.main(["--config", str(changed), *base]) == 2
        assert "config digest" in capsys.readouterr().err
        assert run_seeds.main([*base, "--seeds", "0"]) == 2
        assert run_seeds.main([*base, "--", "--strict"]) == 2
        assert run_seeds.main(["--config", str(changed), *base, "--force"]) == 0
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert manifest["history"][0]["event"] == "forced relaunch" and manifest["config"] == str(changed)
        # Usage errors.
        assert run_seeds.main(["--config", str(config), "--seeds", "0"]) == 2  # no tag
        assert run_seeds.main(["--config", str(config), "--tag", "x", "--seeds", "0,1"]) == 2  # overlapping seeds
        assert "share random streams" in capsys.readouterr().err
        assert run_seeds.main(["--config", str(config), "--tag", "x", "--seeds", "0", "--", "--seed", "3"]) == 2
        assert run_seeds.main(["--config", str(config), "--tag", "x", "--seeds", "0", "--dry-run"]) == 0

    @pytest.mark.parametrize(
        "extra", [["--set", "foo"], ["--set=foo"], ["--set"], ["--set", "ppo.nosuch=1"], ["--set", "ppo.gamma=[1"]]
    )
    def test_a_set_item_every_trainer_would_refuse_is_a_usage_error(self, run_seeds, stub, tmp_path, capsys, extra):
        """An item without '=' was skipped here, so the launch went ahead and every seed's trainer then failed on it.

        A value that is not YAML ended in a traceback (review r4rb-3).
        """
        script, _ = stub
        config = _tiny_config(tmp_path / "tiny.yaml")
        root = tmp_path / "root"
        launch = ["--config", str(config), "--seeds", "0", "--tag", "x", "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main([*launch, "--", *extra]) == 2
        (line,) = capsys.readouterr().err.strip().splitlines()
        assert any(
            text in line
            for text in ("--set expects KEY=VALUE", "Unknown config key: 'ppo.nosuch'", "--set: a value is not YAML")
        )
        assert not root.exists() and _calls(root, 0) == []
        assert run_seeds.main([*launch, "--dry-run", "--", "--set", "ppo.gamma=0.9"]) == 0

    def test_a_config_that_does_not_load_with_the_set_values_is_worded_as_the_trainer_words_it(
        self, run_seeds, stub, tmp_path, capsys
    ):
        """One formatter for config errors (cli_config.config_error_message): the KeyError's quotes were left in."""
        script, _ = stub
        config = _tiny_config(tmp_path / "tiny.yaml")
        launch = ["--config", str(config), "--seeds", "0", "--tag", "x", "--root", str(tmp_path / "root")]
        assert run_seeds.main([*launch, "--train-script", str(script), "--", "--set", "env.nope=1"]) == 2
        (line,) = capsys.readouterr().err.strip().splitlines()
        assert line.startswith(
            f"run_seeds.py: cannot load {config} with the given --set values: Unknown config key: 'env.nope'"
        )

    @pytest.mark.parametrize("label", TrainingConfig.TURN_SHAPING_IGNORED_BY)
    def test_a_new_group_is_judged_for_what_its_seeds_train_whatever_the_label(self, run_seeds, stub, tmp_path, capsys, label):
        """Each seed's train_bootstrap.py trains MaskablePPO, and refuses unpaired shaping settings whatever the label.

        So no group starts with them, as none starts with them unlabelled. A group that an earlier
        version started that way still continues: each seed's trainer resumes its run with a note.
        """
        script, set_plan = stub
        config = _tiny_config(tmp_path / "tiny.yaml")
        config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()), "algorithm": label}), encoding="utf-8")
        root = tmp_path / "root"
        unpaired = ["--set", "env.per_turn_potential=true"]
        launch = ["--config", str(config), "--seeds", "0", "--tag", "x", "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main([*launch, "--", *unpaired]) == 2
        (line,) = capsys.readouterr().err.strip().splitlines()
        assert line.startswith(f"run_seeds.py: cannot load {config} with the given --set values: ")
        assert "must be set together" in line
        assert not root.exists() and _calls(root, 0) == []

        from reinforcetactics.rl.config import apply_overrides

        effective = apply_overrides(load_config(config), {"env.per_turn_potential": True})
        made = {"group": GROUP, "root": root, "backend": "local", "config": str(config), "git": {}, "launch": {}}
        digest = sr.config_digest(run_seeds._consumed(effective))
        sr.write_group(
            sr.group_manifest_path(root, GROUP), sr.new_group_manifest(digest=digest, seeds=[0], train_args=unpaired, **made)
        )
        set_plan({0: ["complete"]})
        assert run_seeds.main(["--group", GROUP, "--root", str(root), "--train-script", str(script)]) == 0
        (call,) = _calls(root, 0)
        assert call["argv"][-2:] == unpaired

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
    @pytest.mark.parametrize(
        "sent, action, expected_child, expected_launcher",
        [("SIGTERM", "wait", 143, 143), ("SIGTERM", "ignore", 137, 143), ("SIGHUP", "wait", 143, 129)],
    )
    def test_sigterm_is_forwarded_and_the_launcher_exits_143(
        self, stub, tmp_path, sent, action, expected_child, expected_launcher
    ):
        """SIGTERM reaches the child; a hangup (the SSH session went away) reaches it as SIGTERM, so it checkpoints."""
        script, set_plan = stub
        set_plan({0: [action]})
        root = tmp_path / "root"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train" / "run_seeds.py"),
            "--config",
            str(_tiny_config(tmp_path / "t.yaml")),
            "--seeds",
            "0",
            "--group",
            GROUP,
            "--root",
            str(root),
            "--train-script",
            str(script),
            "--kill-timeout",
            "2",
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        waiting = root / f"{GROUP}_s0" / "waiting"
        try:
            deadline = time.monotonic() + 120
            while not waiting.exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    proc.kill()
                    pytest.fail(f"the child never started:\n{proc.communicate()[0]}")
                time.sleep(0.05)
            proc.send_signal(getattr(signal, sent))
            output = proc.communicate(timeout=60)[0]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert proc.returncode == expected_launcher, output
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        (session,) = manifest["runs"]["0"]["sessions"]
        assert session["exit_code"] == expected_child and session["host"]
        # Handled (143) or killed after the timeout (137): either way the run resumes.
        assert manifest["runs"]["0"]["last_state"] == "interrupted"
        if action == "wait":
            assert (root / f"{GROUP}_s0" / "got_signal").read_text() == str(int(signal.SIGTERM))

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
    def test_a_launcher_under_nohup_trains_on_through_a_hangup(self, stub, tmp_path):
        """nohup leaves SIGHUP ignored; the launcher keeps it so, and only a real stop (SIGTERM) stops the group."""
        script, set_plan = stub
        set_plan({0: ["wait"]})
        root = tmp_path / "root"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train" / "run_seeds.py"),
            "--config",
            str(_tiny_config(tmp_path / "t.yaml")),
            "--seeds",
            "0",
            "--group",
            GROUP,
            "--root",
            str(root),
            "--train-script",
            str(script),
            "--kill-timeout",
            "2",
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),  # what nohup does
        )
        run_dir = root / f"{GROUP}_s0"
        try:
            deadline = time.monotonic() + 120
            while not (run_dir / "waiting").exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    proc.kill()
                    pytest.fail(f"the child never started:\n{proc.communicate()[0]}")
                time.sleep(0.05)
            proc.send_signal(signal.SIGHUP)
            time.sleep(1.5)  # several of the launcher's 0.2 s polls
            assert proc.poll() is None and not (run_dir / "got_signal").exists()
            manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
            assert manifest["runs"]["0"]["sessions"][-1]["exit_code"] is None
            proc.send_signal(signal.SIGTERM)
            output = proc.communicate(timeout=60)[0]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert proc.returncode == 143, output
        assert (run_dir / "got_signal").read_text() == str(int(signal.SIGTERM))
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        (session,) = manifest["runs"]["0"]["sessions"]
        assert session["exit_code"] == 143 and manifest["runs"]["0"]["last_state"] == "interrupted"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
    def test_children_of_a_killed_launcher_are_running_not_relaunched(self, run_seeds, stub, tmp_path, capsys):
        """SIGKILL the launcher of a --parallel group: its children train on; status and a relaunch see them."""
        script, set_plan = stub
        set_plan({0: ["wait"], 1000: ["wait"]})
        root = tmp_path / "root"
        config = _tiny_config(tmp_path / "t.yaml")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train" / "run_seeds.py"),
            "--config",
            str(config),
            "--seeds",
            "0,1000",
            "--group",
            GROUP,
            "--root",
            str(root),
            "--train-script",
            str(script),
            "--parallel",
            "2",
            "--no-pin",
        ]
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pids: list[int] = []

        def recorded_running() -> list[int] | None:
            """The children's pids once the launcher's group file records both as running, else None."""
            try:
                runs = sr.read_group(sr.group_manifest_path(root, GROUP))["runs"]
            except (OSError, ValueError):
                return None
            found = []
            for seed in (0, 1000):
                record = runs.get(str(seed)) or {}
                sessions = record.get("sessions") or []
                if record.get("last_state") != sr.RUNNING or not sessions or not sessions[-1].get("pid"):
                    return None
                found.append(int(sessions[-1]["pid"]))
            return found

        try:
            # Wait for the children to be up *and* for the launcher to have
            # recorded them: the stub takes no run lock, so the group file is
            # what tells a later launcher they run. A child can be up before
            # its record lands (the launcher preempted under load); killing
            # the launcher then made the relaunch below start that seed again.
            deadline = time.monotonic() + 120
            while True:
                if all((root / f"{GROUP}_s{s}" / "waiting").exists() for s in (0, 1000)):
                    recorded = recorded_running()
                    if recorded is not None:
                        pids = recorded
                        break
                assert proc.poll() is None and time.monotonic() < deadline, "the children never started and were recorded"
                time.sleep(0.05)
            # While that launcher lives it holds the group: a second one is refused, not let loose on its queue.
            relaunch = ["--group", GROUP, "--root", str(root), "--train-script", str(script)]
            assert run_seeds.main(relaunch) == 2
            assert "is being launched by another run_seeds.py" in capsys.readouterr().err
            proc.kill()
            proc.wait()
            # Its lock died with it (the children did not inherit it): the group can be continued.
            assert run_seeds.main(relaunch) == 1  # both seeds still run under their own locks: nothing to start
            capsys.readouterr()
            manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
            pids = [manifest["runs"][str(s)]["sessions"][-1]["pid"] for s in (0, 1000)]
            for pid in pids:
                os.kill(pid, 0)  # still alive, with nobody recording them
            assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0
            out = capsys.readouterr().out
            assert out.count("running") == 2 and "interrupted" not in out
            assert run_seeds.main(["--group", GROUP, "--root", str(root), "--train-script", str(script), "--dry-run"]) == 0
            out = capsys.readouterr().out
            assert "would run" not in out and "nothing to run" in out and "still running" in out
        finally:
            if proc.poll() is None:
                proc.kill()
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

    def test_continuing_reuses_the_scheduling_and_a_relaunch_without_group_is_refused(self, run_seeds, stub, tmp_path, capsys):
        script, set_plan = stub
        set_plan({0: ["interrupt", "complete"], 1000: ["complete"]})
        config = _tiny_config(tmp_path / "tiny.yaml")
        root = tmp_path / "root"
        launch = [
            "--config",
            str(config),
            "--seeds",
            "0,1000",
            "--tag",
            "val",
            "--root",
            str(root),
            "--train-script",
            str(script),
            "--parallel",
            "2",
            "--no-pin",
            "--device",
            "cpu",
            "--",
            "--strict",
        ]
        assert run_seeds.main(launch) == 143  # seed 0 interrupted
        (group_dir,) = (root / sr.GROUPS_DIR).iterdir()
        group = group_dir.name
        manifest = sr.read_group(group_dir / sr.GROUP_MANIFEST)
        assert manifest["launch"] == {
            "parallel": 2,
            "cpu_sets": None,
            "no_pin": True,
            "gpus": None,
            "device": "cpu",
            "tee": None,
        }
        capsys.readouterr()
        # The runbook's old advice, re-running the identical launch command, would start over in a new group.
        assert run_seeds.main(launch) == 2
        err = capsys.readouterr().err
        assert f"--group {group}" in err and f"unfinished group {group}: s0 interrupted" in err
        assert len(list((root / sr.GROUPS_DIR).iterdir())) == 1
        assert run_seeds.main([*launch[:-2], "--new-group", "--dry-run", *launch[-2:]]) == 0
        # --group alone continues with the group's config, seeds, args and scheduling.
        assert run_seeds.main(["--group", group, "--root", str(root), "--train-script", str(script)]) == 0
        out = capsys.readouterr().out
        assert "--parallel 2" in out and "the group's scheduling: --parallel 2 --no-pin --device cpu" in out
        calls = _calls(root, 0)
        assert len(calls) == 2 and calls[-1]["argv"][6:] == ["--resume-if-exists", "--device", "cpu", "--strict"]
        # A finished group does not block a new one; --new-group starts one beside an unfinished one.
        set_plan({0: ["complete"], 1000: ["complete"]})
        assert run_seeds.main([*launch[:-2], "--dry-run"]) == 0
        assert run_seeds.main(["--group", group, "--root", str(root), "--parallel", "1"]) == 0
        manifest = sr.read_group(group_dir / sr.GROUP_MANIFEST)
        assert manifest["launch"]["parallel"] == 1
        assert manifest["history"][-1]["event"] == "scheduling changed"
        assert manifest["history"][-1]["changes"] == {"parallel": [2, 1]}


# ---------------------------------------------------------------------------
# One launcher per group; a child that cannot be started
# ---------------------------------------------------------------------------

_HOLD_GROUP_LOCK = """
import sys, time
from pathlib import Path
from reinforcetactics.experiments import seed_runs as sr

sr.acquire_group_lock(sys.argv[1], sys.argv[2])
Path(sys.argv[3]).write_text("held")
time.sleep(120)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
class TestAGroupTheBaseCommitLaunched:
    """tests/data/base_8d9b90e_group: a group commit 8d9b90e launched and SIGINT stopped (tests/test_cross_version_records.py).

    Its manifest holds a digest of that commit's whole config dump and no
    scheme. Seed 5 was interrupted; seed 1005 had not started.
    """

    FIXTURE = REPO_ROOT / "tests" / "data" / "base_8d9b90e_group"
    GROUP = "20261219_082537_val"

    @pytest.fixture
    def base_group(self, tmp_path, monkeypatch):
        root = tmp_path / "root"
        path = sr.group_manifest_path(root, self.GROUP)
        path.parent.mkdir(parents=True)
        path.write_bytes((self.FIXTURE / "seed_group.json").read_bytes())
        run = root / f"{self.GROUP}_s5"
        run.mkdir()
        (run / "resolved_config.yaml").write_bytes((self.FIXTURE / "resolved_config.yaml").read_bytes())
        monkeypatch.chdir(REPO_ROOT)  # the manifest names its config as the launch did, relative to the checkout
        return root, path

    def test_it_continues_with_the_command_its_launcher_printed(self, run_seeds, stub, base_group, capsys):
        """cfgrun-1: "config digest ... != the group's ..." and exit 2; with --force, every child refused its run dir."""
        script, set_plan = stub
        root, path = base_group
        before = sr.read_group(path)
        assert "config_digest_scheme" not in before
        set_plan({5: ["complete"], 1005: ["complete"]})
        # "continue with: run_seeds.py --group <id> --root <root>  (same settings)"
        argv = ["--group", self.GROUP, "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main([*argv, "--dry-run"]) == 0
        assert sr.read_group(path) == before
        capsys.readouterr()
        assert run_seeds.main(argv) == 0
        err = capsys.readouterr().err
        assert f"group {self.GROUP} was started before config digests were versioned" in err
        assert "compared with seed 5's resolved_config.yaml instead" in err and "differs from the group" not in err
        for seed in (5, 1005):
            (call,) = _calls(root, seed)
            assert call["argv"] == [
                "--config",
                str(self.FIXTURE / "source.yaml"),
                "--seed",
                str(seed),
                "--output-dir",
                str(root / f"{self.GROUP}_s{seed}"),
                "--resume-if-exists",
                "--device",
                "cpu",
                "--skip-plots",
                "--skip-videos",
                "--no-gcs",
            ]
        manifest = sr.read_group(path)
        assert {s: manifest["runs"][s]["last_state"] for s in ("5", "1005")} == {"5": "completed", "1005": "completed"}
        # The digest is re-recorded in the current scheme, so the next continuation is checked on it.
        assert manifest["config_digest_scheme"] == sr.CONFIG_DIGEST_SCHEME
        assert manifest["config_digest"] == sr.config_digest(run_seeds._consumed(load_config(self.FIXTURE / "source.yaml")))
        (event,) = manifest["history"]
        assert event["event"] == "config digest re-recorded" and event["previous_digest"] == before["config_digest"]

    def _changed_config(self, tmp_path, **sections) -> Path:
        data = yaml.safe_load((self.FIXTURE / "source.yaml").read_text(encoding="utf-8"))
        for name, values in sections.items():
            data[name] = {**data.get(name, {}), **values}
        changed = tmp_path / "changed.yaml"
        changed.write_text(yaml.safe_dump(data), encoding="utf-8")
        return changed

    def test_a_changed_config_is_refused_on_what_a_started_seed_recorded(self, run_seeds, stub, base_group, tmp_path, capsys):
        """No digest to compare: without this, seed 1005 (no run dir yet) would start on the changed config."""
        script, _ = stub
        root, path = base_group
        before = path.read_bytes()
        argv = ["--group", self.GROUP, "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main([*argv, "--config", str(self._changed_config(tmp_path, ppo={"gamma": 0.9}))]) == 2
        err = capsys.readouterr().err
        assert "differs from the group: the config differs from seed 5's resolved_config.yaml at ppo.gamma" in err
        assert path.read_bytes() == before and _calls(root, 5) == [] and _calls(root, 1005) == []
        # What the curriculum runner does not read is not a difference (dry runs: nothing is recorded).
        unread = self._changed_config(tmp_path, feudal={"manager_horizon": 3}, self_play={"pool_size": 3})
        assert run_seeds.main([*argv, "--config", str(unread), "--dry-run"]) == 0
        # No seed has a record here (a Vertex group that was not fetched): the launch is taken as the group's.
        (root / f"{self.GROUP}_s5" / "resolved_config.yaml").unlink()
        capsys.readouterr()
        assert run_seeds.main([*argv, "--config", str(self._changed_config(tmp_path, ppo={"gamma": 0.9})), "--dry-run"]) == 0
        assert "no seed has a resolved_config.yaml here to compare" in capsys.readouterr().err

    def test_it_continues_from_any_working_directory(self, run_seeds, stub, base_group, tmp_path, monkeypatch, capsys):
        """Review r4rbv-m1: the record was compared in the launcher's directory, where the configs' map paths do not resolve.

        The children run in the repository root, so the comparison does too.
        A group launched with an absolute --config records it that way.
        """
        script, _ = stub
        root, path = base_group
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["config"] = str(self.FIXTURE / "source.yaml")
        path.write_text(json.dumps(manifest), encoding="utf-8")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert run_seeds.main(["--group", self.GROUP, "--root", str(root), "--train-script", str(script), "--dry-run"]) == 0
        err = capsys.readouterr().err
        assert "compared with seed 5's resolved_config.yaml instead" in err and "cannot be compared" not in err

    def test_a_record_that_cannot_be_read_refuses_the_launch(self, run_seeds, stub, base_group, tmp_path, capsys):
        """Review records-verify-m1: a cut-short record was taken for no record at all.

        The launch was then accepted on a changed setting the runner reads,
        with a note that no seed had a record, and the changed config's
        digest was recorded as the group's.
        """
        script, set_plan = stub
        root, path = base_group
        record = root / f"{self.GROUP}_s5" / "resolved_config.yaml"
        record.write_bytes(record.read_bytes()[:1500])
        before = path.read_bytes()
        argv = ["--group", self.GROUP, "--root", str(root), "--train-script", str(script)]
        changed = str(self._changed_config(tmp_path, ppo={"learning_rate": 0.0005}))
        assert run_seeds.main([*argv, "--config", changed]) == 2
        err = capsys.readouterr().err
        assert (
            "differs from the group: seed 5's resolved_config.yaml cannot be compared with this launch's config: "
            "ScannerError: while scanning a simple key" in err
        )
        assert "no seed has a resolved_config.yaml" not in err
        assert path.read_bytes() == before and _calls(root, 5) == [] and _calls(root, 1005) == []
        # The group's own config is not compared either: refused the same way.
        assert run_seeds.main([*argv, "--dry-run"]) == 2
        # --force continues, as a forced relaunch that names the reason, not a digest re-recorded after a check.
        set_plan({5: ["complete"], 1005: ["complete"]})
        assert run_seeds.main([*argv, "--config", changed, "--force"]) == 0
        manifest = sr.read_group(path)
        (event,) = manifest["history"]
        assert event["event"] == "forced relaunch" and "cannot be compared" in event["differences"][0]
        assert manifest["config"] == changed and manifest["config_digest_scheme"] == sr.CONFIG_DIGEST_SCHEME

    def test_once_re_recorded_a_changed_config_is_refused_again(self, run_seeds, stub, base_group, tmp_path, capsys):
        script, set_plan = stub
        root, _ = base_group
        set_plan({5: ["interrupt"], 1005: ["interrupt"]})
        argv = ["--group", self.GROUP, "--root", str(root), "--train-script", str(script)]
        assert run_seeds.main(argv) == 143
        capsys.readouterr()
        assert run_seeds.main([*argv, "--config", str(self._changed_config(tmp_path, ppo={"gamma": 0.9})), "--dry-run"]) == 2
        assert "differs from the group: config digest" in capsys.readouterr().err
        # A change the runner does not read is not a different config.
        unread = self._changed_config(tmp_path, feudal={"manager_horizon": 3})
        assert run_seeds.main([*argv, "--config", str(unread), "--dry-run"]) == 0

    def test_the_launch_command_run_again_still_finds_it(self, run_seeds, stub, base_group, capsys):
        """Its config cannot be compared, and passing it over would start its seeds from step 0 in a new group."""
        script, _ = stub
        root, _ = base_group
        launch = ["--config", str(self.FIXTURE / "source.yaml"), "--seeds", "5,1005", "--tag", "val", "--root", str(root)]
        assert run_seeds.main([*launch, "--train-script", str(script), "--dry-run"]) == 2
        err = capsys.readouterr().err
        assert f"unfinished group {self.GROUP}: s5 interrupted, s1005 pending (started before config digests" in err
        assert f"--group {self.GROUP}" in err
        assert run_seeds.main([*launch, "--train-script", str(script), "--new-group", "--dry-run"]) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
class TestGroupLock:
    @pytest.fixture
    def other_launcher(self, tmp_path):
        """Another process holding the group's launcher lock under ``root``; returns ``(root, stop)``."""
        root = tmp_path / "root"
        held = tmp_path / "held"
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        proc = subprocess.Popen([sys.executable, "-c", _HOLD_GROUP_LOCK, str(root), GROUP, str(held)], env=env)
        deadline = time.monotonic() + 60
        while not held.exists():
            assert proc.poll() is None and time.monotonic() < deadline, "the lock holder never started"
            time.sleep(0.02)

        def stop() -> None:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        yield root, stop
        stop()

    def test_the_lock_is_exclusive_between_processes_and_ends_with_its_holder(self, other_launcher):
        root, stop = other_launcher
        with pytest.raises(sr.GroupLockedError, match=rf"group {GROUP} is being launched by another run_seeds.py \(pid \d+"):
            sr.acquire_group_lock(root, GROUP, attempts=1)
        stop()  # killed: no stale lock is left behind
        try:
            fd = sr.acquire_group_lock(root, GROUP, attempts=1)
            assert fd is not None and sr.acquire_group_lock(root, GROUP) == fd  # the same process may ask again
        finally:
            sr.release_group_lock(root, GROUP)
        assert str(sr.group_dir(root, GROUP).resolve() / sr.GROUP_LOCK) not in sr._HELD_LOCKS

    def test_a_second_launcher_on_the_group_is_refused(self, run_seeds, stub, other_launcher, tmp_path, capsys):
        """It used to start the seeds the first launcher had queued behind --parallel and overwrite its manifest."""
        script, set_plan = stub
        set_plan({0: ["complete"], 1000: ["complete"]})
        root, stop = other_launcher
        config = _tiny_config(tmp_path / "tiny.yaml")
        argv = ["--config", str(config), "--seeds", "0,1000", "--group", GROUP, "--root", str(root)]
        argv += ["--train-script", str(script)]
        assert run_seeds.main(argv) == 2
        assert "is being launched by another run_seeds.py" in capsys.readouterr().err
        assert _calls(root, 0) == [] and _calls(root, 1000) == []
        assert not sr.group_manifest_path(root, GROUP).exists()  # nothing of the other launcher's was overwritten
        # Looking is always allowed.
        assert run_seeds.main([*argv, "--dry-run"]) == 0
        assert capsys.readouterr().out.count("would run") == 2
        # Once that launcher is gone the group can be launched, and the lock is given back on return:
        # the next launch in this process gets it again.
        stop()
        assert run_seeds.main(argv) == 0
        assert run_seeds.main(argv[4:]) == 0
        assert [len(_calls(root, s)) for s in (0, 1000)] == [1, 1]

    def test_a_vertex_relaunch_takes_the_lock_too(self, run_seeds, other_launcher, monkeypatch, capsys):
        root, _ = other_launcher
        fake = _FakeGcloud()
        monkeypatch.setattr(run_seeds, "RUNNER", fake)
        monkeypatch.setenv("BUCKET", "bkt")
        monkeypatch.setenv("TAG", "abc1234")
        monkeypatch.delenv("IMAGE_URI", raising=False)
        argv = ["--backend", "vertex", "--config", str(BOOTSTRAP), "--seeds", "42", "--group", GROUP, "--root", str(root)]
        assert run_seeds.main(argv) == 2 and fake.submissions() == []
        assert "is being launched by another run_seeds.py" in capsys.readouterr().err


class TestRecordSession:
    def test_only_the_seeds_own_record_is_written(self, tmp_path):
        """A launcher's hours-old copy of the manifest must not undo what was recorded for the other seeds."""
        path = sr.group_manifest_path(tmp_path, GROUP)
        mine = sr.new_group_manifest(
            group=GROUP,
            root=tmp_path,
            backend="local",
            config="c.yaml",
            digest="0" * 64,
            seeds=[0, 1000],
            train_args=[],
            git={},
            launch={},
        )
        sr.write_group(path, mine)
        # Another process records seed 1000 and a history entry after this launcher read the file.
        theirs = sr.read_group(path)
        theirs["runs"]["1000"]["sessions"].append({"pid": 7, "started_at": "t0", "exit_code": 143})
        theirs["runs"]["1000"]["last_state"] = "interrupted"
        theirs["history"].append({"event": "theirs"})
        sr.write_group(path, theirs)

        session = {"pid": 11, "started_at": "t1", "ended_at": None, "exit_code": None}
        record = sr.record_session(path, mine, 0, session, sr.RUNNING)
        assert record["sessions"] == [session] and record["last_state"] == "running"
        session.update(ended_at="t2", exit_code=0)
        sr.record_session(path, mine, 0, session, sr.COMPLETED)

        on_disk = sr.read_group(path)
        assert on_disk["runs"]["0"]["sessions"] == [session] and on_disk["runs"]["0"]["last_state"] == "completed"
        assert on_disk["runs"]["1000"]["sessions"] == [{"pid": 7, "started_at": "t0", "exit_code": 143}]
        assert on_disk["runs"]["1000"]["last_state"] == "interrupted" and on_disk["history"] == [{"event": "theirs"}]
        # The launcher's copy took the other seed's record: its final table reads the same as the file.
        assert mine["runs"]["1000"]["last_state"] == "interrupted"
        # An unreadable file is rewritten from the launcher's copy.
        path.write_text("{torn")
        sr.record_session(path, mine, 0, session, sr.COMPLETED)
        assert sr.read_group(path)["runs"]["1000"]["last_state"] == "interrupted"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
class TestChildThatCannotStart:
    def _spec(self, tmp_path, seed, cmd, **kwargs):
        return sr.ChildSpec(seed=seed, run_dir=tmp_path / f"s{seed}", cmd=cmd, env=dict(os.environ), cwd=tmp_path, **kwargs)

    def test_it_is_a_failed_session_and_the_other_seeds_run(self, tmp_path):
        """Popen raising used to end run_local with a traceback and leave the seeds already running unrecorded."""
        events: list[tuple[str, int, int | None]] = []

        def make_spec(seed: int, slot: int) -> sr.ChildSpec:
            if seed == 1000:
                return self._spec(tmp_path, seed, [str(tmp_path / "no-such-interpreter"), "x.py"])
            return self._spec(tmp_path, seed, [sys.executable, "-c", "import time; time.sleep(0.3)"])

        result = sr.run_local(
            [0, 1000, 2000],
            make_spec,
            parallel=2,
            tee=False,
            handle_signals=False,
            poll_interval=0.02,
            on_start=lambda spec, session: events.append(("start", spec.seed, session["pid"])),
            on_exit=lambda spec, session: events.append(("exit", spec.seed, session["exit_code"])),
        )
        assert result.exit_codes == {0: 0, 1000: 1, 2000: 0}
        # The failed start is a session of its own, started and ended, with the reason; its slot went to seed 2000.
        assert ("start", 1000, None) in events and ("exit", 1000, 1) in events
        assert events.index(("exit", 1000, 1)) < [e[:2] for e in events].index(("start", 2000))
        (log,) = (tmp_path / "s1000" / "logs").glob("train.*")
        assert "could not start: FileNotFoundError" in log.read_text()

    @pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU pinning is Linux-only")
    def test_a_cpu_set_the_machine_lacks(self, run_seeds, stub, tmp_path, capsys):
        script, set_plan = stub
        set_plan({0: ["complete"], 1000: ["complete"]})
        cpu = sr.available_cpus()[0]
        absent = max(sr.available_cpus()) + 4096
        root = tmp_path / "root"
        config = str(_tiny_config(tmp_path / "tiny.yaml"))
        argv = ["--config", config, "--seeds", "0,1000", "--group", GROUP, "--root", str(root)]
        argv += ["--train-script", str(script), "--parallel", "2"]
        # Explicit sets were not checked: seed 0 started, seed 1000's pinning failed inside Popen, the launcher died.
        assert run_seeds.main([*argv, "--cpu-sets", f"{cpu},{absent}-{absent + 1}"]) == 2
        err = capsys.readouterr().err
        assert f"--cpu-sets set 1 ({absent}-{absent + 1}) names no CPU this process may use" in err
        assert _calls(root, 0) == [] and not sr.group_manifest_path(root, GROUP).exists()
        # A set that is partly here still pins (the kernel leaves the absent CPUs out), with a warning.
        assert run_seeds.main([*argv, "--cpu-sets", f"{cpu},{cpu}-{absent}", "--dry-run"]) == 0
        assert "name CPUs this process may not use" in capsys.readouterr().err

        # The scheduler itself survives a pin that fails (a CPU taken offline between the check and the start).
        def make_spec(seed: int, slot: int) -> sr.ChildSpec:
            return self._spec(tmp_path, seed, [sys.executable, "-c", "pass"], cpu_set=[absent] if seed == 0 else [cpu])

        sessions: dict[int, dict] = {}
        result = sr.run_local(
            [0, 1000],
            make_spec,
            tee=False,
            handle_signals=False,
            poll_interval=0.02,
            on_exit=lambda spec, session: sessions.__setitem__(spec.seed, dict(session)),
        )
        assert result.exit_codes == {0: 1, 1000: 0}
        assert "SubprocessError" in sessions[0]["error"] and sessions[0]["ended_at"] and "error" not in sessions[1000]

    def test_the_launcher_records_the_seed_as_failed(self, run_seeds, stub, tmp_path, monkeypatch, capsys):
        script, set_plan = stub
        set_plan({0: ["complete"]})
        root = tmp_path / "root"
        argv = ["--config", str(_tiny_config(tmp_path / "tiny.yaml")), "--seeds", "0,1000", "--group", GROUP]
        argv += ["--root", str(root), "--train-script", str(script)]
        real = sr.build_child_command

        def build(config, seed, *args, **kwargs):
            cmd = real(config, seed, *args, **kwargs)
            return [str(tmp_path / "no-such-interpreter"), *cmd[1:]] if seed == 1000 else cmd

        monkeypatch.setattr(sr, "build_child_command", build)
        assert run_seeds.main(argv) == 1
        out = capsys.readouterr().out
        assert "seed 1000 could not be started (FileNotFoundError" in out and "started seed 1000" not in out
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert manifest["runs"]["0"]["last_state"] == "completed"
        assert manifest["runs"]["1000"]["last_state"] == "failed"
        (session,) = manifest["runs"]["1000"]["sessions"]
        assert session["exit_code"] == 1 and session["pid"] is None and session["ended_at"]
        assert session["error"].startswith("FileNotFoundError")

    def test_a_crash_in_the_scheduler_stops_the_children_first(self, tmp_path):
        """Any other exception: the running children are stopped and recorded before it propagates."""
        exits: list[tuple[int, int]] = []

        def make_spec(seed: int, slot: int) -> sr.ChildSpec:
            child = (
                "import signal, sys, time, pathlib\n"
                f"signal.signal(signal.SIGTERM, lambda *a: (pathlib.Path({str(tmp_path / f'terminated_{seed}')!r})"
                ".write_text('1'), sys.exit(143)))\n"
                f"pathlib.Path({str(tmp_path / f'ready_{seed}')!r}).write_text('1')\n"
                "time.sleep(120)\n"
            )
            return self._spec(tmp_path, seed, [sys.executable, "-c", child])

        def on_start(spec: sr.ChildSpec, session: dict) -> None:
            if spec.seed == 1000:
                # Crash only once *both* children handle SIGTERM. Both used to
                # write one shared ready file, so seed 0's could release this
                # before seed 1000's child had its handler; a SIGTERM then
                # found the disposition it inherited, which is SIG_IGN in a
                # pytest worker after an in-process train_bootstrap.main()
                # (its finally ignores SIGTERM): the child slept on until the
                # SIGKILL at kill_timeout, recorded as 137.
                deadline = time.monotonic() + 120
                while not all((tmp_path / f"ready_{s}").exists() for s in (0, 1000)):
                    assert time.monotonic() < deadline, "the children never got ready"
                    time.sleep(0.02)
                raise OSError(28, "No space left on device")  # the group file cannot be written

        with pytest.raises(OSError, match="No space left"):
            sr.run_local(
                [0, 1000],
                make_spec,
                parallel=2,
                tee=False,
                handle_signals=False,
                poll_interval=0.02,
                kill_timeout=30,
                on_start=on_start,
                on_exit=lambda spec, session: exits.append((spec.seed, session["exit_code"])),
            )
        # Both children checkpointed (their handlers ran) and were recorded.
        assert all((tmp_path / f"terminated_{s}").exists() for s in (0, 1000))
        assert sorted(exits) == [(0, 143), (1000, 143)]


# ---------------------------------------------------------------------------
# Vertex: one job per seed through submit_vertex_job.sh
# ---------------------------------------------------------------------------


class _FakeGcloud:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.state = "JOB_STATE_RUNNING"
        self.message = ""  # the job's error.message
        self.describe_error: str | None = None  # gcloud's stderr when describe fails
        self.next_id = 100

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), kwargs))
        if cmd[:4] == ["gcloud", "ai", "custom-jobs", "describe"]:
            if self.describe_error:
                return SimpleNamespace(returncode=1, stdout="", stderr=f"{self.describe_error}\nPlease run:\n")
            fields = "\t".join(v for v in (self.state, self.message) if v) if "error.message" in cmd[5] else self.state
            return SimpleNamespace(returncode=0, stdout=f"{fields}\n", stderr="")
        self.next_id += 1
        out = f"Job config: ...\nJOB_RESOURCE=projects/p/locations/us-central1/customJobs/{self.next_id}\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    def submissions(self):
        return [(cmd, kw) for cmd, kw in self.calls if cmd[0] == "bash"]


class TestVertex:
    @pytest.fixture
    def vertex(self, run_seeds, monkeypatch, tmp_path):
        fake = _FakeGcloud()
        gcs: dict[str, object] = {"state": None}

        def gcs_state(uri, run):
            if isinstance(gcs["state"], Exception):
                raise gcs["state"]
            return gcs["state"]

        monkeypatch.setattr(run_seeds, "RUNNER", fake)
        monkeypatch.setattr(run_seeds, "GCS_STATE", gcs_state)
        monkeypatch.setenv("BUCKET", "gs://bkt/")
        monkeypatch.setenv("TAG", "abc1234")
        monkeypatch.delenv("IMAGE_URI", raising=False)
        root = tmp_path / "root"
        argv = [
            "--backend",
            "vertex",
            "--config",
            str(BOOTSTRAP),
            "--seeds",
            "42,1042",
            "--group",
            GROUP,
            "--root",
            str(root),
            "--",
            "--strict",
            "--skip-videos",
        ]
        return fake, gcs, root, argv

    def test_dry_run_changes_nothing(self, run_seeds, vertex, capsys):
        fake, _, root, argv = vertex
        assert run_seeds.main([*argv[:-3], "--dry-run", *argv[-3:]]) == 0
        assert fake.calls == [] and not root.exists()
        out = capsys.readouterr().out
        assert f"JOB_NAME=rt-t-20260928-120000-s42 OUTPUT_URI=gs://bkt/jobs/{GROUP}" in out
        # Vertex keeps its cuda default, and the plan says that it overrides the config.
        assert "device: cuda (the Vertex default" in out and "--device cuda" in out

    def test_submission_spec_and_no_double_submit(self, run_seeds, vertex, capsys):
        fake, gcs, root, argv = vertex
        assert run_seeds.main(argv) == 0
        subs = fake.submissions()
        assert len(subs) == 2
        cmd, kw = subs[0]
        run = f"{GROUP}_s42"
        assert cmd == [
            "bash",
            "scripts/cloud/submit_vertex_job.sh",
            "python3",
            "scripts/train/train_bootstrap.py",
            "--config",
            "configs/ppo/bootstrap.yaml",
            "--seed",
            "42",
            "--output-dir",
            f"benchmarks/bootstrap/{run}",
            "--resume-if-exists",
            "--device",
            "cuda",
            "--strict",
            "--skip-videos",
        ]
        env = kw["env"]
        assert env["JOB_NAME"] == "rt-t-20260928-120000-s42"
        assert env["OUTPUT_URI"] == f"gs://bkt/jobs/{GROUP}"
        assert env["RESTORE_DIRS"] == f"benchmarks/bootstrap/{run}={run}"
        assert env["BUCKET"] == "bkt" and env["TAG"] == "abc1234" and kw["cwd"] == str(sr.REPO_ROOT)
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert manifest["runs"]["42"]["job_resource"] == "projects/p/locations/us-central1/customJobs/101"
        assert manifest["vertex"]["output_uri"] == f"gs://bkt/jobs/{GROUP}" and manifest["backend"] == "vertex"

        # Running jobs are never resubmitted.
        fake.calls.clear()
        assert run_seeds.main(argv) == 0
        assert fake.submissions() == []
        describe = [c for c, _ in fake.calls]
        assert describe[0][:5] == [
            "gcloud",
            "ai",
            "custom-jobs",
            "describe",
            "projects/p/locations/us-central1/customJobs/101",
        ]
        assert "--region=us-central1" in describe[0]

        # A finished job whose run completed stays; one that was interrupted mid-run (preempted: SIGTERM,
        # exit 143) is resubmitted with the same spec.
        fake.state = "JOB_STATE_FAILED"
        gcs["state"] = "completed"
        assert run_seeds.main(argv) == 0 and fake.submissions() == []
        # ... unless the job said that its output did not all reach the bucket (the wrapper's exit 74).
        fake.message = "The replica workerpool0-0 exited with a non-zero status of 74. To find out more ..."
        capsys.readouterr()
        assert run_seeds.main(argv) == 1 and fake.submissions() == []
        assert f"s42: completed, but the job could not store all of its output (exit 74): gs://bkt/jobs/{GROUP}/{run} is" in (
            capsys.readouterr().out
        )
        gcs["state"] = None
        fake.message = "The replica workerpool0-0 exited with a non-zero status of 143. To find out more ..."
        assert run_seeds.main(argv) == 0
        assert [c for c, _ in fake.submissions()] == [cmd, subs[1][0]]
        # One that failed (exit 1, or no exit status: a timeout) would fail again: --retry-failed, as locally.
        fake.calls.clear()
        fake.message = "The replica workerpool0-0 exited with a non-zero status of 1. To find out more ..."
        assert run_seeds.main(argv) == 1 and fake.submissions() == []
        assert sr.read_group(sr.group_manifest_path(root, GROUP))["runs"]["42"]["last_state"] == "failed"
        assert run_seeds.main([*argv[:-3], "--retry-failed", *argv[-3:]]) == 0 and len(fake.submissions()) == 2
        # Without google-cloud-storage, only --only-seeds resubmits. The relaunch that could not tell
        # whether the ended jobs' runs finished exits 1 (it was 0: a wrapper script read it as "all is well").
        fake.calls.clear()
        gcs["state"] = ImportError("no google-cloud-storage")
        assert run_seeds.main(argv) == 1 and fake.submissions() == []
        assert run_seeds.main([*argv[:-3], "--only-seeds", "1042", *argv[-3:]]) == 0
        assert [c[7] for c, _ in fake.submissions()] == ["1042"]

    def test_a_state_that_cannot_be_learned_is_reported_and_exits_1(self, run_seeds, vertex, capsys):
        """An expired gcloud login, or a bucket that cannot be read: nothing is resubmitted, and that is not exit 0."""
        fake, gcs, root, argv = vertex
        assert run_seeds.main(argv) == 0
        fake.calls.clear()
        capsys.readouterr()
        login = "ERROR: (gcloud.ai.custom-jobs.describe) You do not currently have an active account selected."
        fake.describe_error = login
        assert run_seeds.main(argv) == 1 and fake.submissions() == []
        out = capsys.readouterr().out
        assert out.count(f"({login}); not resubmitting") == 2 and "cannot tell the state of job" in out
        # status --jobs: the table shows "?" and the reason follows it.
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root), "--jobs"]) == 1
        out = capsys.readouterr().out
        assert f"s42: cannot tell the state of job projects/p/locations/us-central1/customJobs/101 ({login})" in out
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0  # gcloud was not asked

        # The jobs ended, and the bucket cannot be read (it used to count as "not finished": resubmitted).
        fake.describe_error = None
        fake.state, fake.message = "JOB_STATE_SUCCEEDED", ""
        gcs["state"] = sr.GcsStateError("cannot read gs://bkt/jobs/g/run_status.json (Forbidden: 403)")
        capsys.readouterr()
        assert run_seeds.main(argv) == 1 and fake.submissions() == []
        assert "job JOB_STATE_SUCCEEDED; cannot read gs://bkt/jobs/g/run_status.json" in capsys.readouterr().out

    def test_continuing_keeps_the_bucket_image_and_machine(self, run_seeds, vertex, monkeypatch, capsys):
        fake, _, root, argv = vertex
        monkeypatch.setenv("MACHINE_TYPE", "n1-standard-16")
        monkeypatch.setenv("ACCELERATOR_TYPE", "NVIDIA_TESLA_T4")
        monkeypatch.setenv("TAG", sr.git_info()["short"] or "abc1234")
        assert run_seeds.main(argv) == 0
        first = fake.submissions()[0][1]["env"]
        assert first["MACHINE_TYPE"] == "n1-standard-16" and first["ACCELERATOR_TYPE"] == "NVIDIA_TESLA_T4"
        head = sr.git_info()["commit"]
        if head:  # the tag names this checkout's commit: the job records it
            assert first["RT_GIT_COMMIT"] == head
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        session = manifest["runs"]["42"]["sessions"][0]
        assert session["image"] == f"TAG={first['TAG']}" and session["machine"]["MACHINE_TYPE"] == "n1-standard-16"
        assert manifest["vertex"]["machine"] == {"MACHINE_TYPE": "n1-standard-16", "ACCELERATOR_TYPE": "NVIDIA_TESLA_T4"}

        # --group alone, in a fresh shell (no BUCKET / TAG / MACHINE_TYPE): the group's settings.
        for key in ("BUCKET", "TAG", "MACHINE_TYPE", "ACCELERATOR_TYPE"):
            monkeypatch.delenv(key)
        fake.state, fake.message = "JOB_STATE_CANCELLED", ""
        fake.calls.clear()
        assert run_seeds.main(["--group", GROUP, "--root", str(root)]) == 0
        env = fake.submissions()[0][1]["env"]
        assert env["BUCKET"] == "bkt" and env["TAG"] == first["TAG"] and env["MACHINE_TYPE"] == "n1-standard-16"

        # Another bucket or image is refused (a new bucket restores nothing: every seed would start over).
        fake.calls.clear()
        monkeypatch.setenv("BUCKET", "other-bucket")
        assert run_seeds.main(argv) == 2 and fake.submissions() == []
        assert "bucket other-bucket != the group's bkt" in capsys.readouterr().err
        monkeypatch.setenv("BUCKET", "bkt")
        monkeypatch.setenv("TAG", "def5678")
        assert run_seeds.main(argv) == 2 and fake.submissions() == []
        assert run_seeds.main([*argv[:-3], "--force", *argv[-3:]]) == 0
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert manifest["history"][-1]["event"] == "forced Vertex change"
        assert manifest["vertex"]["image_uri"] == "TAG=def5678"

    def test_status_of_submitted_and_fetched_seeds(self, run_seeds, vertex, capsys):
        fake, _, root, argv = vertex
        assert run_seeds.main(argv) == 0
        capsys.readouterr()
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root), "--jobs"]) == 0
        out = capsys.readouterr().out
        assert out.count("submitted") == 2 and "pending" not in out and "JOB_STATE_RUNNING" in out
        # A fetched finished run (final_model.zip is fetched by default) reads as completed.
        run = root / f"{GROUP}_s42"
        _write(run / "resolved_config.yaml", "seed: 42\n")
        _write(run / "run_status.json", json.dumps({"status": "completed_curriculum"}))
        _write(run / "final_model.zip")
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0
        out = capsys.readouterr().out
        assert "completed" in out and out.count("submitted") == 1
        assert not re.search(run_seeds.FETCH_EXCLUDE, "final_model.zip")
        assert not re.search(run_seeds.FETCH_EXCLUDE, "bc_warmstart.zip")
        assert re.search(run_seeds.FETCH_EXCLUDE, "starter_simple/final_model.zip")
        assert re.search(run_seeds.FETCH_EXCLUDE, "starter_simple/best_model.zip")
        assert re.search(run_seeds.FETCH_EXCLUDE, "starter_simple/latest.zip")

    def test_seeds_found_finished_in_gcs_are_finished_before_fetch(self, run_seeds, vertex, monkeypatch, capsys):
        """A continuation reads run_status.json in GCS: status, and a fresh launch, see those seeds as finished."""
        fake, _, root, argv = vertex
        assert run_seeds.main(argv) == 0
        fake.state, fake.message = "JOB_STATE_SUCCEEDED", ""
        monkeypatch.setattr(run_seeds, "GCS_STATE", lambda uri, run: "completed" if run.endswith("_s42") else "stalled")
        fake.calls.clear()
        assert run_seeds.main(argv) == 0 and fake.submissions() == []
        manifest = sr.read_group(sr.group_manifest_path(root, GROUP))
        assert [manifest["runs"][s]["last_state"] for s in ("42", "1042")] == ["completed", "stalled"]
        assert not (root / f"{GROUP}_s42").exists()  # nothing fetched
        capsys.readouterr()
        assert run_seeds.main(["status", "--group", GROUP, "--root", str(root)]) == 0
        out = capsys.readouterr().out
        assert "completed" in out and "stalled" in out and "pending" not in out and "submitted" not in out
        # The group is finished: a new launch with the same tag and config is not sent back to it.
        fresh = [a for a in argv if a not in ("--group", GROUP)]
        fresh[fresh.index("--root") : fresh.index("--root")] = ["--tag", "t"]
        assert run_seeds.main([*fresh[:-3], "--dry-run", *fresh[-3:]]) == 0
        assert "unfinished group" not in capsys.readouterr().err

    def test_needs_bucket_and_an_image(self, run_seeds, vertex, monkeypatch):
        _, _, _, argv = vertex
        monkeypatch.delenv("TAG")
        assert run_seeds.main(argv) == 2
        monkeypatch.setenv("TAG", "abc1234")
        monkeypatch.delenv("BUCKET")
        assert run_seeds.main(argv) == 2

    def test_fetch_downloads_each_run(self, run_seeds, vertex, monkeypatch):
        fake, _, root, argv = vertex
        assert run_seeds.main(argv) == 0
        seen = []

        def download_tree(src, local, *, exclude=None, **kw):
            seen.append((src, Path(local), exclude.pattern))
            return 2

        monkeypatch.setattr("reinforcetactics.cloud.storage.download_tree", download_tree)
        assert run_seeds.main(["fetch", "--group", GROUP, "--root", str(root)]) == 0
        assert seen[0][0] == f"gs://bkt/jobs/{GROUP}/{GROUP}_s42" and seen[0][1] == root / f"{GROUP}_s42"
        assert r"\.zip$" in seen[0][2]
        assert run_seeds.main(["fetch", "--group", GROUP, "--root", str(root), "--include-checkpoints"]) == 0
        assert r"\.zip$" not in seen[-1][2]

    def test_a_fetch_that_gets_nothing_does_not_exit_0(self, run_seeds, vertex, monkeypatch, capsys):
        """Without the library, with a failing download, or with an empty prefix it printed "Fetched 0 file(s)", exit 0."""
        from reinforcetactics.cloud import storage

        fake, _, root, argv = vertex
        assert run_seeds.main(argv) == 0
        capsys.readouterr()
        fetch = ["fetch", "--group", GROUP, "--root", str(root)]
        # No google-cloud-storage (the real download_tree).
        monkeypatch.setattr(storage, "is_available", lambda: False)
        assert run_seeds.main(fetch) == 1
        captured = capsys.readouterr()
        assert "google-cloud-storage is not installed" in captured.err and "Fetched" not in captured.out
        # One seed's download fails (an expired login), the other's prefix is empty.
        fetched = {f"{GROUP}_s42": RuntimeError("401 Invalid Credentials"), f"{GROUP}_s1042": 0}

        def download_tree(src, local, *, exclude=None, **kw):
            result = fetched[Path(local).name]
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(storage, "download_tree", download_tree)
        assert run_seeds.main(fetch) == 1
        captured = capsys.readouterr()
        assert "s42: download failed (RuntimeError: 401 Invalid Credentials)" in captured.out
        assert "nothing was fetched for seed(s) [42, 1042]" in captured.err
        # Files for every submitted seed: exit 0.
        fetched.update({f"{GROUP}_s42": 3, f"{GROUP}_s1042": 1})
        assert run_seeds.main(fetch) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="bash")
def test_submit_script_passes_the_group_settings_to_the_job(tmp_path):
    """submit_vertex_job.sh with a fake gcloud on PATH: OUTPUT_URI, RESTORE_DIRS, the restart flag, JOB_RESOURCE."""
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    capture = tmp_path / "job.yaml"
    gcloud = fakebin / "gcloud"
    gcloud.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == config ]]; then echo proj; exit 0; fi\n'
        'for a in "$@"; do case "$a" in --config=*) cp "${a#--config=}" "' + str(capture) + '";; esac; done\n'
        'echo "CustomJob [projects/123/locations/us-central1/customJobs/456] is submitted successfully." >&2\n'
    )
    gcloud.chmod(0o755)
    inherited = {
        k: v for k, v in os.environ.items() if k not in ("PROJECT_ID", "REGION", "IMAGE_URI", "SYNC_DIRS", "SERVICE_ACCOUNT")
    }
    env = {
        **inherited,
        "PATH": f"{fakebin}:{os.environ['PATH']}",
        "BUCKET": "bkt",
        "JOB_NAME": "rt-t-20260928-120000-s42",
        "OUTPUT_URI": "gs://bkt/jobs/20260928_120000_t",
        "RESTORE_DIRS": "benchmarks/bootstrap/20260928_120000_t_s42=20260928_120000_t_s42",
        "RESTART_ON_WORKER_RESTART": "1",
        "TAG": "abc1234",
        "RT_GIT_COMMIT": "abc1234" + "0" * 33,
    }
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "cloud" / "submit_vertex_job.sh"), "python3", "x.py", "--seed", "42"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert "JOB_RESOURCE=projects/123/locations/us-central1/customJobs/456" in out.stdout.splitlines()
    spec = yaml.safe_load(capture.read_text())
    assert spec["baseOutputDirectory"]["outputUriPrefix"] == "gs://bkt/jobs/20260928_120000_t"
    assert spec["scheduling"] == {"restartJobOnWorkerRestart": True}
    container = spec["workerPoolSpecs"][0]["containerSpec"]
    env_vars = {e["name"]: e["value"] for e in container["env"]}
    assert env_vars["GCS_OUTPUT_URI"] == "gs://bkt/jobs/20260928_120000_t"
    assert env_vars["GCS_RESTORE_DIRS"] == env["RESTORE_DIRS"]
    assert env_vars["RT_GIT_COMMIT"] == env["RT_GIT_COMMIT"]
    assert container["args"] == ["python3", "x.py", "--seed", "42"]
    assert container["imageUri"] == "us-central1-docker.pkg.dev/proj/reinforce-tactics/rl-trainer:abc1234"


def test_run_records_take_the_commit_from_the_job_env_without_a_checkout(monkeypatch):
    """The training image has no .git: a Vertex job's records name the commit run_seeds.py passed (RT_GIT_COMMIT)."""
    from reinforcetactics.utils import run_config

    def no_checkout(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "rev-parse")

    monkeypatch.setattr(run_config.subprocess, "check_output", no_checkout)
    monkeypatch.delenv("RT_GIT_COMMIT", raising=False)
    assert run_config._git_meta() == {"commit": None, "short": None, "dirty": None}
    monkeypatch.setenv("RT_GIT_COMMIT", "d7bd68498ec0b512049e279b6c6f8279b6e0d8ab")
    meta = run_config._git_meta()
    assert meta["commit"] == "d7bd68498ec0b512049e279b6c6f8279b6e0d8ab" and meta["short"] == "d7bd684"
    assert meta["dirty"] is None and meta["source"] == "RT_GIT_COMMIT"


def test_a_teed_child_writes_to_its_log_file_not_through_the_launcher(tmp_path):
    """With tee on, the child used to write to a pipe the launcher read, so a killed launcher
    broke the child at its next print; it now writes to its log file, which the console follows."""
    child = tmp_path / "child.py"
    child.write_text(
        "import os, stat, sys\n"
        "print('stdout is a regular file:', stat.S_ISREG(os.fstat(1).st_mode), flush=True)\n"
        "for i in range(3):\n"
        "    print(f'line {i}', flush=True)\n"
        "sys.stdout.write('last line without a newline')\n"
    )
    console = io.StringIO()

    def make_spec(seed: int, slot: int) -> sr.ChildSpec:
        return sr.ChildSpec(
            seed=seed,
            run_dir=tmp_path / f"s{seed}",
            cmd=[sys.executable, str(child)],
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            cwd=tmp_path,
        )

    result = sr.run_local([7], make_spec, tee=True, console=console, handle_signals=False, poll_interval=0.05)

    assert result.exit_codes == {7: 0}
    shown = console.getvalue()
    assert "stdout is a regular file: True" in shown
    assert "line 0\nline 1\nline 2\n" in shown and shown.endswith("last line without a newline\n")
    (log,) = (tmp_path / "s7" / "logs").glob("train.*")
    assert "line 2" in log.read_text() and "last line without a newline" in log.read_text()
