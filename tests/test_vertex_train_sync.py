"""scripts/cloud/vertex_train.py syncs train_bootstrap's run directory, not only models/ & co.

The wrapper's periodic and final syncs covered models/, checkpoints/,
tensorboard/ and logs/, but train_bootstrap.py writes every run under
benchmarks/bootstrap/<run_id>/. A bootstrap job killed before its own final
upload (preemption, cancel, the grace period running out) lost the whole run.
"""

import functools
import importlib.util
import json
import os
import signal
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from reinforcetactics.cloud import storage
from reinforcetactics.cloud.storage import DEFAULT_OUTPUT_DIRS, WRAPPER_SYNC_ENV, SyncResult
from reinforcetactics.experiments import seed_runs

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeClient:
    """Stands in for google.cloud.storage.Client; records blob names."""

    def __init__(self):
        self.uploaded: list[str] = []

    def bucket(self, name):
        return SimpleNamespace(
            blob=lambda blob_name: SimpleNamespace(upload_from_filename=lambda path: self.uploaded.append(blob_name))
        )


def _load_script(monkeypatch, relative: str):
    # Both scripts prepend the repo root to sys.path at import; train_bootstrap
    # also setdefaults two env vars. monkeypatch restores all of it.
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.setenv("SDL_VIDEODRIVER", os.environ.get("SDL_VIDEODRIVER", "dummy"))
    monkeypatch.setenv("MPLBACKEND", os.environ.get("MPLBACKEND", "Agg"))
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(f"{path.stem}_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def vertex_train(monkeypatch):
    return _load_script(monkeypatch, "scripts/cloud/vertex_train.py")


@pytest.fixture
def gcs_library(monkeypatch):
    """The image installs google-cloud-storage; CI does not.

    main() refuses to start with a sync target it cannot reach, so the tests
    that run it with one (and fake the sync itself) say the library is there.
    """
    monkeypatch.setattr(storage, "is_available", lambda: True)


def test_default_sync_dirs_include_the_bootstrap_runs(vertex_train):
    dirs = vertex_train.resolve_sync_dirs({})
    assert {name: dirs[name] for name in DEFAULT_OUTPUT_DIRS} == {name: name for name in DEFAULT_OUTPUT_DIRS}
    # train_bootstrap's default output_dir is benchmarks/bootstrap/<run_id>.
    assert dirs["benchmarks/bootstrap"] == ""


def test_gcs_sync_dirs_adds_to_the_defaults(vertex_train):
    dirs = vertex_train.resolve_sync_dirs({"GCS_SYNC_DIRS": " runs/sweep/ , results=eval/out/ ,, "})
    assert dirs["runs/sweep"] == "runs/sweep"
    assert dirs["results"] == "eval/out"
    assert dirs["models"] == "models"
    assert dirs["benchmarks/bootstrap"] == ""


def test_gcs_sync_dirs_prefixes_are_normalised(vertex_train):
    """``.`` means the base itself; it used to become a literal "." in every object name."""
    dirs = vertex_train.resolve_sync_dirs({"GCS_SYNC_DIRS": ".,flat=,dotted=.,out=./eval/../runs/,up=../elsewhere"})
    assert dirs["."] == ""  # jobs/<name>/models/..., not jobs/<name>/./models/...
    assert dirs["flat"] == ""
    assert dirs["dotted"] == ""
    assert dirs["out"] == "runs"
    assert "up" not in dirs  # would write above the job's base


def test_overlapping_sync_dirs_upload_to_every_destination(vertex_train, monkeypatch, tmp_path, caplog):
    """GCS_SYNC_DIRS=benchmarks overlaps the default benchmarks/bootstrap entry.

    The manifest was keyed by local path only, so whichever entry uploaded a
    file first marked it done for the other, and the documented
    ``<base>/benchmarks/...`` copy never appeared.
    """
    run_file = tmp_path / "benchmarks" / "bootstrap" / "run1" / "a.zip"
    run_file.parent.mkdir(parents=True)
    run_file.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    with caplog.at_level("WARNING", logger="reinforcetactics.scripts.vertex_train"):
        sync_dirs = vertex_train.resolve_sync_dirs({"GCS_SYNC_DIRS": "benchmarks"})
    assert "benchmarks/bootstrap is inside benchmarks" in caplog.text

    client = _FakeClient()
    monkeypatch.setattr(vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=client))
    manifest: dict = {}
    vertex_train._sync("gs://bucket/jobs/j", None, threading.Lock(), manifest, sync_dirs)
    assert sorted(client.uploaded) == ["jobs/j/benchmarks/bootstrap/run1/a.zip", "jobs/j/run1/a.zip"]

    # Both copies are recorded: the next pass uploads nothing.
    again = _FakeClient()
    monkeypatch.setattr(vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=again))
    vertex_train._sync("gs://bucket/jobs/j", None, threading.Lock(), manifest, sync_dirs)
    assert again.uploaded == []


@pytest.fixture
def restore_signal_handlers():
    """vertex_train.main() installs process-wide SIGTERM/SIGINT forwarders."""
    saved = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def test_bootstrap_leaves_its_upload_to_the_wrappers_final_sync(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library
):
    """The run directory is uploaded once, by the wrapper, not re-sent in full by the child first.

    On a SIGTERM the child's upload_tree re-uploaded every file of the run
    (checkpoints the periodic sync already stored included) inside Vertex's
    grace period, before the wrapper's changed-files-only final sync could
    start.
    """
    base = "gs://bucket/jobs/job1"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCS_OUTPUT_URI", base)
    monkeypatch.setenv("GCS_SYNC_INTERVAL", "0")
    monkeypatch.delenv("GCS_SYNC_DIRS", raising=False)
    final_syncs: list[str] = []
    monkeypatch.setattr(vertex_train, "sync_directories", lambda base_uri, **kwargs: final_syncs.append(base_uri) or {})
    child = "import os, pathlib; pathlib.Path('child_env').write_text(os.environ.get('GCS_WRAPPER_SYNC', ''))"
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", child])

    assert vertex_train.main() == 0
    assert final_syncs == [base]
    child_env = {WRAPPER_SYNC_ENV: (tmp_path / "child_env").read_text()}

    run_dir = Path("benchmarks") / "bootstrap" / "20260926_120000"
    assert storage.synced_by_wrapper(run_dir, f"{base}/20260926_120000", child_env)
    assert storage.synced_by_wrapper(Path("models") / "sweep", f"{base}/models/sweep", child_env)
    # Anything the wrapper would put elsewhere, or not sync at all, stays the child's job.
    assert not storage.synced_by_wrapper(run_dir, f"{base}/benchmarks/bootstrap/20260926_120000", child_env)
    assert not storage.synced_by_wrapper(run_dir, "gs://other-bucket/x/20260926_120000", child_env)
    assert not storage.synced_by_wrapper(Path("runs") / "20260926_120000", f"{base}/20260926_120000", child_env)
    assert not storage.synced_by_wrapper(run_dir, f"{base}/20260926_120000", {})
    assert not storage.synced_by_wrapper(run_dir, f"{base}/20260926_120000", {WRAPPER_SYNC_ENV: "not json"})

    train_bootstrap = _load_script(monkeypatch, "scripts/train/train_bootstrap.py")
    uploads: list[str] = []
    monkeypatch.setattr(storage, "upload_tree", lambda local_dir, dest_uri, **kwargs: uploads.append(dest_uri) or 1)
    monkeypatch.setenv(WRAPPER_SYNC_ENV, child_env[WRAPPER_SYNC_ENV])
    train_bootstrap._maybe_upload(run_dir, SimpleNamespace(gcs_output=None, no_gcs=False))
    assert uploads == []
    # An explicit destination the wrapper does not cover is still uploaded by the script.
    train_bootstrap._maybe_upload(run_dir, SimpleNamespace(gcs_output="gs://other-bucket/x", no_gcs=False))
    assert uploads == ["gs://other-bucket/x/20260926_120000"]


def test_without_a_sync_target_the_child_is_promised_nothing(vertex_train, monkeypatch, tmp_path, restore_signal_handlers):
    monkeypatch.chdir(tmp_path)
    for name in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)
    # Even one inherited from an outer process: nothing here will upload the run.
    monkeypatch.setenv(WRAPPER_SYNC_ENV, storage.wrapper_sync_env("gs://bucket/jobs/j", {"benchmarks/bootstrap": ""}))
    child = "import os, pathlib; pathlib.Path('child_env').write_text(repr(os.environ.get('GCS_WRAPPER_SYNC')))"
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", child])
    assert vertex_train.main() == 0
    assert (tmp_path / "child_env").read_text() == "None"


def test_periodic_sync_writes_the_objects_the_final_upload_writes(vertex_train, monkeypatch, tmp_path):
    """The wrapper's copy of a run lands exactly where train_bootstrap's own upload puts it.

    Otherwise a finished run would be stored twice, and a preempted one would
    sit somewhere other than where the docs say to fetch it from.
    """
    run_dir = Path("benchmarks") / "bootstrap" / "20260926_120000"
    for rel in ("checkpoints/stage_1.zip", "stage_1/eval_results.jsonl", "final_model.zip"):
        (tmp_path / run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / run_dir / rel).write_bytes(b"x")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "ppo_final.zip").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    base = "gs://bucket/jobs/job1"

    periodic = _FakeClient()
    monkeypatch.setattr(vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=periodic))
    vertex_train._sync(base, None, threading.Lock(), {}, vertex_train.resolve_sync_dirs({}))

    run_objects = {
        "jobs/job1/20260926_120000/checkpoints/stage_1.zip",
        "jobs/job1/20260926_120000/stage_1/eval_results.jsonl",
        "jobs/job1/20260926_120000/final_model.zip",
    }
    assert sorted(periodic.uploaded) == sorted(run_objects | {"jobs/job1/models/ppo_final.zip"})

    # train_bootstrap's final upload, resolving the same base from the env the
    # submit script sets.
    train_bootstrap = _load_script(monkeypatch, "scripts/train/train_bootstrap.py")
    final = _FakeClient()
    monkeypatch.setattr(storage, "upload_tree", functools.partial(storage.upload_tree, client=final))
    monkeypatch.setenv("GCS_OUTPUT_URI", base)
    monkeypatch.delenv(WRAPPER_SYNC_ENV, raising=False)  # run outside the wrapper
    train_bootstrap._maybe_upload(run_dir, SimpleNamespace(gcs_output=None, no_gcs=False))
    assert set(final.uploaded) == run_objects


# ---------------------------------------------------------------------------
# GCS_RESTORE_DIRS: a resubmitted seed job continues the run its earlier job synced
# ---------------------------------------------------------------------------


def test_restore_dirs_parsing(vertex_train):
    assert vertex_train.resolve_restore_dirs({}) == {}
    dirs = vertex_train.resolve_restore_dirs(
        {"GCS_RESTORE_DIRS": " benchmarks/bootstrap/g_s42=g_s42 , flat=, up=../elsewhere, plain"}
    )
    assert dirs == {"benchmarks/bootstrap/g_s42": "g_s42", "flat": "", "plain": "plain"}


def test_restore_exclude_keeps_what_a_resume_needs(vertex_train):
    exclude = vertex_train.RESTORE_EXCLUDE
    for skipped in ("charts/a.png", "videos/s.mp4", "checkpoints/s1.zip", "s1/traces/eval_1/e.jsonl", "s1/tensorboard/ev"):
        assert exclude.search(skipped), skipped
    for kept in ("s1/latest.zip", "s1/stage_final.zip", "s1/best_model.zip", "run_manifest.json", "s1/eval_results.jsonl"):
        assert not exclude.search(kept), kept


def _restore_env(monkeypatch, tmp_path, vertex_train):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCS_OUTPUT_URI", "gs://bucket/jobs/g")
    monkeypatch.setenv("GCS_SYNC_INTERVAL", "5")
    monkeypatch.setenv("GCS_RESTORE_DIRS", "benchmarks/bootstrap/g_s42=g_s42")
    monkeypatch.delenv("GCS_SYNC_DIRS", raising=False)
    events: list[tuple] = []
    monkeypatch.setattr(vertex_train, "_periodic_sync_loop", lambda *args, **kwargs: events.append(("sync thread",)))
    monkeypatch.setattr(vertex_train, "sync_directories", lambda base_uri, **kwargs: events.append(("final sync",)) or {})
    child = "import pathlib; pathlib.Path('child_saw').write_text(str(pathlib.Path('benchmarks/bootstrap/g_s42/resolved_config.yaml').exists()))"
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", child])
    return events


def test_restore_happens_before_the_command_and_the_sync_thread(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library
):
    events = _restore_env(monkeypatch, tmp_path, vertex_train)

    def download_tree(src, local, *, exclude=None, credentials_file=None, client=None):
        events.append(("restore", src, local, exclude.pattern if exclude else None))
        Path(local).mkdir(parents=True, exist_ok=True)
        (Path(local) / "resolved_config.yaml").write_text("seed: 42\n")
        return 1

    monkeypatch.setattr(vertex_train, "download_tree", download_tree)
    assert vertex_train.main() == 0
    assert events[0] == (
        "restore",
        "gs://bucket/jobs/g/g_s42",
        "benchmarks/bootstrap/g_s42",
        vertex_train.RESTORE_EXCLUDE.pattern,
    )
    assert events.index(("sync thread",)) > 0 and events[-1] == ("final sync",)
    assert (tmp_path / "child_saw").read_text() == "True"


def test_a_failed_restore_does_not_start_the_command(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library
):
    events = _restore_env(monkeypatch, tmp_path, vertex_train)

    def broken(*args, **kwargs):
        raise RuntimeError("503 from GCS")

    monkeypatch.setattr(vertex_train, "download_tree", broken)
    assert vertex_train.main() == 1
    assert not (tmp_path / "child_saw").exists()
    assert events == []  # nothing uploaded over the stored run either


def test_an_empty_restore_is_a_first_submission(vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library):
    """run_seeds sets GCS_RESTORE_DIRS on every submission: nothing stored yet means start fresh, not fail."""
    _restore_env(monkeypatch, tmp_path, vertex_train)
    monkeypatch.setattr(vertex_train, "download_tree", lambda src, local, **kwargs: 0)
    assert vertex_train.main() == 0
    assert (tmp_path / "child_saw").read_text() == "False"


# ---------------------------------------------------------------------------
# GCS failures are not silent (they used to end in exit 0 with nothing stored)
# ---------------------------------------------------------------------------


class _RefusingClient:
    """Every upload raises, as a bucket the job's service account may not write to does."""

    def __init__(self):
        self.attempts: list[str] = []

    def bucket(self, name):
        def refuse(blob_name):
            self.attempts.append(blob_name)
            raise RuntimeError("403 POST: caller does not have storage.objects.create access")

        return SimpleNamespace(blob=lambda blob_name: SimpleNamespace(upload_from_filename=lambda path: refuse(blob_name)))


def _run_env(monkeypatch, tmp_path, child: str, base: str = "gs://bucket/jobs/j1") -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCS_OUTPUT_URI", base)
    monkeypatch.setenv("GCS_SYNC_INTERVAL", "0")
    for name in ("GCS_SYNC_DIRS", "GCS_RESTORE_DIRS", "AIP_MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", child])


_CHILD_WRITES_A_MODEL = "import pathlib, sys; pathlib.Path('models/final.zip').write_bytes(b'weights'); sys.exit({code})"


def test_a_job_whose_uploads_all_fail_does_not_exit_0(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library, caplog
):
    """Every upload raising 403 used to end in two WARNINGs and exit 0: a succeeded job with an empty bucket."""
    _run_env(monkeypatch, tmp_path, _CHILD_WRITES_A_MODEL.format(code=0))
    client = _RefusingClient()
    monkeypatch.setattr(vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=client))

    # run_seeds.py reads this code in the failed job's message (seed_runs.EXIT_UPLOAD_INCOMPLETE).
    assert vertex_train.main() == vertex_train.EXIT_SYNC_INCOMPLETE == seed_runs.EXIT_UPLOAD_INCOMPLETE == 74
    # The final sync and one retry both tried the model.
    assert client.attempts.count("jobs/j1/models/final.zip") == 2
    log = caplog.text
    assert "Training process exited with code 0" in log
    assert "is incomplete: 1 file(s) failed to upload" in log and "storage.objects.create" in log
    assert "exited 0 but its output is not fully stored" in log


def test_a_failed_upload_that_the_retry_stores_is_a_success(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library
):
    _run_env(monkeypatch, tmp_path, _CHILD_WRITES_A_MODEL.format(code=0))
    refusing, working = _RefusingClient(), _FakeClient()
    clients = [refusing, working]
    monkeypatch.setattr(
        vertex_train,
        "sync_directories",
        lambda base, **kwargs: storage.sync_directories(base, client=clients.pop(0), **kwargs),
    )
    assert vertex_train.main() == 0
    assert "jobs/j1/models/final.zip" in refusing.attempts and "jobs/j1/models/final.zip" in working.uploaded


def test_the_commands_own_failure_is_reported_over_a_failed_sync(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library
):
    """143 (preempted) must stay 143: run_seeds resubmits on it, and would not on 74."""
    _run_env(monkeypatch, tmp_path, _CHILD_WRITES_A_MODEL.format(code=143))
    monkeypatch.setattr(
        vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=_RefusingClient())
    )
    assert vertex_train.main() == 143


@pytest.mark.parametrize(
    ("base", "library", "why"),
    [
        ("my-bucket/jobs/j1", True, "Not a GCS URI"),
        ("gs://bucket/jobs/j1", False, "google-cloud-storage is not installed"),
    ],
)
def test_an_unusable_sync_target_stops_the_job_before_the_command(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, caplog, base, library, why
):
    """Both used to run the whole command, promise the child the wrapper's sync, upload nothing and exit 0."""
    _run_env(monkeypatch, tmp_path, "import pathlib; pathlib.Path('child_ran').write_text('1')", base=base)
    monkeypatch.setattr(storage, "is_available", lambda: library)
    assert vertex_train.main() == vertex_train.EXIT_BAD_DESTINATION == 2
    assert not (tmp_path / "child_ran").exists()
    assert why in caplog.text and "not starting the command" in caplog.text


def test_a_malformed_sync_interval_is_reported(vertex_train, monkeypatch, tmp_path, restore_signal_handlers, caplog):
    monkeypatch.chdir(tmp_path)
    for name in ("GCS_OUTPUT_URI", "AIP_MODEL_DIR", "GCS_RESTORE_DIRS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GCS_SYNC_INTERVAL", "5m")
    monkeypatch.setattr(sys, "argv", ["vertex_train.py", sys.executable, "-c", "pass"])
    assert vertex_train.main() == 0
    assert "GCS_SYNC_INTERVAL='5m' is not a number of seconds; using 300" in caplog.text


def test_sync_reports_what_was_not_stored(vertex_train, monkeypatch, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "a.zip").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=_RefusingClient())
    )
    results = vertex_train._sync("gs://bucket/jobs/j", None, threading.Lock(), {}, {"models": "models"})
    assert results == {"models": SyncResult(failed=1, first_error=results["models"].first_error)}
    assert vertex_train._not_stored(results) == (1, 0)


# ---------------------------------------------------------------------------
# A restored run whose manifest is ahead of its checkpoint (stored by a sync that was cut short)
# ---------------------------------------------------------------------------


def _stored_run(run: Path, *, manifest_steps: int | None, zip_steps: int | None, stage: str = "starter_simple") -> None:
    """A run dir as a restore leaves it: run_manifest.json and an SB3-style <stage>/latest.zip (its ``data`` entry)."""
    (run / stage).mkdir(parents=True, exist_ok=True)
    current = {"stage": stage, "attempt": 0, "latest_timesteps": manifest_steps}
    (run / "run_manifest.json").write_text(json.dumps({"completed": [], "current": current}))
    if zip_steps is not None:
        with zipfile.ZipFile(run / stage / "latest.zip", "w") as archive:
            archive.writestr("data", json.dumps({"num_timesteps": zip_steps, "policy_class": "x"}))
            archive.writestr("policy.pth", b"weights")


def test_checkpoint_behind_manifest(vertex_train, tmp_path):
    check = vertex_train.checkpoint_behind_manifest
    _stored_run(tmp_path / "behind", manifest_steps=6400, zip_steps=3072)
    assert check(tmp_path / "behind") == ("starter_simple", 6400, 3072)
    # The zip at or ahead of the manifest is what a kill between the two writes leaves: the resume handles it.
    _stored_run(tmp_path / "level", manifest_steps=6400, zip_steps=6400)
    _stored_run(tmp_path / "ahead", manifest_steps=3072, zip_steps=6400)
    assert check(tmp_path / "level") is None and check(tmp_path / "ahead") is None
    # Nothing to compare: no run, no stage in progress, no checkpoint yet, an unreadable zip or manifest.
    assert check(tmp_path / "missing") is None
    _stored_run(tmp_path / "no_step", manifest_steps=None, zip_steps=3072)
    _stored_run(tmp_path / "no_zip", manifest_steps=6400, zip_steps=None)
    _stored_run(tmp_path / "bad_zip", manifest_steps=6400, zip_steps=None)
    (tmp_path / "bad_zip" / "starter_simple" / "latest.zip").write_bytes(b"not a zip")
    _stored_run(tmp_path / "torn", manifest_steps=6400, zip_steps=3072)
    (tmp_path / "torn" / "run_manifest.json").write_text("{torn")
    (tmp_path / "finished").mkdir()
    (tmp_path / "finished" / "run_manifest.json").write_text(json.dumps({"completed": [], "current": None}))
    for name in ("no_step", "no_zip", "bad_zip", "torn", "finished"):
        assert check(tmp_path / name) is None, name


def test_a_restored_manifest_ahead_of_its_checkpoint_is_reported(
    vertex_train, monkeypatch, tmp_path, restore_signal_handlers, gcs_library, caplog
):
    """The resume used to go on from the older zip without a word, keeping the evals of the later steps."""
    _restore_env(monkeypatch, tmp_path, vertex_train)

    def download_tree(src, local, *, exclude=None, credentials_file=None, client=None):
        _stored_run(Path(local), manifest_steps=6400, zip_steps=3072)
        (Path(local) / "resolved_config.yaml").write_text("seed: 42\n")
        return 3

    monkeypatch.setattr(vertex_train, "download_tree", download_tree)
    assert vertex_train.main() == 0
    assert (tmp_path / "child_saw").read_text() == "True"  # the command still runs
    log = caplog.text
    assert "Restored benchmarks/bootstrap/g_s42 is inconsistent" in log
    assert "'starter_simple' is at step 6400 but its latest.zip holds step 3072" in log


# ---------------------------------------------------------------------------
# What the run removed is not restored by the job that continues it
# ---------------------------------------------------------------------------


class _DictBucket:
    """An in-memory bucket for the real sync_directories / download_tree: upload, delete, list, download."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def bucket(self, name):
        return self

    def blob(self, name):
        objects = self.objects

        def upload(path):
            objects[name] = Path(path).read_bytes()

        return SimpleNamespace(upload_from_filename=upload, delete=lambda: objects.pop(name))

    def list_blobs(self, bucket, prefix=""):
        def stored(name):
            return SimpleNamespace(name=name, download_to_filename=lambda path: Path(path).write_bytes(self.objects[name]))

        return [stored(name) for name in sorted(self.objects) if name.startswith(prefix)]


def test_files_the_run_removed_are_not_restored_by_a_resubmitted_job(vertex_train, monkeypatch, tmp_path, caplog):
    """A --build-bc seed could not be resumed after a preemption.

    A periodic sync during the BC build stored bc_warmstart.pending; the
    trainer removed it once the warm start was recorded, and the upload-only
    sync left it in the bucket. The resubmitted job restored it, and
    train_bootstrap.py --resume-if-exists refused the run (exit 1) on every
    retry. The same went for a promoted stage's latest.zip.
    """
    base = "gs://bucket/jobs/g"
    client = _DictBucket()
    monkeypatch.setattr(vertex_train, "sync_directories", functools.partial(storage.sync_directories, client=client))
    sync_dirs = vertex_train.resolve_sync_dirs({})
    restore_dirs = {"benchmarks/bootstrap/g_s42": "g_s42"}

    first_job = tmp_path / "job1"
    run = first_job / "benchmarks" / "bootstrap" / "g_s42"
    (run / "stage_1").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("seed: 42\n")
    (run / "bc_warmstart.pending").write_text("--build-bc started\n")
    monkeypatch.chdir(first_job)
    manifest: dict = {}
    lock = threading.Lock()
    vertex_train._sync(base, None, lock, manifest, sync_dirs)  # a periodic sync while the warm start is being built
    assert "jobs/g/g_s42/bc_warmstart.pending" in client.objects

    # The build finishes and stage 1 trains; the next sync runs, then the job is preempted.
    (run / "bc_warmstart.zip").write_bytes(b"bc")
    (run / "resolved_config.yaml").write_text("seed: 42\nwarm_start_path: benchmarks/bootstrap/g_s42/bc_warmstart.zip\n")
    (run / "bc_warmstart.pending").unlink()
    (run / "stage_1" / "latest.zip").write_bytes(b"weights")
    with caplog.at_level("INFO"):
        vertex_train._sync(base, None, lock, manifest, sync_dirs)
    assert "jobs/g/g_s42/bc_warmstart.pending" not in client.objects  # it used to stay
    assert "Deleted 1 object(s) from gs://bucket/jobs/g" in caplog.text

    # The resubmitted job, on a new machine: restore, then seed the manifest as main() does.
    second_job = tmp_path / "job2"
    second_job.mkdir()
    monkeypatch.chdir(second_job)
    restored = vertex_train.restore_directories(base, restore_dirs, client=client)
    assert restored == {"benchmarks/bootstrap/g_s42": 3}
    resumed = Path("benchmarks/bootstrap/g_s42")
    assert not (resumed / "bc_warmstart.pending").exists()
    assert sorted(p.name for p in resumed.rglob("*") if p.is_file()) == [
        "bc_warmstart.zip",
        "latest.zip",
        "resolved_config.yaml",
    ]

    # A file that came with the restore and that this job's run removes (the stage promotes) goes too.
    manifest = storage.seed_sync_manifest(base, sync_dirs, restore_dirs)
    (resumed / "stage_1" / "latest.zip").unlink()
    (resumed / "stage_1" / "stage_final.zip").write_bytes(b"final")
    vertex_train._sync(base, None, threading.Lock(), manifest, sync_dirs)
    assert sorted(client.objects) == [
        "jobs/g/g_s42/bc_warmstart.zip",
        "jobs/g/g_s42/resolved_config.yaml",
        "jobs/g/g_s42/stage_1/stage_final.zip",
    ]
