"""Tests for reinforcetactics.cloud.storage."""

import json
import os
from pathlib import Path

import pytest

from reinforcetactics.cloud import storage
from reinforcetactics.cloud.storage import (
    GCSUnavailableError,
    GCSUploader,
    SyncResult,
    is_available,
    parse_gcs_uri,
    require_gcs,
    resolve_output_base,
    sync_directories,
    upload_tree,
)

# ---------------------------------------------------------------------------
# Fake GCS client (records uploads instead of touching the network)
# ---------------------------------------------------------------------------


class _FakeBlob:
    def __init__(self, name, store):
        self.name = name
        self._store = store

    def upload_from_filename(self, path):
        self._store.append((self.name, path))


class _FakeBucket:
    def __init__(self, name, store):
        self.name = name
        self._store = store

    def blob(self, name):
        return _FakeBlob(name, self._store)


class _FakeClient:
    def __init__(self):
        self.uploads = []

    def bucket(self, name):
        return _FakeBucket(name, self.uploads)


# ---------------------------------------------------------------------------
# parse_gcs_uri
# ---------------------------------------------------------------------------


class TestParseGcsUri:
    def test_bucket_and_prefix(self):
        assert parse_gcs_uri("gs://my-bucket/jobs/run1") == ("my-bucket", "jobs/run1")

    def test_bucket_only(self):
        assert parse_gcs_uri("gs://my-bucket") == ("my-bucket", "")

    def test_trailing_slash_stripped(self):
        assert parse_gcs_uri("gs://my-bucket/prefix/") == ("my-bucket", "prefix")

    @pytest.mark.parametrize("bad", ["", "my-bucket/x", "s3://b/p", "gs://"])
    def test_invalid_raises(self, bad):
        with pytest.raises(ValueError):
            parse_gcs_uri(bad)


# ---------------------------------------------------------------------------
# resolve_output_base
# ---------------------------------------------------------------------------


class TestResolveOutputBase:
    def test_explicit_uri_wins(self):
        env = {"GCS_OUTPUT_URI": "gs://b/run", "AIP_MODEL_DIR": "gs://other/model"}
        assert resolve_output_base(env) == "gs://b/run"

    def test_explicit_uri_trailing_slash_stripped(self):
        assert resolve_output_base({"GCS_OUTPUT_URI": "gs://b/run/"}) == "gs://b/run"

    def test_falls_back_to_vertex_model_dir(self):
        # Vertex sets AIP_MODEL_DIR = <base>/model
        env = {"AIP_MODEL_DIR": "gs://b/jobs/run1/model"}
        assert resolve_output_base(env) == "gs://b/jobs/run1"

    def test_model_dir_at_bucket_root(self):
        # baseOutputDirectory = bucket root -> AIP_MODEL_DIR = gs://b/model
        assert resolve_output_base({"AIP_MODEL_DIR": "gs://b/model"}) == "gs://b"

    def test_model_dir_trailing_slash_not_corrupted(self):
        # A stray trailing slash must not strip part of the gs:// scheme
        # (the old rsplit approach turned 'gs://b/' into 'gs:/').
        assert resolve_output_base({"AIP_MODEL_DIR": "gs://b/"}) == "gs://b"
        assert resolve_output_base({"AIP_MODEL_DIR": "gs://b/jobs/run1/model/"}) == "gs://b/jobs/run1"

    def test_none_when_unset(self):
        assert resolve_output_base({}) is None


# ---------------------------------------------------------------------------
# GCSUploader (with an injected fake client)
# ---------------------------------------------------------------------------


class TestGCSUploader:
    def test_upload_file_applies_prefix(self):
        client = _FakeClient()
        uploader = GCSUploader("bucket", prefix="jobs/run1", client=client)
        uri = uploader.upload_file("/tmp/model.zip", "models/model.zip")

        assert uri == "gs://bucket/jobs/run1/models/model.zip"
        assert client.uploads == [("jobs/run1/models/model.zip", "/tmp/model.zip")]

    def test_upload_file_no_prefix_uses_basename(self):
        client = _FakeClient()
        uploader = GCSUploader("bucket", client=client)
        uploader.upload_file("/tmp/a/model.zip")

        assert client.uploads == [("model.zip", "/tmp/a/model.zip")]

    def test_upload_directory_recurses(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "sub" / "b.txt").write_text("b")

        client = _FakeClient()
        uploader = GCSUploader("bucket", prefix="p", client=client)
        result = uploader.upload_directory(str(tmp_path), remote_prefix="models")

        assert result == SyncResult(uploaded=2) and result.complete
        remote_names = sorted(name for name, _ in client.uploads)
        assert remote_names == ["p/models/a.txt", "p/models/sub/b.txt"]

    def test_upload_directory_missing_dir_is_noop(self, tmp_path):
        client = _FakeClient()
        uploader = GCSUploader("bucket", client=client)
        assert uploader.upload_directory(str(tmp_path / "nope")) == SyncResult()
        assert client.uploads == []


# ---------------------------------------------------------------------------
# sync_directories
# ---------------------------------------------------------------------------


class TestSyncDirectories:
    def test_no_base_uri_is_noop(self, tmp_path):
        assert sync_directories(None, root=str(tmp_path), client=_FakeClient()) == {}

    def test_syncs_existing_dirs_only(self, tmp_path):
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "final.zip").write_text("x")
        (tmp_path / "checkpoints").mkdir()
        (tmp_path / "checkpoints" / "ckpt_100.zip").write_text("y")
        # tensorboard/ and logs/ intentionally absent

        client = _FakeClient()
        result = sync_directories("gs://bucket/jobs/run1", root=str(tmp_path), client=client)

        assert result == {"models": SyncResult(uploaded=1), "checkpoints": SyncResult(uploaded=1)}
        uploaded = sorted(name for name, _ in client.uploads)
        assert uploaded == ["jobs/run1/checkpoints/ckpt_100.zip", "jobs/run1/models/final.zip"]

    def test_invalid_base_uri_is_noop(self, tmp_path):
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "final.zip").write_text("x")
        assert sync_directories("not-a-gcs-uri", root=str(tmp_path), client=_FakeClient()) == {}

    def test_empty_dirs_excluded_from_result(self, tmp_path):
        (tmp_path / "models").mkdir()  # exists but empty
        client = _FakeClient()
        assert sync_directories("gs://bucket/run", root=str(tmp_path), client=client) == {}


class TestUploadTree:
    def test_uploads_whole_tree_under_dest_prefix(self, tmp_path):
        run_dir = tmp_path / "20260601_120000"
        (run_dir / "charts").mkdir(parents=True)
        (run_dir / "videos").mkdir()
        (run_dir / "charts" / "summary.png").write_text("png")
        (run_dir / "videos" / "stage1.mp4").write_text("vid")
        (run_dir / "bootstrap_results.csv").write_text("csv")

        client = _FakeClient()
        count = upload_tree(str(run_dir), "gs://bucket/jobs/job1/20260601_120000", client=client)

        assert count == 3
        uploaded = sorted(name for name, _ in client.uploads)
        assert uploaded == [
            "jobs/job1/20260601_120000/bootstrap_results.csv",
            "jobs/job1/20260601_120000/charts/summary.png",
            "jobs/job1/20260601_120000/videos/stage1.mp4",
        ]

    def test_no_dest_is_noop(self, tmp_path):
        (tmp_path / "f.txt").write_text("x")
        assert upload_tree(str(tmp_path), None, client=_FakeClient()) == 0

    def test_invalid_dest_is_noop(self, tmp_path):
        (tmp_path / "f.txt").write_text("x")
        assert upload_tree(str(tmp_path), "not-gcs", client=_FakeClient()) == 0


class TestManifestSkip:
    def test_unchanged_files_skipped_across_syncs(self, tmp_path):
        (tmp_path / "models").mkdir()
        f = tmp_path / "models" / "a.zip"
        f.write_text("v1")
        manifest = {}

        first = sync_directories("gs://b/run", root=str(tmp_path), client=_FakeClient(), manifest=manifest)
        assert first == {"models": SyncResult(uploaded=1)}

        # Nothing changed → the second pass uploads nothing.
        client2 = _FakeClient()
        second = sync_directories("gs://b/run", root=str(tmp_path), client=client2, manifest=manifest)
        assert second == {}
        assert client2.uploads == []

        # Changing the file (different size) → re-uploaded.
        f.write_text("v2-much-larger")
        client3 = _FakeClient()
        third = sync_directories("gs://b/run", root=str(tmp_path), client=client3, manifest=manifest)
        assert third == {"models": SyncResult(uploaded=1)}
        assert len(client3.uploads) == 1


class TestIsAvailable:
    def test_returns_bool(self):
        # True or False depending on whether google-cloud-storage is installed;
        # the contract is simply that it never raises and returns a bool.
        assert isinstance(is_available(), bool)


# ---------------------------------------------------------------------------
# download_tree (a resubmitted seed job restoring its run; run_seeds.py fetch)
# ---------------------------------------------------------------------------


class _StoredBlob:
    def __init__(self, name, data, downloads):
        self.name = name
        self._data = data
        self._downloads = downloads

    def download_to_filename(self, filename):
        self._downloads.append(filename)
        with open(filename, "wb") as fh:
            fh.write(self._data)


class _ListingClient:
    """list_blobs over an in-memory bucket; records the local paths written."""

    def __init__(self, objects):
        self.objects = dict(objects)
        self.downloads = []
        self.listed = []

    def list_blobs(self, bucket, prefix=""):
        self.listed.append((bucket, prefix))
        return [
            _StoredBlob(name, data, self.downloads) for name, data in sorted(self.objects.items()) if name.startswith(prefix)
        ]


class TestDownloadTree:
    OBJECTS = {
        "jobs/g/run_s42/resolved_config.yaml": b"seed: 42\n",
        "jobs/g/run_s42/stage_1/latest.zip": b"zip",
        "jobs/g/run_s42/stage_1/eval_results.jsonl": b"{}\n",
        "jobs/g/run_s42/stage_1/best_model.zip.partial": b"half",
        "jobs/g/run_s42/charts/summary.png": b"png",
        "jobs/g/run_s42/": b"",
        "jobs/g/run_s420/other.json": b"{}",
    }

    def test_layout_partial_skipped_and_atomic_writes(self, tmp_path):
        from reinforcetactics.cloud.storage import download_tree

        client = _ListingClient(self.OBJECTS)
        count = download_tree("gs://bkt/jobs/g/run_s42", tmp_path / "run", client=client)
        assert client.listed == [("bkt", "jobs/g/run_s42/")]  # not run_s420
        files = sorted(p.relative_to(tmp_path / "run").as_posix() for p in (tmp_path / "run").rglob("*") if p.is_file())
        assert files == ["charts/summary.png", "resolved_config.yaml", "stage_1/eval_results.jsonl", "stage_1/latest.zip"]
        assert count == 4 and (tmp_path / "run" / "stage_1" / "latest.zip").read_bytes() == b"zip"
        # Each object went to a .partial sibling first, then was renamed into place.
        assert all(d.endswith(".partial") for d in client.downloads)

    def test_exclude(self, tmp_path):
        import re

        from reinforcetactics.cloud.storage import download_tree

        client = _ListingClient(self.OBJECTS)
        count = download_tree(
            "gs://bkt/jobs/g/run_s42", tmp_path / "run", exclude=re.compile(r"\.zip$|(^|/)charts/"), client=client
        )
        assert count == 2
        assert sorted(p.name for p in (tmp_path / "run").rglob("*") if p.is_file()) == [
            "eval_results.jsonl",
            "resolved_config.yaml",
        ]

    def test_an_empty_prefix_is_zero_files(self, tmp_path):
        from reinforcetactics.cloud.storage import download_tree

        assert download_tree("gs://bkt/jobs/nothing", tmp_path / "run", client=_ListingClient(self.OBJECTS)) == 0
        assert not (tmp_path / "run").exists()

    @pytest.mark.parametrize("bad", ["", "s3://x/y", "bkt/jobs/g"])
    def test_a_bad_uri_is_an_error_not_zero_files(self, tmp_path, bad):
        """It used to return 0, the answer for "nothing is stored there": a restore then started the run over."""
        from reinforcetactics.cloud.storage import download_tree

        with pytest.raises(ValueError, match="GCS URI"):
            download_tree(bad, tmp_path, client=_ListingClient({}))

    def test_without_the_library_is_an_error_not_zero_files(self, tmp_path, monkeypatch):
        from reinforcetactics.cloud.storage import download_tree

        monkeypatch.setattr(storage, "is_available", lambda: False)
        with pytest.raises(GCSUnavailableError, match="google-cloud-storage is not installed"):
            download_tree("gs://bkt/jobs/g/run_s42", tmp_path / "run")
        assert not (tmp_path / "run").exists()

    def test_an_object_name_cannot_escape_the_target(self, tmp_path):
        from reinforcetactics.cloud.storage import download_tree

        client = _ListingClient({"p/../../escape.txt": b"x", "p/ok.txt": b"y"})
        assert download_tree("gs://bkt/p", tmp_path / "run", client=client) == 1
        assert not (tmp_path / "escape.txt").exists() and (tmp_path / "run" / "ok.txt").exists()


# ---------------------------------------------------------------------------
# require_gcs: a destination that was given and cannot be used
# ---------------------------------------------------------------------------


class TestRequireGcs:
    def test_a_usable_destination(self, monkeypatch):
        monkeypatch.setattr(storage, "is_available", lambda: True)
        assert require_gcs("gs://bkt/jobs/j1") == ("bkt", "jobs/j1")
        monkeypatch.setattr(storage, "is_available", lambda: False)
        assert require_gcs("gs://bkt/jobs/j1", client=_FakeClient()) == ("bkt", "jobs/j1")  # an injected client is enough

    def test_not_a_gs_uri(self, monkeypatch):
        monkeypatch.setattr(storage, "is_available", lambda: True)
        with pytest.raises(ValueError, match="Not a GCS URI"):
            require_gcs("my-bucket/jobs/j1")

    def test_no_library(self, monkeypatch):
        monkeypatch.setattr(storage, "is_available", lambda: False)
        with pytest.raises(GCSUnavailableError, match="gs://bkt/jobs/j1"):
            require_gcs("gs://bkt/jobs/j1")

    def test_an_unusable_upload_destination_is_logged_as_an_error(self, tmp_path, monkeypatch, caplog):
        """sync_directories / upload_tree still skip it (a training run goes on), but not at WARNING among the noise."""
        (tmp_path / "f.txt").write_text("x")
        monkeypatch.setattr(storage, "is_available", lambda: False)
        with caplog.at_level("ERROR", logger="reinforcetactics.cloud.storage"):
            assert upload_tree(str(tmp_path), "gs://bkt/run") == 0
            assert upload_tree(str(tmp_path), "bkt/run", client=_FakeClient()) == 0
        assert [r.levelname for r in caplog.records] == ["ERROR", "ERROR"]
        assert "google-cloud-storage is not installed" in caplog.text and "Not a GCS URI" in caplog.text


# ---------------------------------------------------------------------------
# Upload failures are counted, and run_manifest.json is never ahead of the files it describes
# ---------------------------------------------------------------------------


class _Bucket:
    """An in-memory bucket: stores what each upload read, fails the names in ``fail``, runs ``before`` hooks."""

    def __init__(self, fail=(), before=None):
        self.objects: dict[str, bytes] = {}
        self.order: list[str] = []
        self.fail = set(fail)
        self.before = before or {}

    def bucket(self, name):
        return self

    def blob(self, name):
        owner = self

        class Blob:
            def upload_from_filename(self, path):
                hook = owner.before.pop(name, None)
                if hook is not None:
                    hook()
                if any(name.endswith(suffix) for suffix in owner.fail):
                    raise RuntimeError(f"403 Forbidden: {name}")
                owner.objects[name] = Path(path).read_bytes()
                owner.order.append(name)

        return Blob()


def _checkpoint(run: Path, stage: str, steps: int) -> None:
    """What the trainer does at a rolling checkpoint: the zip first, then the manifest that names its step.

    Both files get an mtime from ``steps``. The sync sees a same-size rewrite as
    changed only when its mtime moves, and where file timestamps are coarse
    (Linux before 6.13) two writes a millisecond apart can share one.
    """
    stamp = 1_700_000_000_000_000_000 + steps * 1_000_000_000
    (run / stage).mkdir(parents=True, exist_ok=True)
    zip_path = run / stage / "latest.zip"
    zip_path.write_bytes(f"weights@{steps}".encode())
    os.utime(zip_path, ns=(stamp, stamp))
    partial = run / "run_manifest.json.partial"
    partial.write_text(json.dumps({"current": {"stage": stage, "latest_timesteps": steps}}))
    os.utime(partial, ns=(stamp, stamp))
    os.replace(partial, run / "run_manifest.json")


def _stored_steps(client: _Bucket, prefix: str, stage: str) -> tuple[int, int]:
    """``(the manifest's step, the zip's step)`` as the bucket holds them."""
    manifest = json.loads(client.objects[f"{prefix}/run_manifest.json"])["current"]["latest_timesteps"]
    return manifest, int(client.objects[f"{prefix}/{stage}/latest.zip"].decode().split("@")[1])


class TestUploadFailuresAndRecordOrder:
    def test_failures_are_counted_and_retried(self, tmp_path):
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "a.zip").write_text("a")
        (tmp_path / "models" / "b.zip").write_text("b")
        manifest: dict = {}
        client = _Bucket(fail={"b.zip"})
        result = sync_directories("gs://bkt/run", root=str(tmp_path), client=client, manifest=manifest)["models"]
        assert (result.uploaded, result.failed, result.held_back) == (1, 1, 0) and not result.complete
        assert result.first_error is not None and "b.zip" in result.first_error and "403 Forbidden" in result.first_error
        # The failed file is not marked done: the next pass sends it (and only it).
        client.fail.clear()
        again = sync_directories("gs://bkt/run", root=str(tmp_path), client=client, manifest=manifest)
        assert again == {"models": SyncResult(uploaded=1)}
        assert client.order == ["run/models/a.zip", "run/models/b.zip"]

    def test_every_upload_failing_is_reported(self, tmp_path, caplog):
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        with caplog.at_level("ERROR", logger="reinforcetactics.cloud.storage"):
            assert upload_tree(str(tmp_path), "gs://bkt/run", client=_Bucket(fail={".txt"})) == 0
        assert "is incomplete: 2 file(s) failed" in caplog.text

    def test_the_manifest_goes_last_in_every_stage_order(self, tmp_path):
        """Uploads were alphabetical: 'beginner_x/latest.zip' before run_manifest.json, 'starter_x/latest.zip' after."""
        run = tmp_path / "run"
        for stage in ("beginner_simple", "starter_simple"):
            _checkpoint(run, stage, 1000)
        (run / "zz_last.txt").write_text("x")
        client = _Bucket()
        assert GCSUploader("bkt", "jobs/g", client=client).upload_directory(str(run), "run") == SyncResult(uploaded=4)
        assert client.order[-1] == "jobs/g/run/run_manifest.json"

    def test_a_pass_cut_short_leaves_no_manifest_ahead_of_the_checkpoint(self, tmp_path):
        """A kill (or a failed upload) part-way: the bucket keeps its older manifest, not a newer one beside an older zip."""
        run = tmp_path / "run"
        stage = "starter_simple"  # sorts after run_manifest.json: the manifest used to go first
        _checkpoint(run, stage, 3072)
        client = _Bucket()
        sync_manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        assert uploader.upload_directory(str(run), "run", manifest=sync_manifest).complete
        assert _stored_steps(client, "jobs/g/run", stage) == (3072, 3072)

        _checkpoint(run, stage, 6400)
        client.fail = {"latest.zip"}
        result = uploader.upload_directory(str(run), "run", manifest=sync_manifest)
        assert (result.uploaded, result.failed, result.held_back) == (0, 1, 1) and not result.complete
        assert _stored_steps(client, "jobs/g/run", stage) == (3072, 3072)  # was (6400, 3072)

        client.fail = set()
        assert uploader.upload_directory(str(run), "run", manifest=sync_manifest) == SyncResult(uploaded=2)
        assert _stored_steps(client, "jobs/g/run", stage) == (6400, 6400)

    def test_a_checkpoint_during_the_pass_does_not_put_the_manifest_ahead(self, tmp_path):
        """The trainer checkpoints while the zip is being sent: the manifest stored is the one from before the pass."""
        run = tmp_path / "run"
        stage = "beginner_simple"  # sorts before run_manifest.json: the zip used to go first
        _checkpoint(run, stage, 3072)
        # The 3072 zip is in the bucket; before the manifest's turn the trainer saves 6400 and rewrites the manifest.
        client = _Bucket(before={"jobs/g/run/run_manifest.json": lambda: _checkpoint(run, stage, 6400)})
        sync_manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=sync_manifest)
        stored_manifest, stored_zip = _stored_steps(client, "jobs/g/run", stage)
        assert (stored_manifest, stored_zip) == (3072, 3072)  # reading the manifest at the end gave (6400, 3072)
        # Both changed since: the next pass sends both.
        assert uploader.upload_directory(str(run), "run", manifest=sync_manifest) == SyncResult(uploaded=2)
        assert _stored_steps(client, "jobs/g/run", stage) == (6400, 6400)

    def test_a_file_removed_during_the_pass_holds_the_manifest_back(self, tmp_path):
        """A promoted stage's latest.zip is deleted: the manifest copied at the start may still name it."""
        run = tmp_path / "run"
        _checkpoint(run, "starter_simple", 3072)
        (run / "a_first.txt").write_text("x")
        zip_path = run / "starter_simple" / "latest.zip"
        client = _Bucket(before={"jobs/g/run/a_first.txt": zip_path.unlink})
        result = GCSUploader("bkt", "jobs/g", client=client).upload_directory(str(run), "run", manifest={})
        assert (result.uploaded, result.failed, result.held_back) == (1, 0, 1)
        assert "jobs/g/run/run_manifest.json" not in client.objects

    def test_a_manifest_only_waits_for_its_own_run(self, tmp_path):
        root = tmp_path / "bootstrap"
        _checkpoint(root / "run_a", "starter_simple", 100)
        _checkpoint(root / "run_b", "starter_simple", 200)
        client = _Bucket(fail={"run_b/starter_simple/latest.zip"})
        result = GCSUploader("bkt", client=client).upload_directory(str(root))
        assert (result.uploaded, result.failed, result.held_back) == (2, 1, 1)
        assert "run_a/run_manifest.json" in client.objects and "run_b/run_manifest.json" not in client.objects


# ---------------------------------------------------------------------------
# A manifest sync mirrors removals: what the run deleted is not restored by a resubmitted job
# ---------------------------------------------------------------------------


class _MirrorBucket(_Bucket):
    """``_Bucket`` whose objects can be deleted; ``refuse_delete`` raises as a create-only service account does."""

    def __init__(self, fail=(), before=None, objects=None):
        super().__init__(fail, before)
        self.objects.update(objects or {})
        self.deleted: list[str] = []
        self.refuse_delete = False

    def blob(self, name):
        blob = super().blob(name)
        owner = self

        def delete():
            if owner.refuse_delete:
                raise RuntimeError(f"403 DELETE: no storage.objects.delete access: {name}")
            if name not in owner.objects:
                error = RuntimeError(f"404 No such object: {name}")
                error.code = 404  # type: ignore[attr-defined]  # google.api_core.exceptions.NotFound carries it
                raise error
            del owner.objects[name]
            owner.deleted.append(name)

        blob.delete = delete
        return blob


class TestMirroredRemovals:
    MARKER = "jobs/g/run/bc_warmstart.pending"

    def _run(self, tmp_path) -> Path:
        run = tmp_path / "run"
        _checkpoint(run, "starter_simple", 3072)
        (run / "bc_warmstart.pending").write_text("--build-bc started\n")
        return run

    def test_a_file_removed_after_its_upload_is_deleted_from_the_bucket(self, tmp_path):
        """train_bootstrap's bc_warmstart.pending: a sync during the BC build stored it and nothing removed it again."""
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=3)
        assert self.MARKER in client.objects

        (run / "bc_warmstart.pending").unlink()
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(deleted=1)  # was SyncResult()
        assert self.MARKER not in client.objects and client.deleted == [self.MARKER]
        assert all(dest != f"gs://bkt/{self.MARKER}" for _, dest in manifest)
        # Done once: the next pass has nothing to do.
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult()
        assert sorted(client.objects) == ["jobs/g/run/run_manifest.json", "jobs/g/run/starter_simple/latest.zip"]

    def test_sync_directories_reports_a_pass_that_only_deleted(self, tmp_path):
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "a.zip").write_text("a")
        (tmp_path / "models" / "interrupted.zip").write_text("i")
        client = _MirrorBucket()
        manifest: dict = {}
        sync_directories("gs://bkt/run", root=str(tmp_path), client=client, manifest=manifest)
        (tmp_path / "models" / "interrupted.zip").unlink()
        again = sync_directories("gs://bkt/run", root=str(tmp_path), client=client, manifest=manifest)
        assert again == {"models": SyncResult(deleted=1)}
        assert sorted(client.objects) == ["run/models/a.zip"]

    def test_objects_the_manifest_does_not_name_are_never_deleted(self, tmp_path):
        """Another seed's logs under the same prefix, an earlier job's charts: not this pass's to remove."""
        run = self._run(tmp_path)
        others = {"jobs/g/run/charts/summary.png": b"png", "jobs/g/run/logs/train.other-seed.log": b"log"}
        client = _MirrorBucket(objects=others)
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)
        (run / "bc_warmstart.pending").unlink()
        uploader.upload_directory(str(run), "run", manifest=manifest)
        assert client.deleted == [self.MARKER] and set(others) <= set(client.objects)

    def test_without_a_manifest_nothing_is_deleted(self, tmp_path):
        """upload_tree (train_bootstrap's own upload) only ever adds."""
        run = self._run(tmp_path)
        client = _MirrorBucket()
        assert upload_tree(str(run), "gs://bkt/jobs/g/run", client=client) == 3
        (run / "bc_warmstart.pending").unlink()
        assert upload_tree(str(run), "gs://bkt/jobs/g/run", client=client) == 2
        assert client.deleted == [] and self.MARKER in client.objects

    def test_a_removal_waits_for_a_pass_that_stored_everything(self, tmp_path):
        """A manifest that is held back is older than the removal: deleting first would leave it naming a missing zip."""
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)
        # The stage promotes: a new stage's checkpoint and manifest, and the old latest.zip is removed.
        _checkpoint(run, "beginner_simple", 6400)
        (run / "starter_simple" / "latest.zip").unlink()
        client.fail = {"beginner_simple/latest.zip"}
        result = uploader.upload_directory(str(run), "run", manifest=manifest)
        assert (result.failed, result.held_back, result.deleted) == (1, 1, 0)
        # The bucket still holds the run as its stored manifest describes it.
        assert _stored_steps(client, "jobs/g/run", "starter_simple") == (3072, 3072)

        client.fail = set()
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=2, deleted=1)
        assert "jobs/g/run/starter_simple/latest.zip" not in client.objects
        assert _stored_steps(client, "jobs/g/run", "beginner_simple") == (6400, 6400)

    def test_a_file_removed_during_the_pass_is_deleted_by_the_next_one(self, tmp_path):
        """The manifest this pass uploads was copied before the removal, so the zip it names stays until the next."""
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)

        def promote():
            _checkpoint(run, "beginner_simple", 6400)
            (run / "starter_simple" / "latest.zip").unlink()

        (run / "notes.txt").write_text("changed")  # something for the pass to send, during which the stage promotes
        client.before = {"jobs/g/run/notes.txt": promote}
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=1)
        assert _stored_steps(client, "jobs/g/run", "starter_simple") == (3072, 3072)
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=2, deleted=1)
        assert "jobs/g/run/starter_simple/latest.zip" not in client.objects

    def test_a_file_written_again_is_uploaded_not_deleted(self, tmp_path):
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)
        marker = run / "bc_warmstart.pending"
        marker.unlink()
        (run / "notes.txt").write_text("x")
        client.before = {"jobs/g/run/notes.txt": lambda: marker.write_text("a second build started\n")}
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=1)
        assert client.deleted == []
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(uploaded=1)
        assert client.objects[self.MARKER] == b"a second build started\n"

    def test_a_delete_that_fails_is_reported_and_tried_again(self, tmp_path, caplog):
        """A service account that may create but not delete: the leftover stays, and the job does not fail for it."""
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)
        (run / "bc_warmstart.pending").unlink()
        client.refuse_delete = True
        with caplog.at_level("WARNING", logger="reinforcetactics.cloud.storage"):
            result = uploader.upload_directory(str(run), "run", manifest=manifest)
        assert result == SyncResult(delete_failed=1) and result.complete
        assert "1 file(s) removed from" in caplog.text and "could not be deleted" in caplog.text
        assert "403 DELETE" in caplog.text and self.MARKER in client.objects

        client.refuse_delete = False
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(deleted=1)

    def test_an_object_that_is_already_gone_counts_as_deleted(self, tmp_path):
        run = self._run(tmp_path)
        client = _MirrorBucket()
        manifest: dict = {}
        uploader = GCSUploader("bkt", "jobs/g", client=client)
        uploader.upload_directory(str(run), "run", manifest=manifest)
        (run / "bc_warmstart.pending").unlink()
        del client.objects[self.MARKER]  # removed by hand, or by another job
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult(deleted=1)
        assert uploader.upload_directory(str(run), "run", manifest=manifest) == SyncResult()
