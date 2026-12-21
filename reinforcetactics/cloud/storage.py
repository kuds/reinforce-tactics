"""Google Cloud Storage helpers for persisting training artifacts.

Training runs (the scripts under ``scripts/train/``) write models,
checkpoints, and logs to the local filesystem. On an ephemeral
runner such as a Vertex AI custom job those files vanish when the job ends, so
this module provides small, dependency-light helpers to sync the local output
directories up to a ``gs://`` location, and (:func:`download_tree`) to bring a
run back down: a resubmitted job restoring its run directory, or a copy for
analysis.

Nothing here imports ``google-cloud-storage`` at module load time; the client is
created lazily so the rest of the package (and the test suite) can import this
module without the optional dependency installed.
"""

import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# PARTIAL_SUFFIX: the suffix of a file still being written and renamed into
# place once complete (``artifacts.write_json_atomic``,
# ``rl.callbacks.save_model_atomically``). Uploads and downloads skip these: a
# sync that runs mid-write would store a truncated copy.
from reinforcetactics.experiments.artifacts import PARTIAL_SUFFIX

logger = logging.getLogger(__name__)

# Local output directories produced by the training entry points. These are all
# git-ignored at the repo root; see ``.gitignore``.
DEFAULT_OUTPUT_DIRS: tuple[str, ...] = ("models", "checkpoints", "tensorboard", "logs")

# A manifest maps (local file path, destination object name) to the file's
# (mtime, size) signature when it was last uploaded there, so repeated syncs
# can skip files that have not changed since. The destination is part of the
# key because one local file can be due at two destinations (overlapping
# synced directories); keyed by the local path alone, the first upload marked
# the second as done and it never happened.
Manifest = MutableMapping[tuple[str, str], tuple[float, int]]

# Environment variable through which scripts/cloud/vertex_train.py tells the
# training command it wraps which local directories its final sync uploads,
# and where to (``wrapper_sync_env`` writes it, ``synced_by_wrapper`` reads it).
WRAPPER_SYNC_ENV = "GCS_WRAPPER_SYNC"


class GCSUnavailableError(RuntimeError):
    """``google-cloud-storage`` is not installed, so nothing can be stored or fetched."""


@dataclass
class SyncResult:
    """What one upload pass over a directory did.

    ``failed`` counts files whose upload raised (they are retried by the next
    pass); ``held_back`` counts record files (``GCSUploader._RECORD_FILENAMES``)
    left for the next pass because a file of their directory was not stored;
    ``first_error`` names the first failed file and why. ``deleted`` counts
    objects removed because their local file was removed since it was stored,
    ``delete_failed`` those that could not be (they stay in the bucket, as
    every removed file did before the sync mirrored removals, and are tried
    again by the next pass).
    """

    uploaded: int = 0
    failed: int = 0
    held_back: int = 0
    first_error: str | None = None
    deleted: int = 0
    delete_failed: int = 0

    @property
    def complete(self) -> bool:
        """Whether everything the pass found is now in the bucket (a leftover object does not count against it)."""
        return not self.failed and not self.held_back


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Split a ``gs://bucket/prefix`` URI into ``(bucket, prefix)``.

    The returned prefix has no leading or trailing slash. Raises ``ValueError``
    for anything that is not a ``gs://`` URI with a bucket.
    """
    if not uri or not uri.startswith("gs://"):
        raise ValueError(f"Not a GCS URI (expected gs://...): {uri!r}")

    path = uri[len("gs://") :]
    bucket, _, prefix = path.partition("/")
    if not bucket:
        raise ValueError(f"GCS URI is missing a bucket name: {uri!r}")
    return bucket, prefix.strip("/")


def resolve_output_base(env: Mapping[str, str] | None = None) -> str | None:
    """Determine the GCS base URI to sync outputs to, or ``None`` if unset.

    Resolution order:

    1. ``GCS_OUTPUT_URI`` — explicit ``gs://`` location (our preferred contract).
    2. ``AIP_MODEL_DIR`` — set automatically by Vertex AI to
       ``<baseOutputDirectory>/model``; we strip the trailing ``model`` segment
       to recover the base directory.

    Returns the base URI without a trailing slash, or ``None`` when neither is
    configured (in which case callers should skip uploading).
    """
    resolved = os.environ if env is None else env

    explicit = resolved.get("GCS_OUTPUT_URI", "").strip()
    if explicit:
        return explicit.rstrip("/")

    model_dir = resolved.get("AIP_MODEL_DIR", "").strip()
    if model_dir:
        # Vertex sets AIP_MODEL_DIR = <base>/model. removesuffix keeps this
        # robust for a bucket-root base (``gs://bucket/model`` -> ``gs://bucket``)
        # and for a stray trailing slash, neither of which a blind rsplit handles.
        return model_dir.rstrip("/").removesuffix("/model")

    return None


def is_available() -> bool:
    """Return ``True`` if the ``google-cloud-storage`` package is importable."""
    try:
        from google.cloud import storage  # noqa: F401
    except Exception:  # pragma: no cover - exercised only without the dep
        return False
    return True


def require_gcs(uri: str, client: Any = None) -> tuple[str, str]:
    """``(bucket, prefix)`` of ``uri``, or raise when nothing could be stored there or read from it.

    ``ValueError`` for anything but a ``gs://`` URI with a bucket,
    :class:`GCSUnavailableError` when ``google-cloud-storage`` is missing and
    no ``client`` is injected. For callers that were told where to sync and
    must not carry on as if they had.
    """
    parsed = parse_gcs_uri(uri)
    if client is None and not is_available():
        raise GCSUnavailableError(
            f"google-cloud-storage is not installed, so {uri} cannot be reached (pip install 'reinforcetactics[cloud]')"
        )
    return parsed


class GCSUploader:
    """Uploads files and directory trees to a Google Cloud Storage bucket.

    A failed upload is logged and reported in the return value rather than
    raised, so a transient storage error never takes down a training run;
    :meth:`upload_directory` counts the failures, and it is the caller that
    decides what an incomplete sync means. A pre-built ``client`` may be
    injected (used by the tests); otherwise a client is created lazily on
    first use.
    """

    def __init__(
        self,
        bucket_name: str,
        prefix: str = "",
        credentials_file: str | None = None,
        client: Any = None,
    ):
        self.bucket_name = bucket_name
        self.prefix = prefix.rstrip("/") + "/" if prefix else ""
        self.credentials_file = credentials_file
        self._client: Any = client
        self._bucket: Any = None
        self.last_error: str | None = None  # why the last failed upload_file failed

    def _get_bucket(self) -> Any:
        """Lazily initialise the client/bucket and return the bucket handle."""
        if self._client is None:
            from google.cloud import storage

            if self.credentials_file and os.path.exists(self.credentials_file):
                self._client = storage.Client.from_service_account_json(self.credentials_file)
                logger.info("GCS client initialised from %s", self.credentials_file)
            else:
                self._client = storage.Client()
                logger.info("GCS client initialised with default credentials")
        if self._bucket is None:
            self._bucket = self._client.bucket(self.bucket_name)
        return self._bucket

    def upload_file(self, local_path: str, remote_path: str | None = None) -> str | None:
        """Upload a single file, returning its ``gs://`` URI or ``None`` on failure."""
        try:
            bucket = self._get_bucket()
            if remote_path is None:
                remote_path = os.path.basename(local_path)
            full_remote_path = f"{self.prefix}{remote_path}"
            bucket.blob(full_remote_path).upload_from_filename(local_path)
            return f"gs://{self.bucket_name}/{full_remote_path}"
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            logger.warning("Failed to upload %s to GCS: %s", local_path, e)
            return None

    def delete_file(self, remote_path: str) -> bool:
        """Delete one object under the prefix; True when it is gone (one that was not there counts)."""
        try:
            self._get_bucket().blob(f"{self.prefix}{remote_path}").delete()
        except Exception as e:
            if getattr(e, "code", None) == 404:  # google.api_core.exceptions.NotFound
                return True
            self.last_error = f"{type(e).__name__}: {e}"
            return False
        return True

    # Local lockfiles that coordinate same-machine runs must not be mirrored to GCS.
    _IGNORED_FILENAMES: frozenset[str] = frozenset({".train_bootstrap.lock", ".launcher.lock"})

    # Files that record the state of the other files of their directory:
    # train_bootstrap's run_manifest.json names the step its <stage>/latest.zip
    # holds, and the trainer saves the zip before it writes the manifest. A
    # copy of such a file in the bucket must never be ahead of the files it
    # describes (a resume would keep the evals of steps the restored
    # checkpoint never took), so upload_directory copies it before anything
    # else and uploads that copy after everything else, and only when every
    # other file of its directory is stored.
    _RECORD_FILENAMES: frozenset[str] = frozenset({"run_manifest.json"})

    def upload_directory(
        self,
        local_dir: str,
        remote_prefix: str | None = None,
        manifest: Manifest | None = None,
    ) -> SyncResult:
        """Recursively upload the files under ``local_dir`` and report what happened.

        When ``manifest`` is provided, files whose ``(mtime, size)`` signature is
        unchanged since their last upload to the same destination are skipped —
        so a periodic sync does not re-upload gigabytes of unchanged checkpoints
        every cycle. Files still being written (``PARTIAL_SUFFIX``) and local
        lockfiles are never uploaded. Record files (``_RECORD_FILENAMES``) go
        last, as they were when the pass began; one is held back for the next
        pass when a file under its directory failed to upload or was removed
        meanwhile, so a pass that is cut short or fails part-way leaves the
        bucket's record at or behind the files, never ahead of them.

        With a ``manifest`` the pass also mirrors removals: an object the
        manifest says was stored from (or restored to) a file of this
        directory is deleted once that file is gone, so a resubmitted job does
        not restore what the run deleted on purpose (train_bootstrap's
        ``bc_warmstart.pending`` marker, a promoted stage's ``latest.zip``, an
        aborted attempt's ``best_model.zip``). Only files already gone when
        the pass began are deleted, after everything else and only when the
        pass stored everything, so the bucket's records are never older than a
        removal. Objects the manifest does not name are never touched.
        """
        result = SyncResult()
        local_path = Path(local_dir)
        if not local_path.is_dir():
            return result

        def destination(file_path: Path) -> tuple[str, tuple[str, str]]:
            relative = file_path.relative_to(local_path).as_posix()
            remote_path = f"{remote_prefix}/{relative}" if remote_prefix else relative
            return remote_path, (str(file_path), f"gs://{self.bucket_name}/{self.prefix}{remote_path}")

        def is_due(key: tuple[str, str], signature: tuple[float, int] | None) -> bool:
            return manifest is None or signature is None or manifest.get(key) != signature

        def store(source: Path, file_path: Path, remote_path: str) -> bool:
            if self.upload_file(str(source), remote_path):
                result.uploaded += 1
                return True
            if not source.is_file():  # removed while it was being sent: not a storage failure
                return False
            result.failed += 1
            if result.first_error is None:
                result.first_error = f"{file_path}: {self.last_error or 'upload failed'}"
            return False

        # Before the records are copied below: a record uploaded by this pass
        # is then at least as new as every removal it is followed by.
        removed: list[tuple[str, tuple[str, str]]] = []
        for key in list(manifest or ()):
            try:
                Path(key[0]).relative_to(local_path)
            except ValueError:
                continue
            remote_path, own_key = destination(Path(key[0]))
            if own_key == key and not os.path.lexists(key[0]):
                removed.append((remote_path, key))

        files = [
            file_path
            for file_path in sorted(local_path.rglob("*"))
            if file_path.is_file()
            and not file_path.name.endswith(PARTIAL_SUFFIX)
            and file_path.name not in self._IGNORED_FILENAMES
        ]
        scratch: str | None = None
        try:
            # The records first, as they are now: whatever a file below holds by
            # the time it is uploaded, it is at least as new as this copy.
            records: list[tuple[Path, Path, tuple[float, int] | None]] = []
            for file_path in files:
                if file_path.name not in self._RECORD_FILENAMES:
                    continue
                signature = _file_signature(file_path)
                if not is_due(destination(file_path)[1], signature):
                    continue
                if scratch is None:
                    scratch = tempfile.mkdtemp(prefix="rt-gcs-sync-")
                copy = Path(scratch) / str(len(records))
                try:
                    shutil.copyfile(file_path, copy)
                except OSError:  # gone since the listing: nothing to store
                    continue
                records.append((file_path, copy, signature))

            not_stored: list[Path] = []
            for file_path in files:
                if file_path.name in self._RECORD_FILENAMES:
                    continue
                remote_path, key = destination(file_path)
                signature = _file_signature(file_path)
                if not is_due(key, signature):
                    continue
                if not file_path.is_file():
                    # Removed while this pass ran (a promoted stage's latest.zip):
                    # the record copied above may still name it.
                    not_stored.append(file_path)
                elif store(file_path, file_path, remote_path):
                    if manifest is not None and signature is not None:
                        manifest[key] = signature
                else:
                    not_stored.append(file_path)

            for file_path, copy, signature in records:
                remote_path, key = destination(file_path)
                missing = [other for other in not_stored if other.is_relative_to(file_path.parent)]
                if missing:
                    result.held_back += 1
                    logger.warning(
                        "Not uploading %s yet: %d file(s) of its directory are not stored (first: %s)",
                        file_path,
                        len(missing),
                        missing[0],
                    )
                elif store(copy, file_path, remote_path) and manifest is not None and signature is not None:
                    manifest[key] = signature
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
        if removed and manifest is not None and result.complete:
            first_error: str | None = None
            for remote_path, key in removed:
                if os.path.lexists(key[0]):  # written again meanwhile: the next pass uploads it
                    continue
                if self.delete_file(remote_path):
                    manifest.pop(key, None)
                    result.deleted += 1
                else:
                    result.delete_failed += 1
                    first_error = first_error or f"{key[1]}: {self.last_error or 'delete failed'}"
            if result.delete_failed:
                logger.warning(
                    "%d file(s) removed from %s are still in the bucket: they could not be deleted (first: %s)",
                    result.delete_failed,
                    local_dir,
                    first_error,
                )
        return result


def seed_sync_manifest(
    base_uri: str | None,
    sync_dirs: Mapping[str, str],
    restore_dirs: Mapping[str, str],
    *,
    root: str = ".",
    manifest: Manifest | None = None,
) -> Manifest:
    """Record already-restored files in ``manifest`` so sync won't re-upload them unchanged.

    Only entries whose destination URI under ``sync_dirs`` matches the exact
    ``gs://`` URI they were restored from under ``restore_dirs`` are seeded.
    If the training process later modifies a restored file, its ``(mtime, size)``
    signature changes and the next sync uploads the new copy.
    """
    seeded: Manifest = {} if manifest is None else manifest
    if not base_uri or not restore_dirs:
        return seeded
    try:
        bucket, base_prefix = parse_gcs_uri(base_uri)
    except ValueError:
        return seeded
    prefix = f"{base_prefix}/" if base_prefix else ""

    # Map resolved local path -> the gs:// URI it was restored from.
    restored_uris: dict[Path, str] = {}
    for local, r_prefix in restore_dirs.items():
        local_path = Path(os.path.join(root, local))
        if not local_path.is_dir():
            continue
        for file_path in local_path.rglob("*"):
            if (
                not file_path.is_file()
                or file_path.name.endswith(PARTIAL_SUFFIX)
                or file_path.name in GCSUploader._IGNORED_FILENAMES
            ):
                continue
            relative = file_path.relative_to(local_path).as_posix()
            remote_path = f"{r_prefix}/{relative}" if r_prefix else relative
            restored_uris[file_path.resolve()] = f"gs://{bucket}/{prefix}{remote_path}"

    if not restored_uris:
        return seeded

    for name, remote_prefix in sync_dirs.items():
        local_path = Path(os.path.join(root, name))
        if not local_path.is_dir():
            continue
        for file_path in local_path.rglob("*"):
            if (
                not file_path.is_file()
                or file_path.name.endswith(PARTIAL_SUFFIX)
                or file_path.name in GCSUploader._IGNORED_FILENAMES
            ):
                continue
            relative = file_path.relative_to(local_path).as_posix()
            remote_path = f"{remote_prefix}/{relative}" if remote_prefix else relative
            dest_uri = f"gs://{bucket}/{prefix}{remote_path}"
            if restored_uris.get(file_path.resolve()) == dest_uri:
                signature = _file_signature(file_path)
                if signature is not None:
                    seeded[(str(file_path), dest_uri)] = signature
    return seeded


def _file_signature(path: Path) -> tuple[float, int] | None:
    """Return a cheap ``(mtime, size)`` change-signature for ``path``."""
    try:
        st = path.stat()
    except OSError:  # pragma: no cover - file vanished between rglob and stat
        return None
    return (st.st_mtime, st.st_size)


def _make_uploader(
    base_uri: str | None,
    credentials_file: str | None,
    client: Any,
) -> GCSUploader | None:
    """Build a :class:`GCSUploader` for ``base_uri`` or return ``None`` to skip.

    Returns ``None`` (a no-op for callers) when ``base_uri`` is falsy. A
    destination that was given but cannot be used (not a ``gs://`` URI, or
    ``google-cloud-storage`` is missing and no client was injected) is logged
    as an error and skipped as well: the training run this is called from
    goes on. A caller that must not go on checks with :func:`require_gcs` first.
    """
    if not base_uri:
        return None
    try:
        bucket, prefix = require_gcs(base_uri, client)
    except (ValueError, GCSUnavailableError) as e:
        logger.error("Nothing is uploaded to %r: %s", base_uri, e)
        return None
    return GCSUploader(bucket, prefix, credentials_file=credentials_file, client=client)


def sync_directories(
    base_uri: str | None,
    dirs: Iterable[str] = DEFAULT_OUTPUT_DIRS,
    root: str = ".",
    credentials_file: str | None = None,
    client: Any = None,
    manifest: Manifest | None = None,
    remote_prefixes: Mapping[str, str] | None = None,
) -> dict[str, SyncResult]:
    """Upload local output directories to ``base_uri/<dir>/``.

    Each entry in ``dirs`` is uploaded (if it exists locally) to a same-named
    folder under ``base_uri``, or to ``remote_prefixes[dir]`` when given (``""``
    uploads the directory's contents straight under ``base_uri``). Returns a
    mapping of directory name to its :class:`SyncResult`, for the directories
    where a file was uploaded, failed, was held back or was deleted from the
    bucket (so an empty dict means there was nothing to do). Also empty when ``base_uri`` is falsy or cannot
    be used (see :func:`_make_uploader`; check with :func:`require_gcs` first
    to tell the two apart). Pass a shared ``manifest`` across repeated calls
    to skip unchanged files and to mirror removals (see
    :meth:`GCSUploader.upload_directory`); a file under two overlapping
    entries is uploaded to both destinations.
    """
    uploader = _make_uploader(base_uri, credentials_file, client)
    if uploader is None:
        return {}

    prefixes = remote_prefixes or {}
    results: dict[str, SyncResult] = {}
    for name in dirs:
        local_dir = os.path.join(root, name)
        if not os.path.isdir(local_dir):
            continue
        remote_prefix = prefixes.get(name, name)
        result = uploader.upload_directory(local_dir, remote_prefix=remote_prefix, manifest=manifest)
        if result.uploaded or not result.complete or result.deleted or result.delete_failed:
            results[name] = result
    return results


def upload_tree(
    local_dir: str,
    dest_uri: str | None,
    credentials_file: str | None = None,
    client: Any = None,
) -> int:
    """Upload an entire local directory tree to a ``gs://`` destination.

    Unlike :func:`sync_directories` (which maps several named top-level dirs),
    this uploads everything under ``local_dir`` to ``dest_uri``, preserving the
    relative layout. Returns the number of files uploaded — ``0`` when
    ``dest_uri`` is falsy, the directory is missing, or the destination cannot
    be used (logged as an error). Files that failed to upload are logged as
    one error naming how many and the first. Used to persist a bootstrap run
    directory (charts/, videos/, checkpoints/, …) to GCS.
    """
    uploader = _make_uploader(dest_uri, credentials_file, client)
    if uploader is None:
        return 0
    result = uploader.upload_directory(local_dir)
    if not result.complete:
        logger.error(
            "Upload of %s to %s is incomplete: %d file(s) failed, %d held back (first: %s)",
            local_dir,
            dest_uri,
            result.failed,
            result.held_back,
            result.first_error,
        )
    return result.uploaded


def download_tree(
    src_uri: str,
    local_dir: str | os.PathLike[str],
    *,
    exclude: re.Pattern[str] | None = None,
    credentials_file: str | None = None,
    client: Any = None,
) -> int:
    """Download every object under ``src_uri`` into ``local_dir``, keeping the relative layout.

    The inverse of :func:`upload_tree`: ``gs://b/p/run/a/x.json`` lands at
    ``<local_dir>/a/x.json``. Objects still being written (``PARTIAL_SUFFIX``)
    are skipped, and so is every relative path ``exclude`` matches (``search``).
    Each file is written to a ``.partial`` sibling and renamed into place, so
    a kill never leaves a truncated file behind. Returns the number of files
    downloaded, 0 only when nothing is stored under ``src_uri``. Raises
    ``ValueError`` for anything but a ``gs://`` URI and
    :class:`GCSUnavailableError` without ``google-cloud-storage`` (and no
    ``client`` injected): "there is nothing there" and "could not look" must
    not read the same to a job deciding whether to start a run over.
    """
    bucket_name, prefix = require_gcs(src_uri, client)
    if client is None:
        from google.cloud import storage

        if credentials_file and os.path.exists(credentials_file):
            client = storage.Client.from_service_account_json(credentials_file)
        else:
            client = storage.Client()
    base = f"{prefix}/" if prefix else ""
    target = Path(local_dir)
    count = 0
    for blob in client.list_blobs(bucket_name, prefix=base):
        name = str(blob.name)
        relative = name[len(base) :]
        if not relative or relative.endswith("/") or relative.endswith(PARTIAL_SUFFIX):
            continue
        if exclude is not None and exclude.search(relative):
            continue
        destination = target / relative
        # An object name like "../x" must not escape the target directory.
        if not destination.resolve().is_relative_to(target.resolve()):
            logger.warning("Skipping %s: it would land outside %s", name, target)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
        try:
            blob.download_to_filename(str(partial))
            os.replace(partial, destination)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        count += 1
    return count


def wrapper_sync_env(base_uri: str, sync_dirs: Mapping[str, str], root: str = ".") -> str:
    """Encode a wrapper's sync targets as the value of ``WRAPPER_SYNC_ENV``.

    ``sync_dirs`` maps local directories (relative to ``root``) to remote
    prefixes under ``base_uri``, the way ``sync_directories``' ``dirs`` and
    ``remote_prefixes`` do. Local paths are resolved so the child can compare
    them whatever its working directory.
    """
    dirs = {os.path.realpath(os.path.join(root, local)): prefix for local, prefix in sync_dirs.items()}
    return json.dumps({"base": base_uri.rstrip("/"), "dirs": dirs})


def synced_by_wrapper(local_dir: str | os.PathLike[str], dest_uri: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether the wrapping entrypoint's final sync uploads ``local_dir`` to ``dest_uri``.

    True only when ``WRAPPER_SYNC_ENV`` is set and one of its directories
    contains ``local_dir`` such that every file lands on the object
    ``upload_tree(local_dir, dest_uri)`` would write. The caller can then
    leave the upload to the wrapper, whose final sync runs once the child has
    exited and skips what its periodic syncs already stored; ``upload_tree``
    would re-upload the whole tree first, inside the same shutdown grace
    period.
    """
    resolved = os.environ if env is None else env
    raw = resolved.get(WRAPPER_SYNC_ENV)
    if not raw:
        return False
    try:
        spec = json.loads(raw)
        base = str(spec["base"]).rstrip("/")
        dirs = {str(local): str(prefix) for local, prefix in spec["dirs"].items()}
    except (ValueError, KeyError, TypeError, AttributeError):
        logger.warning("Ignoring malformed %s: %r", WRAPPER_SYNC_ENV, raw)
        return False

    target = Path(os.path.realpath(local_dir))
    dest = dest_uri.rstrip("/")
    for local, prefix in dirs.items():
        try:
            relative = target.relative_to(local).as_posix()
        except ValueError:
            continue
        parts = (base, prefix.strip("/"), "" if relative == "." else relative)
        if "/".join(part for part in parts if part) == dest:
            return True
    return False
