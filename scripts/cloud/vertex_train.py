#!/usr/bin/env python3
"""Container entrypoint that runs a training command and syncs artifacts to GCS.

This is the ``ENTRYPOINT`` of the training Docker image. It runs whatever
training command it is given (everything after the script name) as a child
process, and around that run it periodically — and once more on exit — uploads
the local output directories (``models/``, ``checkpoints/``, ``tensorboard/``,
``logs/``, plus ``benchmarks/bootstrap/`` where ``train_bootstrap.py`` writes
its runs) to Google Cloud Storage. A file the command removes after it was
uploaded (or restored) is deleted there too, so the copy a resubmitted job
restores is the run as it stood. That is what makes a Vertex AI custom job
useful: the machine is torn down when the job finishes, so anything not pushed
to GCS is lost.

The destination is taken from ``GCS_OUTPUT_URI`` (preferred) or, failing that,
Vertex's ``AIP_MODEL_DIR``. When neither is set the command still runs normally
and nothing is uploaded, so the same image works locally. A destination that
is set but cannot be used (not a ``gs://`` URI, or ``google-cloud-storage`` is
missing) ends the job before the command starts: its output would be lost.

Environment variables:
    GCS_OUTPUT_URI     gs:// base for outputs (overrides AIP_MODEL_DIR).
    GCS_SYNC_INTERVAL  Seconds between periodic syncs (default 300; <=0 disables).
    GCS_SYNC_DIRS      Extra directories to sync, comma-separated. ``dir`` goes to
                       ``<base>/dir/``; ``dir=prefix`` goes to ``<base>/prefix/``;
                       ``dir=`` puts the directory's contents straight under
                       ``<base>/``. A file under two entries goes to both places.
    GCS_RESTORE_DIRS   Directories to download from the output base BEFORE the
                       command starts, comma-separated ``dir=prefix`` entries
                       (the GCS_SYNC_DIRS syntax): ``<base>/prefix/`` lands in
                       ``dir/``. Used by resubmitted seed jobs to continue
                       their run; charts/, videos/, checkpoints/, traces/ and
                       tensorboard/ are not restored. A failed restore fails
                       the job without running the command (a fresh start
                       would overwrite the stored run); a prefix with nothing
                       under it is a first submission and starts fresh. A
                       restored run whose run_manifest.json names a later
                       step than its ``<stage>/latest.zip`` holds (stored by a
                       sync that was cut short) is reported as an error in
                       the log, and the command still runs.
    GCS_CREDENTIALS    Optional path to a service-account JSON file.
    RT_LOG_LEVEL       Log level SPEC (default INFO; see reinforcetactics.logsetup).
    RT_LOG_CONTEXT     Log context from the submitter (run, seed, job). The
                       wrapper logs to
                       ``logs/vertex_train.<UTC>[.<run>-s<seed>].p<pid>.log``,
                       synced with logs/; the child inherits level and context.

The child gets ``GCS_WRAPPER_SYNC`` describing what the final sync uploads, so
``train_bootstrap.py`` can leave its run directory to that sync instead of
re-uploading every file of it (``reinforcetactics.cloud.storage.synced_by_wrapper``).

Exit codes: the command's own (128+N when signal N killed it), except
    2   the sync destination cannot be used; the command was not started.
    1   the restore failed; the command was not started.
    74  the command exited 0 but files of its output are not in GCS after the
        final sync and one retry (EX_IOERR). The log names the first.

Usage:
    python3 scripts/cloud/vertex_train.py python3 scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml

With no command, the starter curriculum runs (``_default_command``).
"""

import json
import os
import posixpath
import re
import signal
import subprocess
import sys
import threading
import zipfile
from collections.abc import Mapping
from pathlib import Path
from types import FrameType

# Make the package importable when the image is run from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from reinforcetactics import logsetup  # noqa: E402
from reinforcetactics.cloud.storage import (  # noqa: E402
    DEFAULT_OUTPUT_DIRS,
    WRAPPER_SYNC_ENV,
    GCSUnavailableError,
    SyncResult,
    download_tree,
    require_gcs,
    resolve_output_base,
    seed_sync_manifest,
    sync_directories,
    wrapper_sync_env,
)

logger = logsetup.script_logger(__file__)

DEFAULT_SYNC_INTERVAL = 300

EXIT_BAD_DESTINATION = 2
# sysexits.h EX_IOERR: the command succeeded and its output is not all stored.
EXIT_SYNC_INCOMPLETE = 74

# What a restore leaves in GCS: output a resumed run does not read.
RESTORE_EXCLUDE = re.compile(r"(^|/)(videos|charts|checkpoints|traces|tensorboard)/")

# scripts/train/train_bootstrap.py writes each run to benchmarks/bootstrap/<run_id>/
# by default, outside every DEFAULT_OUTPUT_DIRS entry, so a cancelled or
# preempted bootstrap job used to lose its whole run. The root is synced with
# an empty remote prefix: <run_id>/... lands at <base>/<run_id>/..., exactly
# where train_bootstrap's own final upload puts it, so the periodic copies and
# that final upload write the same objects rather than two copies of every
# checkpoint.
BOOTSTRAP_RUNS_DIR = "benchmarks/bootstrap"


def resolve_sync_dirs(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map each local directory to sync onto its prefix under the GCS base.

    The defaults are ``DEFAULT_OUTPUT_DIRS`` (each to a same-named folder) and
    ``BOOTSTRAP_RUNS_DIR`` (to the base itself). ``GCS_SYNC_DIRS`` adds more,
    for runs launched with a custom output directory: a comma-separated list
    of ``dir`` (uploaded to ``<base>/dir/``), ``dir=prefix`` (to
    ``<base>/prefix/``) or ``dir=`` (straight under ``<base>/``) entries. An
    entry naming a default directory replaces its prefix.
    """
    resolved = os.environ if env is None else env
    dirs = {name: name for name in DEFAULT_OUTPUT_DIRS}
    dirs[BOOTSTRAP_RUNS_DIR] = ""
    dirs.update(_parse_dir_entries(resolved.get("GCS_SYNC_DIRS", ""), "GCS_SYNC_DIRS"))
    _warn_about_overlaps(dirs)
    return dirs


def _parse_dir_entries(value: str, variable: str) -> dict[str, str]:
    """``dir``, ``dir=prefix`` and ``dir=`` entries of a comma-separated list, normalized."""
    dirs: dict[str, str] = {}
    for entry in value.split(","):
        local, sep, remote = entry.partition("=")
        local = local.strip()
        if not local:
            continue
        local = os.path.normpath(local)
        # normpath folds "a/./b" and "a/../b". What is left of "." (from
        # GCS_SYNC_DIRS=. or dir=.) means the base itself: kept as ".", it
        # became a literal path segment in every object name (jobs/<name>/./...).
        prefix = posixpath.normpath((remote if sep else local).strip().replace(os.sep, "/")).strip("/")
        if prefix == ".":
            prefix = ""
        if prefix == ".." or prefix.startswith("../"):
            logger.warning("Ignoring %s entry %r: prefix %r points above the output base", variable, entry, prefix)
            continue
        dirs[local] = prefix
    return dirs


def resolve_restore_dirs(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map each local directory to restore onto its prefix under the GCS base (``GCS_RESTORE_DIRS``).

    Same syntax as ``GCS_SYNC_DIRS`` (``dir``, ``dir=prefix``, ``dir=``); no
    defaults. scripts/train/run_seeds.py --backend vertex sets
    ``benchmarks/bootstrap/<run>=<run>``, so a resubmitted seed continues the
    run its earlier job synced.
    """
    resolved = os.environ if env is None else env
    return _parse_dir_entries(resolved.get("GCS_RESTORE_DIRS", ""), "GCS_RESTORE_DIRS")


def restore_directories(
    base_uri: str,
    restore_dirs: Mapping[str, str],
    credentials_file: str | None = None,
    client: object = None,
) -> dict[str, int]:
    """Download ``<base>/<prefix>/`` into each local directory before the training command starts.

    Charts, videos, the flattened checkpoints/ copies, traces and tensorboard
    are left out (the run does not need them to continue); the per-stage
    zips are restored, since the resume plan and the final checkpoint
    snapshot load them.
    """
    restored: dict[str, int] = {}
    for local, prefix in restore_dirs.items():
        source = f"{base_uri.rstrip('/')}/{prefix}" if prefix else base_uri.rstrip("/")
        restored[local] = download_tree(
            source, local, exclude=RESTORE_EXCLUDE, credentials_file=credentials_file, client=client
        )
    return restored


def checkpoint_behind_manifest(run_dir: str | os.PathLike[str]) -> tuple[str, int, int] | None:
    """``(stage, the manifest's step, the checkpoint's step)`` when a run's record is ahead of its checkpoint.

    train_bootstrap.py saves ``<stage>/latest.zip`` and then writes the step
    into ``run_manifest.json`` (``current.latest_timesteps``), so on disk the
    manifest is never ahead. A copy restored from GCS can be: a sync that
    uploaded the manifest and was cut short before the zip (the uploader now
    sends the manifest last; runs stored before that still exist). The resume
    then continues from the older zip while keeping the eval rows and the
    promotion state of the later steps. None when the two agree, or when
    either cannot be read (not a bootstrap run, no stage in progress).
    """
    run = Path(run_dir)
    try:
        current = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["current"]
        stage = str(current["stage"])
        recorded = int(current["latest_timesteps"])
        with zipfile.ZipFile(run / stage / "latest.zip") as archive:
            held = int(json.loads(archive.read("data"))["num_timesteps"])
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None
    return (stage, recorded, held) if held < recorded else None


def _warn_about_overlaps(dirs: Mapping[str, str]) -> None:
    """Log each synced directory that sits inside another synced directory.

    Both entries upload the shared files, each to its own prefix, so they are
    stored twice (GCS_SYNC_DIRS=benchmarks also puts every bootstrap run under
    <base>/benchmarks/bootstrap/). Allowed, since the docs promise ``dir`` goes
    to ``<base>/dir/``, but rarely what was meant.
    """
    absolute = {local: Path(os.path.abspath(local)) for local in dirs}
    for inner, inner_path in absolute.items():
        for outer, outer_path in absolute.items():
            if inner != outer and inner_path.is_relative_to(outer_path):
                logger.warning(
                    "Synced directory %s is inside %s; its files are uploaded under both %r and %r",
                    inner,
                    outer,
                    dirs[inner],
                    dirs[outer],
                )


def _default_command() -> list[str]:
    """Fallback training command when none is supplied (matches the image CMD).

    The starter curriculum: one stage of at most 500k steps (1M with its
    retry). train_bootstrap.py writes the run to ``BOOTSTRAP_RUNS_DIR/<timestamp>/``,
    which every sync uploads to ``<base>/<timestamp>/``, and turns the
    forwarded SIGTERM into a checkpoint and exit 143.
    """
    return ["python3", "scripts/train/train_bootstrap.py", "--config", "configs/ppo/maskable_ppo.yaml"]


def _sync(
    base_uri: str | None,
    credentials_file: str | None,
    lock: threading.Lock,
    manifest: dict,
    sync_dirs: Mapping[str, str],
) -> dict[str, SyncResult]:
    """Run one sync pass under ``lock`` so periodic and final syncs don't overlap.

    ``manifest`` is shared across passes so unchanged files are not re-uploaded
    and files the command removed are deleted from the bucket as well.
    ``sync_dirs`` maps local directories to remote prefixes (``resolve_sync_dirs``).
    Returns each directory's result; files that were not stored are logged as
    one error per pass (they are tried again by the next one).
    """
    with lock:
        results = sync_directories(
            base_uri,
            dirs=sync_dirs,
            credentials_file=credentials_file,
            manifest=manifest,
            remote_prefixes=sync_dirs,
        )
    uploaded = {name: result.uploaded for name, result in results.items() if result.uploaded}
    if uploaded:
        summary = ", ".join(f"{name}={count}" for name, count in uploaded.items())
        logger.info("Synced to %s (%s)", base_uri, summary)
    deleted = sum(result.deleted for result in results.values())
    if deleted:
        logger.info("Deleted %d object(s) from %s whose local files the run removed", deleted, base_uri)
    failed, held_back = _not_stored(results)
    if failed or held_back:
        first = next((result.first_error for result in results.values() if result.first_error), None)
        logger.error(
            "Sync to %s is incomplete: %d file(s) failed to upload, %d held back (first: %s)",
            base_uri,
            failed,
            held_back,
            first,
        )
    return results


def _not_stored(results: Mapping[str, SyncResult]) -> tuple[int, int]:
    """``(files that failed to upload, record files held back)`` over a pass's results."""
    return sum(r.failed for r in results.values()), sum(r.held_back for r in results.values())


def _periodic_sync_loop(
    base_uri: str,
    credentials_file: str | None,
    interval: int,
    stop_event: threading.Event,
    lock: threading.Lock,
    manifest: dict,
    sync_dirs: Mapping[str, str],
) -> None:
    """Sync every ``interval`` seconds until ``stop_event`` is set."""
    while not stop_event.wait(interval):
        try:
            _sync(base_uri, credentials_file, lock, manifest, sync_dirs)
        except Exception as e:  # pragma: no cover - background best-effort
            logger.warning("Periodic GCS sync failed: %s", e)


def main() -> int:
    # Configured here rather than at import so importing this module (the
    # tests do) leaves logging alone. No arguments of its own (they are the
    # child's command): the level comes from RT_LOG_LEVEL.
    logsetup.configure_logging(default="INFO")
    command = sys.argv[1:] or _default_command()

    base_uri = resolve_output_base()
    credentials_file = os.environ.get("GCS_CREDENTIALS") or None
    raw_interval = os.environ.get("GCS_SYNC_INTERVAL", "").strip()
    try:
        interval = int(raw_interval) if raw_interval else DEFAULT_SYNC_INTERVAL
    except ValueError:
        interval = DEFAULT_SYNC_INTERVAL
        logger.warning("GCS_SYNC_INTERVAL=%r is not a number of seconds; using %s", raw_interval, interval)
    sync_dirs = resolve_sync_dirs()

    # Ensure the output directories exist so a final sync has something to find
    # even if training stops early.
    for name in DEFAULT_OUTPUT_DIRS:
        os.makedirs(name, exist_ok=True)
    # Into logs/, which every sync uploads. Each seed of a group syncs logs/ to
    # the same prefix and the wrapper is PID 1 in every container, so the run
    # and seed from RT_LOG_CONTEXT tag the file name.
    logsetup.add_log_file("logs", "vertex_train")

    if base_uri:
        # Told where to store the output and unable to: stop before the command
        # runs for hours and leaves nothing behind (the child, promised the
        # wrapper's sync, would skip its own upload too).
        try:
            require_gcs(base_uri)
        except (ValueError, GCSUnavailableError) as e:
            logger.error("Cannot sync outputs to %r: %s; not starting the command", base_uri, e)
            return EXIT_BAD_DESTINATION
        logger.info("Output sync target: %s (every %ss) for %s", base_uri, interval, ", ".join(sync_dirs))
    else:
        logger.info("No GCS_OUTPUT_URI / AIP_MODEL_DIR set — running locally, outputs will not be uploaded.")

    # Tell the child what the final sync below will upload, so train_bootstrap
    # can leave its run directory to it rather than re-upload every file of it
    # (the periodic syncs already stored most) inside Vertex's shutdown grace
    # period. Without a sync, make sure the child sees no such promise, even
    # one inherited from an outer process.
    child_env = {key: value for key, value in os.environ.items() if key != WRAPPER_SYNC_ENV}
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    child_env.update(logsetup.child_env())  # the same level and context (run, seed, job)
    if base_uri:
        child_env[WRAPPER_SYNC_ENV] = wrapper_sync_env(base_uri, sync_dirs)

    # Restore before the child starts and before the first periodic sync: the
    # command then finds the run it continues, and nothing is uploaded over
    # the stored copy first.
    restore_dirs = resolve_restore_dirs()
    manifest: dict = {}  # shared across syncs so unchanged files aren't re-uploaded
    if restore_dirs:
        if not base_uri:
            logger.warning("GCS_RESTORE_DIRS is set but there is no output base to restore from; ignoring it")
        else:
            try:
                restored = restore_directories(base_uri, restore_dirs, credentials_file)
            except Exception as e:
                logger.error(
                    "Restoring %s from %s failed (%s); not starting the command", ", ".join(restore_dirs), base_uri, e
                )
                return 1
            logger.info("Restored from %s: %s", base_uri, ", ".join(f"{k}={v}" for k, v in restored.items()))
            for local in restore_dirs:
                behind = checkpoint_behind_manifest(local)
                if behind is not None:
                    stage, recorded, held = behind
                    logger.error(
                        "Restored %s is inconsistent: run_manifest.json says stage %r is at step %d but its latest.zip "
                        "holds step %d (a sync was cut short). The run resumes from step %d; the eval rows and "
                        "promotion state recorded after it belong to steps this checkpoint never took.",
                        local,
                        stage,
                        recorded,
                        held,
                        held,
                    )
            # Pre-seed the upload manifest with restored files so the first
            # periodic sync (and any SIGTERM final sync) uploads only files
            # newly created or modified during this session.
            seed_sync_manifest(base_uri, sync_dirs, restore_dirs, manifest=manifest)

    logger.info("Running: %s", " ".join(command))
    proc = subprocess.Popen(command, env=child_env)

    # Forward termination signals (Vertex sends SIGTERM on cancel/preemption)
    # to the training process so it can checkpoint before we do a final sync.
    # Avoid logger.* inside the signal handler (not async-signal-safe).
    def _forward(signum: int, _frame: FrameType | None) -> None:
        try:
            os.write(2, f"[vertex_train] Received signal {signum}; forwarding to training process.\n".encode())
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.send_signal(signum)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, _forward)
    signal.signal(signal.SIGINT, _forward)

    sync_lock = threading.Lock()
    stop_event = threading.Event()
    sync_thread: threading.Thread | None = None
    if base_uri and interval > 0:
        sync_thread = threading.Thread(
            target=_periodic_sync_loop,
            args=(base_uri, credentials_file, interval, stop_event, sync_lock, manifest, sync_dirs),
            daemon=True,
        )
        sync_thread.start()

    sync_incomplete = False
    try:
        returncode = proc.wait()
        # Before the final sync: if that is cut short, the log still says how the command ended.
        logger.info("Training process exited with code %s", returncode)
    finally:
        # Child has exited: ignore further termination signals so a duplicate
        # SIGTERM cannot re-enter _forward or abort the final GCS upload.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop_event.set()
        if sync_thread is not None:
            sync_thread.join(timeout=30)
        if base_uri:
            logger.info("Performing final GCS sync...")
            sync_incomplete = not _final_sync(base_uri, credentials_file, sync_lock, manifest, sync_dirs)

    # A child killed by signal N reports returncode -N; surface it as the
    # conventional 128+N so orchestration can tell a preemption (SIGTERM -> 143)
    # from a genuine non-zero failure.
    code = returncode if returncode >= 0 else 128 - returncode
    if sync_incomplete and code == 0:
        # The command succeeded and its output is not all in GCS: exit 0 would
        # report a finished job whose results are gone with the machine.
        logger.error("The command exited 0 but its output is not fully stored; exiting %s", EXIT_SYNC_INCOMPLETE)
        return EXIT_SYNC_INCOMPLETE
    return code


def _final_sync(
    base_uri: str,
    credentials_file: str | None,
    lock: threading.Lock,
    manifest: dict,
    sync_dirs: Mapping[str, str],
) -> bool:
    """The last sync, with one retry of whatever it could not store; whether everything is stored."""
    for attempt in ("final sync", "retry"):
        try:
            results = _sync(base_uri, credentials_file, lock, manifest, sync_dirs)
        except Exception as e:
            logger.error("The %s to %s failed: %s", attempt, base_uri, e)
            continue
        if _not_stored(results) == (0, 0):
            return True
    return False


if __name__ == "__main__":
    sys.exit(main())
