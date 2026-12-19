"""What state a bootstrap run directory is in, and how each of its stages ended: one classifier for every reader.

The seed launcher, the seed report and the analysis notebook each used to
classify a run directory, and its stages, with their own rules; the same
directory could be ``interrupted`` to one and ``completed`` or ``aborted``
to another. Here one evidence record (:func:`gather_evidence`) is classified
once (:func:`classify`), and :func:`stage_outcome` is the one rule order for
a stage. The legacy values the notebook's CSVs use are output mappings
(:func:`notebook_termination`, :func:`notebook_stage_outcome`), not second
classifiers.

A run has two questions asked of it, so :class:`RunState` answers both from
the same evidence: ``kind`` is what ``--resume-if-exists`` would do next
(the launcher), ``report_status`` is how the run ended (the report).

Stdlib only at import, like :mod:`reinforcetactics.experiments.artifacts`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reinforcetactics.experiments.artifacts import OnError, ReadIssue, read_json, read_yaml

# Run states. ``kind`` is one of the first four; ``report_status`` adds
# ``aborted`` and may be a status string this code does not know.
PENDING = "pending"
INTERRUPTED = "interrupted"
COMPLETED = "completed"
STALLED = "stalled"
ABORTED = "aborted"
DONE_STATES = frozenset({COMPLETED, STALLED})

# The ``status`` values the trainer writes to run_status.json.
STATUS_COMPLETED = "completed_curriculum"
STATUS_STALLED = "curriculum_stalled"

# Stage outcomes.
CLEARED = "cleared"
NOT_REACHED = "not_reached"
UNKNOWN = "unknown"

# The analysis notebook's runs_summary.csv / runs_per_stage.csv keep the
# values their first version wrote (older exports are still read back).
NOTEBOOK_TERMINATION = {INTERRUPTED: ABORTED, PENDING: ABORTED}
NOTEBOOK_STAGE_OUTCOME = {NOT_REACHED: "not_started"}

# Present in a run directory while its behaviour-cloning warm start is being
# built (train_bootstrap.py --build-bc, the bootstrap notebook): a run stopped
# then has no warm_start_path in its resolved_config.yaml yet. Defined here,
# where importing it costs no RL dependency.
BC_PENDING_MARKER = "bc_warmstart.pending"

_RUN_FILES = ("resolved_config.yaml", "run_manifest.json", "run_status.json")
_STAGE_FILES = ("config.json", "eval_results.json", "eval_results.jsonl")
_UNSET: Any = object()


@dataclass(frozen=True)
class RunEvidence:
    """What a run directory holds that says how far the run got."""

    status: Mapping[str, Any] | None  # run_status.json, when it is a readable object
    status_problem: str | None  # why run_status.json could not be used, when it exists but could not
    has_final_model: bool
    has_resolved_config: bool
    has_manifest: bool
    has_output: bool  # a source YAML, bootstrap_results.csv, or a stage folder with a record or eval rows

    @property
    def has_status_file(self) -> bool:
        return self.status is not None or self.status_problem is not None

    @property
    def any(self) -> bool:
        """Whether the directory holds any record of a run."""
        return self.has_status_file or self.has_resolved_config or self.has_manifest or self.has_output


@dataclass(frozen=True)
class RunState:
    """A run directory's state.

    ``kind``: pending / interrupted / completed / stalled, as the launcher
    and ``--resume-if-exists`` see it (a completed run whose final_model.zip
    is missing is ``interrupted``: a resume rebuilds it). ``report_status``:
    how the run ended, for a report (that same run is ``completed``; a legacy
    archive run with no status or manifest is ``aborted``). ``reason`` says
    which rule decided, ``problems`` what was wrong with the records.
    """

    kind: str
    report_status: str
    raw_status: str | None
    reason: str
    evidence: RunEvidence
    problems: tuple[str, ...] = ()


def source_yaml(run_dir: str | Path) -> Path | None:
    """The source config a run copied into its root (the only config a legacy run has), if any."""
    try:
        candidates = sorted(
            p
            for p in Path(run_dir).glob("*.y*ml")
            if p.suffix in (".yaml", ".yml") and not p.name.startswith("resolved_config") and not p.name.startswith(".")
        )
    except OSError:
        return None
    return candidates[0] if candidates else None


def gather_evidence(run_dir: str | Path, *, issues: list[ReadIssue] | None = None) -> RunEvidence:
    """Read what ``run_dir`` holds. An unreadable run_status.json is also appended to ``issues`` when a list is given."""
    run_dir = Path(run_dir)
    found: list[ReadIssue] = []
    status = read_json(run_dir / "run_status.json", on_error="record", expect=dict, issues=found)
    if issues is not None:
        issues.extend(found)
    has_output = (run_dir / "bootstrap_results.csv").is_file() or source_yaml(run_dir) is not None
    if not has_output:
        try:
            children = [child for child in run_dir.iterdir() if child.is_dir()]
        except OSError:
            children = []
        has_output = any((child / name).is_file() for child in children for name in _STAGE_FILES)
    return RunEvidence(
        status=status,
        status_problem=found[0].message if found else None,
        has_final_model=(run_dir / "final_model.zip").is_file(),
        has_resolved_config=(run_dir / "resolved_config.yaml").is_file(),
        has_manifest=(run_dir / "run_manifest.json").is_file(),
        has_output=has_output,
    )


def classify(evidence: RunEvidence) -> RunState:
    """The state the evidence amounts to (pure, so a remote listing can be classified the same way)."""
    problems: list[str] = []
    if evidence.status_problem:
        problems.append(f"run_status.json {evidence.status_problem}")
    raw = evidence.status.get("status") if evidence.status is not None else None
    raw = str(raw) if raw else None

    if raw == STATUS_COMPLETED:
        if evidence.has_final_model:
            return RunState(COMPLETED, COMPLETED, raw, "run_status.json: completed_curriculum", evidence, tuple(problems))
        problems.append(
            "run_status.json says completed_curriculum but final_model.zip is not here "
            "(not fetched, or lost: --resume-if-exists rebuilds it)"
        )
        reason = "run_status.json: completed_curriculum, without final_model.zip"
        kind = INTERRUPTED if evidence.has_resolved_config else PENDING
        return RunState(kind, COMPLETED, raw, reason, evidence, tuple(problems))
    if raw == STATUS_STALLED:
        return RunState(STALLED, STALLED, raw, "run_status.json: curriculum_stalled", evidence, tuple(problems))

    kind = INTERRUPTED if evidence.has_resolved_config else PENDING
    if raw is not None:
        problems.append(f"run_status.json has a status this code does not know: {raw!r}")
        return RunState(kind, raw, raw, f"run_status.json: unknown status {raw!r}", evidence, tuple(problems))
    no_status = "run_status.json is unreadable" if evidence.status_problem else "no run_status.json"
    if evidence.has_resolved_config or evidence.has_manifest:
        records = " and ".join(
            name
            for name, present in (
                ("resolved_config.yaml", evidence.has_resolved_config),
                ("run_manifest.json", evidence.has_manifest),
            )
            if present
        )
        return RunState(kind, INTERRUPTED, raw, f"{no_status}, but {records}: the run did not end", evidence, tuple(problems))
    if evidence.has_output or evidence.status_problem:
        # The legacy archive: no status, manifest or resolved config was written then, only stage output.
        reason = f"{no_status}, no run_manifest.json and no resolved_config.yaml"
        return RunState(kind, ABORTED, raw, reason, evidence, tuple(problems))
    return RunState(kind, PENDING, raw, "no run records", evidence, tuple(problems))


def classify_run(run_dir: str | Path, *, issues: list[ReadIssue] | None = None) -> RunState:
    """The state of a train_bootstrap.py run directory (a missing one is ``pending``)."""
    return classify(gather_evidence(run_dir, issues=issues))


def looks_like_run_dir(path: str | Path) -> bool:
    """Whether a directory holds any record of a bootstrap run (new or legacy layout).

    A run leaves at least one of: ``resolved_config.yaml``, its source YAML,
    ``bootstrap_results.csv``, ``run_manifest.json``, ``run_status.json``, or
    a stage folder with ``config.json`` or eval rows. A ``_groups`` or report
    folder has none of them.
    """
    path = Path(path)
    return path.is_dir() and gather_evidence(path).any


def notebook_termination(state: RunState | str) -> str:
    """``report_status`` in the analysis notebook's ``termination`` vocabulary (completed / stalled / aborted)."""
    status = state.report_status if isinstance(state, RunState) else state
    return NOTEBOOK_TERMINATION.get(status, status)


def notebook_stage_outcome(kind: str) -> str:
    """A stage outcome in the notebook's ``outcome`` vocabulary (``not_started`` for ``not_reached``)."""
    return NOTEBOOK_STAGE_OUTCOME.get(kind, kind)


def from_notebook_stage_outcome(value: str) -> str:
    """The inverse of :func:`notebook_stage_outcome`, for reading a ``runs_per_stage.csv`` back."""
    for kind, legacy in NOTEBOOK_STAGE_OUTCOME.items():
        if value == legacy:
            return kind
    return value


def stage_names(
    run_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = _UNSET,
    manifest: Mapping[str, Any] | None = _UNSET,
    fallback: Sequence[str] = (),
    issues: list[ReadIssue] | None = None,
) -> list[str]:
    """The run's stages, in curriculum order.

    From its config (``resolved_config.yaml``, else the source YAML in the
    run root), else ``run_manifest.json``, else ``fallback`` (the stage order
    of its results CSV); stage folders with a ``config.json`` that none of
    those lists go last. ``config`` / ``manifest`` take what the caller has
    already read. Otherwise the files are read here; one that cannot be used
    is recorded in ``issues`` when a list is given, else logged.
    """
    run_dir = Path(run_dir)
    policy: OnError = "record" if issues is not None else "warn"
    if config is _UNSET:
        config = read_yaml(run_dir / "resolved_config.yaml", on_error=policy, issues=issues)
        source = source_yaml(run_dir) if config is None else None
        if source is not None:
            config = read_yaml(source, on_error=policy, issues=issues)
    if manifest is _UNSET:
        manifest = read_json(run_dir / "run_manifest.json", on_error=policy, expect=dict, issues=issues)
    curriculum = (config or {}).get("curriculum")
    stages = curriculum.get("stages") if isinstance(curriculum, Mapping) else None
    names = [str(s["name"]) for s in stages or [] if isinstance(s, Mapping) and s.get("name")]
    if not names:
        listed = (manifest or {}).get("stages")
        names = [str(n) for n in listed] if isinstance(listed, list) else []
    if not names:
        names = [str(n) for n in fallback]
    try:
        children = sorted(child for child in run_dir.iterdir() if child.is_dir())
    except OSError:
        children = []
    # Stage folders the config does not list (should not happen) go last, in name order.
    names += [child.name for child in children if child.name not in names and (child / "config.json").is_file()]
    return names


def legacy_tail_outcome(rows: Sequence[Mapping[str, Any]], promotion_win_rate: Any, patience: Any) -> str | None:
    """How a finished stage with no record of its promotion ended, from its last ``patience`` evals.

    For the legacy archive only: a stage whose rows are in the run's results
    table (written when a stage ends) but which has no ``config.json`` and no
    manifest. ``cleared`` when every one of the last ``patience`` win rates
    is at or above the threshold, else ``stalled``; ``unknown`` without a
    usable threshold; None without rows.
    """
    if not rows:
        return None
    if promotion_win_rate is None:
        return UNKNOWN
    try:
        threshold = float(promotion_win_rate)
        pat = max(1, int(patience) if patience is not None else 1)
    except (TypeError, ValueError):
        return UNKNOWN
    if len(rows) < pat:
        return STALLED
    rates = [r.get("win_rate") for r in rows[-pat:]]
    passed = all(isinstance(w, (int, float)) and not isinstance(w, bool) and float(w) >= threshold for w in rates)
    return CLEARED if passed else STALLED


def stage_outcome(
    *,
    promoted: bool | None,
    has_rows: bool,
    has_progress: bool,
    later_reached: bool,
    run_status: str,
    is_stalled_stage: bool,
    hint: str | None = None,
    legacy_tail: str | None = None,
) -> tuple[str, str]:
    """``(outcome, rule)`` of one stage: cleared / stalled / interrupted / not_reached / unknown, and what decided it.

    The first rule that applies wins:

    1. ``stage_record``: the stage's own record of its promotion
       (``promoted``: its ``config.json``, else the run manifest's entry);
    2. ``csv_hint``: ``hint``, the outcome a results table already states;
    3. ``run_status``: run_status.json names this stage as the stalled one;
    4. ``no_evidence``: no eval rows and no sign of progress (``has_progress``:
       the manifest's current stage, trace folders) -- not reached;
    5. ``later_stage_reached``: a later stage was reached or the run
       completed, and the curriculum only advances past a promoted stage;
    6. ``legacy_tail_rule``: ``legacy_tail`` (:func:`legacy_tail_outcome`),
       which the caller passes only for the last reached stage of a run with
       no status and no manifest;
    7. ``run_interrupted``: the run was interrupted or aborted in this stage;
    8. ``undetermined``.
    """
    if promoted is True:
        return CLEARED, "stage_record"
    if promoted is False:
        return STALLED, "stage_record"
    if hint:
        return hint, "csv_hint"
    if is_stalled_stage:
        return STALLED, "run_status"
    if not has_rows and not has_progress:
        return NOT_REACHED, "no_evidence"
    if later_reached or run_status == COMPLETED:
        return CLEARED, "later_stage_reached"
    if legacy_tail:
        return legacy_tail, "legacy_tail_rule"
    if run_status in (INTERRUPTED, ABORTED):
        return INTERRUPTED, "run_interrupted"
    return UNKNOWN, "undetermined"
