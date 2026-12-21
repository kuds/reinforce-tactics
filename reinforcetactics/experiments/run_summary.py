"""Read bootstrap run directories and aggregate them across seeds (the §2.1 validation report).

``scripts/eval/summarize_seeds.py`` is the CLI. Everything here reads the raw
JSON / YAML / CSV records a run leaves (no torch, no SB3), so it works on a
laptop with a Drive or GCS copy of the runs, and on the legacy archive:

* **new** run dirs (``resolved_config.yaml``, per-row gate mode, both eval
  modes, ``stage_start_timesteps`` / ``stage_end_timesteps``, retries,
  ``run_status.json`` / ``run_manifest.json``);
* **legacy** run dirs (the 109-run archive: greedy rows without a
  ``deterministic`` key, the source YAML in the run root, per-stage
  ``config.json`` without step bounds, often no ``run_status.json``);
* a bare ``bootstrap_results.csv``, and a row set of the analysis notebook's
  ``runs_per_stage.csv`` (``runs_per_stage.csv:RUN_ID``).

Every reader normalizes to :class:`RunRecord`; :func:`stage_metrics`
computes one run's per-stage numbers (defined in :data:`DEFINITIONS`, which
``summary.json`` repeats), :func:`aggregate` pools them across seeds, and
:func:`compare` sets a group against a baseline run or group.

Files are read through :mod:`.artifacts` (what cannot be used is recorded,
never raised or dropped silently) and a run's state and its stages' outcomes
come from :mod:`.run_state`, the classifier the launcher shares.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reinforcetactics.experiments import curriculum_fields, run_state
from reinforcetactics.experiments.artifacts import (
    CAPTURE_TYPES,
    END_REASONS,
    OUTCOMES,
    REWARD_COMPONENTS,
    TORN_TAIL,
    ReadIssue,
    diff_paths,
    episodes_of,
    gate_win_rate,
    read_json,
    read_jsonl,
    read_train_metrics_csv,
    read_yaml,
    write_text_atomic,
)
from reinforcetactics.experiments.retired_config import strip_retired
from reinforcetactics.experiments.seed_runs import parse_run_dir_name, steps_per_hour
from reinforcetactics.experiments.stats import describe, finite, median, paired_seat_interval, wilson_interval

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
NON_TERMINAL = tuple(c for c in REWARD_COMPONENTS if c != "terminal")
# Replicates are compared on what the curriculum runner reads
# (curriculum_fields.CONSUMED_CONFIG_FIELDS, the definition the resume guard
# and the seed group's digest use), so logging, the total_timesteps /
# algorithm labels, env.map_file / env.opponent / env.opponent_kwargs (each
# stage sets its own) and the feudal, self_play and alphazero sections (whose
# defaults and fields change with those trainers) never make two runs differ.
# Of the fields it does read, they may differ only here: the seed (what
# replicates vary) and the device (bootstrap.RESUME_NONMATERIAL_PATHS: a
# resume may change it too; this module cannot import rl, so
# tests/test_cross_version_records.py holds that tuple to this one).
REPLICATE_IGNORED = ("seed", "ppo.device")
_REPLICATE_COMPARED = curriculum_fields.CONSUMED_CONFIG_FIELDS - frozenset(REPLICATE_IGNORED)
# What replicates' own --build-bc warm starts must share (the bc_config that
# imitation.bc_config_record writes under charts/bc). Not its seed (run_seeds
# gives each seed --bc-seed <seed>), nor its curriculum_config (the --config
# path; what the run read of it is the resolved config).
BC_BUILD_SETTINGS = ("n_epochs", "batch_size", "learning_rate", "end_turn_weight", "val_fraction")
# The build's two records under charts/bc that hold its bc_config.
BC_BUILD_RECORDS = ("scenario_stats.json", "bc_training_stats.json")
# Of each scenario in scenario_stats.json (not the --bc-scenarios path: the
# file may be gone, or have been edited since). Only what
# imitation.save_bc_diagnostics records: a scenario's max_turns, enabled_units,
# fog_of_war, demonstrator_player, weight and stochastic_tiebreak are not
# recorded, so a build that differs only there is not seen.
BC_SCENARIO_SETTINGS = ("name", "demonstrator", "opponent", "map_file", "n_episodes")
# A legacy record (written before the eval-gate change) that does not set
# these meant the historical values (see bootstrap.LEGACY_RECORD_DEFAULTS).
LEGACY_EVAL_DEFAULTS = {"eval_deterministic": True, "eval_both_modes": False}
# Merge dates of the fixes a pre-change baseline lacks (docs/REVIEW_full_2026-09-26.md status table).
EVAL_GATE_CHANGE_DATE = "2026-09-27"
MAX_STEPS_TRUNCATE_FLAG = 0.05

DEFINITIONS: dict[str, str] = {
    "status": "How the run ended (run_state.classify_run): completed / stalled from run_status.json; interrupted when "
    "there is no usable run_status.json but a resolved config or run manifest; aborted for an archive run with "
    "stage output only; pending with no records at all.",
    "outcome": "How a stage ended: cleared / stalled / interrupted / not_reached / unknown. outcome_source names the "
    "rule that decided (run_state.stage_outcome, the first that applies): stage_record (the stage's config.json, else "
    "the run manifest's entry); csv_hint (a results table states it); run_status (run_status.json names it as the "
    "stalled stage); no_evidence (no eval rows and no sign of progress: not reached); later_stage_reached (a later "
    "stage was reached or the run completed, so it was cleared); legacy_tail_rule (the last stage of an archive run "
    "without status or manifest: cleared when its last `patience` evals are all at or above the threshold, else "
    "stalled); run_interrupted; undetermined.",
    "unreadable_artifacts": "Records of the run that could not be used (a torn JSON file, a YAML that does not parse, a "
    "bad line of an eval journal). They are left out, named in the run's notes and flagged unreadable_artifact. A "
    "journal's last line cut short by a kill is a note only.",
    "final_row": "The stage's last eval row by (attempt, timesteps). For a cleared stage it is the promoting eval: "
    "gate-selected, so its win rate is biased upward near the threshold ('at gate').",
    "stochastic / greedy W/D/L": "From the final row: the row's own counts when its 'deterministic' flag is the "
    "requested mode, else its other_mode counts when those are, else missing. A row without 'deterministic' "
    "(legacy) is greedy. Rates carry a two-sided interval at --confidence, computed as ci_method says.",
    "window": "Pooled counts of the last `patience` rows of the last attempt (secondary).",
    "seat1_win_rate / seat2_win_rate": "The final row's by_seat win rates in its gate mode: the agent moving first "
    "/ second. None for a seat the eval did not play.",
    "steps_to_promotion": "Cleared stages: stage_end_timesteps - stage_start_timesteps (every attempt; exact). "
    "Without recorded step bounds (legacy records, a stage cut short): the last eval row's timesteps minus the "
    "previous reached stage's cum_steps_end; for the first stage, minus the first row's timesteps less one "
    "eval_freq (0 when eval_freq is unknown). Approximate, marked '~'. Stalled or interrupted stages report "
    "trained_steps instead, marked censored.",
    "cum_steps_end": "Cumulative env steps when the stage ended (stage_end_timesteps, else its last eval row).",
    "retries": "retries_used from the stage record; legacy runs had no retry feature (0).",
    "skip_ahead": "Cleared with steps_to_promotion <= patience * eval_freq: the carried-in policy passed the gate "
    "almost at once.",
    "captures_per_ep": "The agent's captures by structure type per episode in the final row's gate-mode eval.",
    "opponent_captures_per_ep": "Structures the opponent seized per episode (neutral / the agent's), new logging only.",
    "reward_per_ep": "reward_components / episodes of the final row (gate mode); any eval row whose components "
    "do not sum to its avg_reward is flagged (reward_sum_mismatch).",
    "shaping_share_abs": "(|A|+|S|+|I|) / (|A|+|S|+|I|+|T|) from the final row's eval-level sums of the action (A), "
    "shaping_delta (S), invalid_penalty (I) and terminal (T) components. Headline; archive-comparable.",
    "shaping_share_signed": "(A+S+I) / (A+S+I+T); None when |A+S+I+T| < 1 per episode.",
    "reward_per_ep_turn_penalty": "The turn penalty per episode, part of the action component: the final row's "
    "action_counts.end_turn x the stage's reward_config.turn_penalty / episodes (0 when unset on today's code; "
    "None for an archive run that does not record it).",
    "dense_share_abs": "|A-P| / (|A-P|+|T|) from the final row's eval-level sums: the action component without "
    "the turn penalty P, against the terminal. Leaves out the clock cost, the potential term (its undiscounted "
    "eval sum drifts with episode length) and the invalid penalty (docs/validation_run_config.md §1). None "
    "without action_counts.",
    "episode_abs_share": "The abs share from per-episode magnitudes (reward_components_abs; new logging only).",
    "by_outcome": "Non-terminal, terminal and total return per episode for wins / draws / losses "
    "(reward_components_by_outcome; new logging only).",
    "draw_return_per_ep": "Mean return of the final row's draws without the potential term: terminal + action + "
    "invalid penalty per draw (reward_components_by_outcome). The undiscounted eval sum of the potential term "
    "carries -(1-gamma)*sum(Phi), which drifts with game length and sign of Phi, so it is left out "
    "(docs/validation_run_config.md section 1). Rows without per-outcome components (legacy) only give whole-episode "
    "returns, potential term included (draw_return_has_potential).",
    "draw_return_raw_per_ep": "The same with the potential term (shaping_delta) included: the full episode return.",
    "draw_breakeven": "A draw returns >= 0 on average, measured by draw_return_per_ep (the potential term left out "
    "where the row allows); for legacy rows, when even the lowest possible draw total (the row's total return "
    "minus its largest wins+losses episode returns) is >= 0. Counted over every eval row of the stage.",
    "end_reason_rates": "end_reasons / episodes of the final row.",
    "flat_truncated_rate": "Share of decision points whose flat_discrete table was cut to max_flat_actions (final row).",
    "peak_gate_wr": "The stage record's peak_win_rate, else the highest gate (or plain) win rate of its rows.",
    "eval_resampled": "eval_seed varies within one attempt (resample_eval_seeds, as in the archive).",
    "steps_per_hour": "Median of delta-timesteps / delta-wall-time over consecutive rows of one session "
    "(gaps under 1 h); legacy fallback: stage records' created_at.",
    "eval_share": "Sum of the rows' eval_seconds over the wall time they span (new logging only).",
    "eval_agent_steps_per_s": "Eval throughput: sum of the rows' episode lengths / sum of their eval_seconds "
    "(agent steps per second; rows that also ran the other mode are left out, their lengths cover one mode). "
    "Compare with the compute model's 675/s (270 serial x 2.5).",
    "train_steps_per_s": "Training throughput between consecutive rows of one session: sum of delta-timesteps / "
    "sum of (delta-wall_time - the later row's eval_seconds); PPO updates included, evals excluded. Compare with "
    "the compute model's 1000/s. TensorBoard's time/fps mixes both in.",
    "active_h": "Hours the run's processes ran: the group manifest's sessions (started_at to ended_at; a session "
    "with no ended_at, whose launcher or VM died, to its last eval row before the next session's start) when given, "
    "else the eval rows' wall_time span with each gap longer than 3x the run's median gap counted as 3x the "
    "median (a pause between sessions is not training). wall_clock_h is the plain first-to-last span.",
    "seed_sensitive": "A stage at least one seed cleared and at least one seed stalled on.",
    "units_built_per_ep": "Total units recruited per episode in the final row's gate-mode eval (warrior_share is W / total).",
    "combat_per_ep": "Per-episode kills, units_lost, damage_dealt, damage_taken, and counter_kills from the final row's combat_stats.",
    "seize_available_rate": "Share of agent decision steps where a seize action was legal (final row).",
    "passive_turn_rate": "Share of agent turns ended immediately with no valid non-end action despite >1 legal action (final row).",
    "policy_health": "Single-pass policy confidence and value calibration diagnostics from the final row (mean_norm_entropy, greedy_disagreement_rate, value_mae, value_bias).",
    "policy_value_target": "What policy_value_mae / policy_value_bias compared V(s0) with: the episode's 'discounted' "
    "return (what the critic is trained on), its 'undiscounted' return (every row written before the evaluator "
    "recorded value_target), or 'mixed'. Numbers with different targets are not comparable; where a stage's runs, or "
    "one run's stages, differ the report flags value_target_mixed.",
    "train_metrics": "Per-stage PPO optimization diagnostics aggregated from train_metrics.csv (approx_kl, clip_fraction, "
    "explained_variance, value_loss, entropy_loss, ent_coef). The mean / max / last are over the finite values; "
    "nonfinite_rollouts counts the rollouts with a NaN or inf in any train/* column (a diverged update) and "
    "first_nonfinite_timesteps is where they start (flag train_diverged).",
    "held_out_evals": "Frozen checkpoint evaluations (checkpoint_eval*.json) matched against at-gate win rates by stage.",
    "ci_method": "Confidence interval method for stochastic / greedy win rates: 'paired_seat_bonferroni_wilson' when "
    "pair_seat_seeds is enabled across >=2 seats and the mode's per-seat counts are known (recorded, or for an "
    "other_mode written before it recorded them, rebuilt from its per-seat win rates), else two-sided 'wilson' on "
    "the pooled counts.",
    "nonfinite_values": "Keys of a run or stage whose value was NaN or infinite in the records (a diverged value "
    "head, say); they are reported as missing (null) and flagged nonfinite_value.",
    "resume_rollbacks": "The resumes that found run_manifest.json ahead of the stage's latest.zip (a sync cut short) "
    "and rolled back to the checkpoint: the trainer dropped the steps and eval rows recorded after it and ran them "
    "again (run_manifest.json resume_rollbacks). rollback_count counts them (an entry that cannot be read still "
    "counts); rollback_steps_dropped (manifest step - checkpoint step) and rollback_evals_dropped add up the entries "
    "that record them. Flagged resume_rollback; the report's resumes column reads e.g. '2 (1 rolled back)'.",
}

# Per-stage numbers pooled across seeds (per_stage.csv / the across-seed table).
AGG_METRICS: tuple[str, ...] = (
    "steps_to_promotion",
    "trained_steps",
    "cum_steps_end",
    "retries",
    "stoch_win_rate",
    "stoch_draw_rate",
    "stoch_loss_rate",
    "greedy_win_rate",
    "greedy_draw_rate",
    "greedy_loss_rate",
    "window_stoch_win_rate",
    "window_greedy_win_rate",
    "seat1_win_rate",
    "seat2_win_rate",
    "peak_gate_wr",
    "captures_per_ep_tower",
    "captures_per_ep_building",
    "captures_per_ep_hq",
    "captures_per_ep_total",
    "opponent_captures_per_ep_neutral",
    "opponent_captures_per_ep_owned",
    "units_built_per_ep",
    "warrior_share",
    "kills_per_ep",
    "units_lost_per_ep",
    "damage_dealt_per_ep",
    "damage_taken_per_ep",
    "counter_kills_per_ep",
    "seize_available_rate",
    "passive_turn_rate",
    "ep_mean_own_units",
    "ep_mean_gold_banked",
    "policy_norm_entropy",
    "policy_greedy_disagreement",
    "policy_value_mae",
    "policy_value_bias",
    "train_approx_kl_mean",
    "train_approx_kl_max",
    "train_explained_variance_last",
    "train_ent_coef_last",
    "reward_per_ep_action",
    "reward_per_ep_shaping_delta",
    "reward_per_ep_invalid_penalty",
    "reward_per_ep_terminal",
    "reward_per_ep_turn_penalty",
    "shaping_share_abs",
    "shaping_share_signed",
    "dense_share_abs",
    "episode_abs_share",
    "draw_return_per_ep",
    "draw_return_raw_per_ep",
    "end_reason_rate_hq_capture",
    "end_reason_rate_elimination",
    "end_reason_rate_max_turns_draw",
    "end_reason_rate_max_steps_truncate",
    "end_reason_rate_resign",
    "flat_truncated_rate",
    "steps_per_hour",
    "eval_share",
    "eval_agent_steps_per_s",
    "train_steps_per_s",
)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class StageRecord:
    name: str
    index: int
    settings: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    rows_source: str | None = None
    outcome_hint: str | None = None
    # What the run manifest's completed entry says, for a stage whose own record does not.
    manifest_promoted: bool | None = None
    # Progress without eval rows: the manifest's current stage, or trace folders.
    has_progress: bool = False


@dataclass
class RunRecord:
    run_id: str
    path: str
    layout: str
    status: str
    seed: int | None = None
    group: str | None = None
    git: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] | None = None
    config_source: str | None = None
    run_status: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    stages: list[StageRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # What the readers could not use (each is also a note).
    issues: list[ReadIssue] = field(default_factory=list)
    state: run_state.RunState | None = None
    train_metrics: list[dict[str, Any]] = field(default_factory=list)
    held_out_evals: list[dict[str, Any]] = field(default_factory=list)
    # Set by build_summary when two runs would share a label (the same seed).
    label_override: str | None = None

    @property
    def label(self) -> str:
        if self.label_override:
            return self.label_override
        return f"s{self.seed}" if self.seed is not None else self.run_id


def _num(value: Any) -> Any:
    """A CSV cell as int / float / bool / None (empty), else the string."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    if text in ("True", "False", "true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else None


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for raw in reader:
            row = {}
            for key, cell in raw.items():
                key = (key or "").replace("\\_", "_").strip()
                # Python accepts underscores and leading zeros in numeric strings,
                # including ordinary timestamp run IDs such as 20261128_100003.
                value = (cell or None) if key in ("run_id", "stage", "stage_name") else _num(cell)
                if value is not None:
                    row[key] = value
            rows.append(row)
    return rows


def _read_held_out_evals(run_dir: Path, issues: list[ReadIssue]) -> list[dict[str, Any]]:
    """Discover held-out ``checkpoint_eval`` JSON reports under ``run_dir`` and ``run_dir/evals``."""
    candidates: list[Path] = sorted(run_dir.glob("checkpoint_eval*.json"))
    evals_dir = run_dir / "evals"
    if evals_dir.is_dir():
        candidates.extend(sorted(evals_dir.glob("*.json")))
    reports: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        data = read_json(path, on_error="record", issues=issues)
        if (
            isinstance(data, dict)
            and isinstance(data.get("stages"), list)
            and ("checkpoint_sha256" in data or "episodes_per_seat" in data)
        ):
            report = dict(data)
            report["_source_file"] = str(path.relative_to(run_dir))
            reports.append(report)
    return reports


def _stage_settings(stage: Mapping[str, Any], config: Mapping[str, Any] | None) -> dict[str, Any]:
    """A stage's identity and gate from a raw config (resolved or source YAML), with env / eval defaults applied."""
    config = config or {}
    env = config.get("env") or {}
    ev = config.get("eval") or {}
    max_turns = stage.get("max_turns") if stage.get("max_turns") is not None else env.get("max_turns")
    n_eval = stage.get("n_eval_episodes") if stage.get("n_eval_episodes") is not None else ev.get("n_eval_episodes")
    return {
        "map_file": stage.get("map_file"),
        "opponent": stage.get("opponent"),
        "opponent_kwargs": stage.get("opponent_kwargs") or {},
        "eval_opponent": stage.get("eval_opponent"),
        "eval_opponent_kwargs": stage.get("eval_opponent_kwargs") or {},
        "seat_aggregate": stage.get("eval_seat_aggregate") or ev.get("seat_aggregate", "mean" if config else None),
        "max_turns": max_turns,
        "promotion_win_rate": stage.get("promotion_win_rate"),
        "patience": stage.get("patience"),
        "max_timesteps": stage.get("max_timesteps"),
        "n_eval_episodes": n_eval,
        "eval_freq": ev.get("eval_freq"),
    }


def _apply_identity(settings: dict[str, Any], logged: Mapping[str, Any]) -> None:
    """Accept either run JSON records or the equivalent columns of a results CSV."""
    for key in ("opponent", "eval_opponent", "seat_aggregate"):
        if logged.get(key) is not None:
            settings[key] = logged[key]
    for key in ("opponent_kwargs", "eval_opponent_kwargs"):
        if key in logged:
            value = logged[key]
            settings[key] = json.loads(value) if isinstance(value, str) else (value or {})


def _effective_identity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Archived runs evaluated the training opponent with its training kwargs."""
    training = settings.get("opponent")
    kwargs = settings.get("opponent_kwargs") or {}
    override = settings.get("eval_opponent")
    return {
        "opponent": training,
        "opponent_kwargs": kwargs,
        "eval_opponent": override or training,
        "eval_opponent_kwargs": (settings.get("eval_opponent_kwargs") or {}) if override else kwargs,
        "seat_aggregate": settings.get("seat_aggregate"),
    }


def _apply_record_settings(settings: dict[str, Any], record: Mapping[str, Any]) -> None:
    """Fill a stage's settings from its config.json (what actually ran), keeping config values it lacks."""
    env_cfg = record.get("env_config") or {}
    extra = record.get("extra") or {}
    if record.get("map_file") or env_cfg.get("map_file"):
        settings["map_file"] = env_cfg.get("map_file") or record.get("map_file")
    if record.get("opponent"):
        settings["opponent"] = record.get("opponent")
    if "opponent_kwargs" in env_cfg:
        settings["opponent_kwargs"] = env_cfg.get("opponent_kwargs") or {}
    _apply_identity(settings, extra)
    if env_cfg.get("max_turns") is not None:
        settings["max_turns"] = env_cfg.get("max_turns")
    for key in ("promotion_win_rate", "patience", "max_timesteps", "n_eval_episodes", "eval_freq"):
        if extra.get(key) is not None:
            settings[key] = extra[key]


def _issue_text(issue: ReadIssue, run_dir: str | Path) -> str:
    """A read issue as a note of its run: the path relative to the run directory."""
    try:
        relative = Path(issue.path).relative_to(run_dir).as_posix()
    except ValueError:
        return str(issue)
    return str(ReadIssue(relative, issue.line_no, issue.kind, issue.message))


def _results_csv_rows(path: Path, issues: list[ReadIssue]) -> list[dict[str, Any]]:
    """The rows of a run's ``bootstrap_results.csv``; one that cannot be read is an issue and gives no rows."""
    if not path.is_file():
        return []
    try:
        return _read_csv_rows(path)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        issues.append(ReadIssue(str(path), None, "unreadable", f"cannot be read ({type(exc).__name__}: {exc})"))
        return []


def read_run_dir(run_dir: str | Path) -> RunRecord:
    """Read a train_bootstrap.py / notebook run directory (new or legacy layout).

    A record that cannot be used (a torn JSON file, a YAML that does not
    parse, a bad line of a journal) is left out, never raised: it is in the
    record's ``issues`` and ``notes``, so one damaged run does not stop a
    report over many. The run's state is :func:`run_state.classify_run`'s.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"not a run directory: {run_dir}")
    notes: list[str] = []
    issues: list[ReadIssue] = []
    config = read_yaml(run_dir / "resolved_config.yaml", on_error="record", issues=issues)
    config_source = "resolved_config.yaml" if config is not None else None
    if config is None:
        source_yaml = run_state.source_yaml(run_dir)
        if source_yaml is not None:
            config = read_yaml(source_yaml, on_error="record", issues=issues)
            config_source = source_yaml.name if config is not None else None
    status_issues: list[ReadIssue] = []
    state = run_state.classify_run(run_dir, issues=status_issues)
    run_status = dict(state.evidence.status or {})
    manifest = read_json(run_dir / "run_manifest.json", on_error="record", expect=dict, default={}, issues=issues)
    csv_rows: dict[str, list[dict[str, Any]]] = {}
    csv_order: list[str] = []
    for row in _results_csv_rows(run_dir / "bootstrap_results.csv", issues):
        name = str(row.get("stage", ""))
        if name not in csv_rows:
            csv_order.append(name)
        csv_rows.setdefault(name, []).append(row)

    config_stages = [s for s in ((config or {}).get("curriculum") or {}).get("stages") or [] if isinstance(s, dict)]
    names = run_state.stage_names(run_dir, config=config, manifest=manifest, fallback=csv_order)
    by_name = {str(s.get("name")): s for s in config_stages}
    completed = {
        str(entry["stage"]): entry
        for entry in (manifest.get("completed") or [])
        if isinstance(entry, Mapping) and entry.get("stage")
    }
    current = manifest.get("current") if isinstance(manifest.get("current"), Mapping) else {}

    stages: list[StageRecord] = []
    seed = config.get("seed") if config_source == "resolved_config.yaml" and config else None
    git: dict[str, Any] = {}
    for index, name in enumerate(names):
        stage_dir = run_dir / name
        record = read_json(stage_dir / "config.json", on_error="record", expect=dict, issues=issues)
        settings = _stage_settings(by_name.get(name, {}), config)
        extra: dict[str, Any] = {}
        meta: dict[str, Any] = {}
        if record is not None:
            _apply_record_settings(settings, record)
            extra = dict(record.get("extra") or {})
            meta = dict(record.get("meta") or {})
            if seed is None and record.get("seed") is not None:
                seed = record.get("seed")
            if not git and meta.get("git"):
                git = dict(meta["git"])
            settings["reward_config"] = (record.get("env_config") or {}).get("reward_config")
        rows: list[dict[str, Any]] = []
        source: str | None = None
        results_path = stage_dir / "eval_results.json"
        results = read_json(results_path, on_error="record", expect=list, issues=issues)
        if results is not None:
            rows, source = [r for r in results if isinstance(r, dict)], "eval_results.json"
            if len(rows) != len(results):
                dropped = len(results) - len(rows)
                issues.append(
                    ReadIssue(str(results_path), None, "wrong_type", f"{dropped} row(s) that are not objects left out")
                )
        else:
            jsonl = read_jsonl(stage_dir / "eval_results.jsonl", on_error="record", issues=issues)
            if jsonl:
                rows, source = jsonl, "eval_results.jsonl"
            elif csv_rows.get(name):
                rows, source = csv_rows[name], "bootstrap_results.csv"
        if rows:
            _apply_identity(settings, rows[-1])
            settings["map_file"] = settings.get("map_file") or rows[-1].get("map_file")
        promoted = (completed.get(name) or {}).get("promoted")
        stages.append(
            StageRecord(
                name=name,
                index=index,
                settings=settings,
                extra=extra,
                meta=meta,
                rows=rows,
                rows_source=source,
                manifest_promoted=promoted if isinstance(promoted, bool) else None,
                has_progress=current.get("stage") == name or bool(_stage_trace_steps(stage_dir)),
            )
        )
    if seed is None and config is not None and config.get("seed") is not None:
        seed = config.get("seed")
        notes.append("seed taken from the source YAML")
    layout = "new" if config_source == "resolved_config.yaml" else "legacy"
    if layout == "legacy" and any("deterministic" in r for s in stages for r in s.rows):
        layout = "new"
    parsed = parse_run_dir_name(run_dir.name)
    train_metrics = read_train_metrics_csv(run_dir / "train_metrics.csv", issues=issues)
    held_out_evals = _read_held_out_evals(run_dir, issues)
    # run_status.json's own problem is in state.problems, in words; the other issues follow.
    notes += state.problems
    notes += [_issue_text(issue, run_dir) for issue in issues]
    return RunRecord(
        run_id=run_dir.name,
        path=str(run_dir),
        layout=layout,
        status=state.report_status,
        seed=int(seed) if isinstance(seed, (int, float)) and not isinstance(seed, bool) else None,
        group=parsed[0] if parsed else None,
        git=git,
        config=config,
        config_source=config_source,
        run_status=run_status,
        manifest=manifest,
        stages=stages,
        notes=notes,
        issues=status_issues + issues,
        state=state,
        train_metrics=train_metrics,
        held_out_evals=held_out_evals,
    )


def read_results_csv(path: str | Path) -> RunRecord:
    """A run known only from its ``bootstrap_results.csv`` (no config, no stage records)."""
    path = Path(path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _read_csv_rows(path):
        grouped.setdefault(str(row.get("stage", "")), []).append(row)
    names = list(grouped)
    stages = []
    for index, name in enumerate(names):
        rows = grouped[name]
        first = rows[0]
        hint = "cleared" if index < len(names) - 1 else None
        if hint is None and rows and isinstance(rows[-1].get("gate_passed"), bool):
            hint = "cleared" if rows[-1]["gate_passed"] else "unknown"
        settings = {"map_file": first.get("map_file")}
        _apply_identity(settings, first)
        stages.append(
            StageRecord(
                name=name,
                index=index,
                settings=settings,
                rows=rows,
                rows_source="bootstrap_results.csv",
                outcome_hint=hint or "unknown",
            )
        )
    run_id = path.parent.name or path.stem
    return RunRecord(
        run_id=run_id,
        path=str(path),
        layout="csv",
        status="unknown",
        stages=stages,
        notes=["bootstrap_results.csv only: no config, stage records or run status"],
    )


def read_runs_per_stage(path: str | Path, run_id: str) -> RunRecord:
    """One run's rows of the analysis notebook's ``runs_per_stage.csv`` (final / peak win rates, outcome)."""
    path = Path(path)
    rows = [r for r in _read_csv_rows(path) if str(r.get("run_id")) == str(run_id)]
    if not rows:
        raise ValueError(f"{path} has no rows for run_id {run_id!r}")
    stages = []
    for index, r in enumerate(rows):
        kwargs = {
            key: r[col]
            for key, col in (
                ("max_actions", "opponent_max_actions"),
                ("p_hard", "opponent_p_hard"),
                ("easy", "opponent_easy"),
                ("hard", "opponent_hard"),
            )
            if r.get(col) is not None
        }
        identity = {"opponent_kwargs": kwargs}
        _apply_identity(identity, r)
        outcome = str(r.get("outcome") or "unknown")
        # Only the stage's last eval survives in this table (its win rate,
        # greedy for the archive); a stand-in row carries it.
        final_row = {
            "timesteps": r.get("last_step"),
            "win_rate": r.get("final_win_rate"),
            "avg_reward": r.get("final_avg_reward"),
            "avg_turns": r.get("final_avg_turns"),
        }
        stages.append(
            StageRecord(
                name=str(r.get("stage_name")),
                index=index,
                settings={
                    "map_file": r.get("map_file"),
                    **identity,
                    "max_turns": r.get("max_turns"),
                    "promotion_win_rate": r.get("promotion_win_rate"),
                    "patience": r.get("patience"),
                    "max_timesteps": r.get("max_timesteps"),
                    "n_eval_episodes": r.get("n_eval_episodes"),
                },
                rows=[final_row] if r.get("final_win_rate") is not None else [],
                rows_source="runs_per_stage.csv",
                outcome_hint=run_state.from_notebook_stage_outcome(outcome),
                extra={"peak_win_rate": r.get("peak_win_rate"), "steps_in_stage": r.get("steps_in_stage")},
            )
        )
    return RunRecord(
        run_id=str(run_id),
        path=f"{path}:{run_id}",
        layout="runs_per_stage",
        status="unknown",
        seed=None,
        stages=stages,
        notes=["runs_per_stage.csv: final and peak win rates only (greedy for archive runs); steps approximate"],
    )


def read_run(spec: str | Path) -> RunRecord:
    """A run dir, a ``bootstrap_results.csv``, or ``runs_per_stage.csv:RUN_ID``."""
    text = str(spec)
    base, sep, run_id = text.rpartition(":")
    if sep and base.endswith(".csv") and run_id and Path(base).is_file():
        return read_runs_per_stage(base, run_id)
    path = Path(text)
    if path.is_file() and path.suffix == ".csv":
        return read_results_csv(path)
    return read_run_dir(path)


# ---------------------------------------------------------------------------
# Per-stage metrics of one run
# ---------------------------------------------------------------------------


def _sorted_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(rows, key=lambda r: (int(r.get("attempt") or 0), int(r.get("timesteps") or 0)))


def _row_mode_source(row: Mapping[str, Any] | None, *, stochastic: bool) -> Mapping[str, Any] | None:
    """Return the mapping (``row`` itself or ``row['other_mode']``) matching ``stochastic``."""
    if not row:
        return None
    want_det = not stochastic
    gate_det = row.get("deterministic", True)
    if gate_det is None:
        gate_det = True
    if bool(gate_det) == want_det:
        return row
    other = row.get("other_mode")
    if isinstance(other, Mapping) and bool(other.get("deterministic")) == want_det:
        return other
    return None


def row_counts(row: Mapping[str, Any] | None, *, stochastic: bool) -> dict[str, Any] | None:
    """W/D/L of ``row`` in the requested mode (the row's own, else its other_mode's), or None.

    A row without ``deterministic`` is a legacy (greedy) row.
    """
    source = _row_mode_source(row, stochastic=stochastic)
    if source is None:
        return None
    wins, losses, draws, episodes = (source.get(k) for k in ("wins", "losses", "draws", "episodes"))
    if episodes is None and wins is not None and losses is not None and draws is not None:
        episodes = int(wins) + int(losses) + int(draws)
    if draws is None and wins is not None and losses is not None and episodes is not None:
        draws = int(episodes) - int(wins) - int(losses)
    if losses is None and wins is not None and draws is not None and episodes is not None:
        losses = int(episodes) - int(wins) - int(draws)
    win_rate = source.get("win_rate")
    if not finite([win_rate]) and wins is not None and episodes:
        # No rate recorded, or a NaN / inf one: the counts are the record.
        win_rate = int(wins) / int(episodes)
    if win_rate is None:
        return None
    out: dict[str, Any] = {"wins": wins, "draws": draws, "losses": losses, "episodes": episodes, "win_rate": float(win_rate)}
    if episodes:
        out["draw_rate"] = int(draws) / int(episodes) if draws is not None else None
        out["loss_rate"] = int(losses) / int(episodes) if losses is not None else None
    else:
        out["draw_rate"] = source.get("draw_rate")
        out["loss_rate"] = source.get("loss_rate")
    return out


def _as_count(value: Any) -> int | None:
    """``value`` as a whole, non-negative count; None when it is not one (a bool, a fraction, NaN)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0 or abs(value - round(value)) > 1e-6:
        return None
    return int(round(value))


def _seat_counts(source: Mapping[str, Any] | None, gate_row: Mapping[str, Any] | None) -> list[tuple[int, int]] | None:
    """``(wins, episodes)`` per seat of one eval mode, for :func:`stats.paired_seat_interval`; None when unknown.

    ``source`` is the row or its ``other_mode`` (:func:`_row_mode_source`).
    Its ``by_seat`` counts are used when recorded. An ``other_mode`` written
    before it carried them has only ``win_rate_by_seat``: the other mode ran
    the gate eval's seeds, so each seat played the gate row's episodes for
    that seat (else an even split), and wins are rate x episodes. The rebuilt
    counts are used only when they are whole numbers that add up to the
    mode's own totals.
    """
    if not isinstance(source, Mapping):
        return None
    by_seat = source.get("by_seat")
    if isinstance(by_seat, Mapping):
        counts = []
        for seat in by_seat.values():
            wins = _as_count(seat.get("wins")) if isinstance(seat, Mapping) else None
            episodes = _as_count(seat.get("episodes")) if isinstance(seat, Mapping) else None
            if wins is not None and episodes:
                counts.append((wins, episodes))
        return counts or None
    rates = source.get("win_rate_by_seat")
    total, total_wins = _as_count(source.get("episodes")), _as_count(source.get("wins"))
    if not isinstance(rates, Mapping) or not rates or not total or total_wins is None:
        return None
    gate_seats = gate_row.get("by_seat") if isinstance(gate_row, Mapping) else None
    per_seat: dict[Any, int | None] = {}
    if isinstance(gate_seats, Mapping) and set(gate_seats) == set(rates):
        per_seat = {
            seat: _as_count(gate_seats[seat].get("episodes")) if isinstance(gate_seats[seat], Mapping) else None
            for seat in rates
        }
    if not per_seat or None in per_seat.values() or sum(v or 0 for v in per_seat.values()) != total:
        per_seat = {seat: _as_count(total / len(rates)) for seat in rates}
    counts = []
    for seat, rate in rates.items():
        episodes = per_seat[seat]
        wins = _as_count(rate * episodes) if episodes and finite([rate]) else None
        if wins is None or not episodes:
            return None
        counts.append((wins, episodes))
    if sum(w for w, _ in counts) != total_wins:
        return None
    return counts


def _summarize_train_metrics(rows: Sequence[Mapping[str, Any]], *, stage_name: str | None = None) -> dict[str, Any] | None:
    """Aggregate PPO rollout rows from ``train_metrics.csv`` (optionally filtered to one stage)."""
    selected = [r for r in rows if stage_name is None or str(r.get("stage", "")) == stage_name]
    if not selected:
        return None
    ordered = sorted(selected, key=lambda r: (int(r.get("attempt") or 0), int(r.get("timesteps") or 0)))
    ts_vals = [int(r["timesteps"]) for r in ordered if isinstance(r.get("timesteps"), (int, float))]
    summary: dict[str, Any] = {
        "n_rollouts": len(ordered),
        "first_timesteps": ts_vals[0] if ts_vals else None,
        "last_timesteps": ts_vals[-1] if ts_vals else None,
    }
    metric_specs = (
        ("train/approx_kl", "approx_kl", ("mean", "max", "last")),
        ("train/clip_fraction", "clip_fraction", ("mean", "max", "last")),
        ("train/explained_variance", "explained_variance", ("mean", "last")),
        ("train/value_loss", "value_loss", ("mean", "max", "last")),
        ("train/policy_gradient_loss", "policy_gradient_loss", ("mean", "last")),
        ("train/entropy_loss", "entropy_loss", ("mean", "last")),
        ("train/ent_coef", "ent_coef", ("mean", "last")),
        ("train/learning_rate", "learning_rate", ("last",)),
    )
    # A rollout with a NaN / inf optimization metric is a diverged update. The
    # statistics below stay over the finite values (and JSON-safe); the count
    # and where it starts say that they are not the whole story.
    diverged = [
        r
        for r in ordered
        if any(str(k).startswith("train/") and isinstance(v, float) and not math.isfinite(v) for k, v in r.items())
    ]
    diverged_ts = [int(r["timesteps"]) for r in diverged if isinstance(r.get("timesteps"), (int, float))]
    summary["nonfinite_rollouts"] = len(diverged)
    summary["first_nonfinite_timesteps"] = min(diverged_ts) if diverged_ts else None
    for col, short, stats in metric_specs:
        vals = finite(r.get(col) for r in ordered)
        if not vals:
            for stat in stats:
                summary[f"{short}_{stat}"] = None
            continue
        if "mean" in stats:
            summary[f"{short}_mean"] = sum(vals) / len(vals)
        if "max" in stats:
            summary[f"{short}_max"] = max(vals)
        if "last" in stats:
            summary[f"{short}_last"] = vals[-1]
    return summary


def _summarize_held_out_evals(
    reports: Sequence[Mapping[str, Any]], stage_summaries: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Summarize held-out ``checkpoint_eval`` reports alongside each stage's at-gate win rate."""
    by_stage = {str(s["stage"]): s for s in stage_summaries}
    out: list[dict[str, Any]] = []
    for report in reports:
        stage_rows: list[dict[str, Any]] = []
        for entry in report.get("stages") or []:
            if not isinstance(entry, Mapping):
                continue
            name = str(entry.get("stage", ""))
            raw_scores = entry.get("scores")
            scores: Mapping[str, Any] = raw_scores if isinstance(raw_scores, Mapping) else {}
            stoch_entry = scores.get("stochastic")
            greedy_entry = scores.get("greedy")
            stoch_pooled = stoch_entry.get("pooled") if isinstance(stoch_entry, Mapping) else None
            greedy_pooled = greedy_entry.get("pooled") if isinstance(greedy_entry, Mapping) else None
            stoch_wr = stoch_pooled.get("win_rate") if isinstance(stoch_pooled, Mapping) else None
            greedy_wr = greedy_pooled.get("win_rate") if isinstance(greedy_pooled, Mapping) else None
            gate = by_stage.get(name) or {}
            gate_stoch = gate.get("stoch_win_rate")
            gate_greedy = gate.get("greedy_win_rate")
            stage_rows.append(
                {
                    "stage": name,
                    "stoch_win_rate": stoch_wr,
                    "stoch_ci95": stoch_pooled.get("win_rate_ci95") if isinstance(stoch_pooled, Mapping) else None,
                    "greedy_win_rate": greedy_wr,
                    "greedy_ci95": greedy_pooled.get("win_rate_ci95") if isinstance(greedy_pooled, Mapping) else None,
                    "at_gate_stoch_wr": gate_stoch,
                    "at_gate_greedy_wr": gate_greedy,
                    "delta_vs_gate_stoch": (float(stoch_wr) - float(gate_stoch))
                    if stoch_wr is not None and gate_stoch is not None
                    else None,
                    "delta_vs_gate_greedy": (float(greedy_wr) - float(gate_greedy))
                    if greedy_wr is not None and gate_greedy is not None
                    else None,
                }
            )
        out.append(
            {
                "source_file": report.get("_source_file"),
                "checkpoint": report.get("checkpoint"),
                "checkpoint_timesteps": report.get("checkpoint_timesteps"),
                "through_stage": report.get("through_stage"),
                "episodes_per_seat": report.get("episodes_per_seat"),
                "seed": report.get("seed"),
                "stages": stage_rows,
            }
        )
    return out


def _pooled(rows: Sequence[Mapping[str, Any]], *, stochastic: bool) -> dict[str, Any] | None:
    counts: list[dict[str, Any]] = []
    for r in rows:
        c = row_counts(r, stochastic=stochastic)
        if c is None or not c.get("episodes") or c.get("wins") is None:
            return None
        counts.append(c)
    if not counts:
        return None
    n = sum(int(c["episodes"]) for c in counts)
    wins = sum(int(c["wins"]) for c in counts)
    return {"wins": wins, "episodes": n, "win_rate": wins / n if n else None}


def _share_abs(components: Mapping[str, Any] | None) -> float | None:
    if not components:
        return None
    nt = sum(abs(float(components.get(c) or 0.0)) for c in NON_TERMINAL)
    total = nt + abs(float(components.get("terminal") or 0.0))
    return nt / total if total > 0 else None


def _share_signed(components: Mapping[str, Any] | None, episodes: int) -> float | None:
    if not components or not episodes:
        return None
    nt = sum(float(components.get(c) or 0.0) for c in NON_TERMINAL)
    total = nt + float(components.get("terminal") or 0.0)
    if abs(total) < 1.0 * episodes:
        return None
    return nt / total


def _dense_share(components: Mapping[str, Any] | None, turn_penalty_total: float | None) -> float | None:
    if not components or turn_penalty_total is None:
        return None
    dense = abs(float(components.get("action") or 0.0) - turn_penalty_total)
    total = dense + abs(float(components.get("terminal") or 0.0))
    return dense / total if total > 0 else None


def _turn_penalty(run: RunRecord, stage: StageRecord) -> float | None:
    """The stage's reward per ``end_turn``: its record's reward_config, else the run config's (stage over env)."""
    config = run.config or {}
    base = dict(((config.get("env") or {}).get("reward_config")) or {})
    for s in (config.get("curriculum") or {}).get("stages") or []:
        if isinstance(s, Mapping) and str(s.get("name")) == stage.name:
            base.update(s.get("reward_config") or {})
    for rc in (stage.settings.get("reward_config"), base):
        if isinstance(rc, Mapping) and isinstance(rc.get("turn_penalty"), (int, float)):
            return float(rc["turn_penalty"])
    # Unset: the env default on today's code (0.0); unknown for an archive run.
    return 0.0 if run.layout == "new" else None


def draw_return(row: Mapping[str, Any], *, with_potential: bool = False) -> tuple[float | None, bool]:
    """``(mean return of the row's draws, exact)``; for legacy rows the lowest value it can have.

    From by_outcome, the potential term (``shaping_delta``) is left out
    unless ``with_potential``: its undiscounted eval sum drifts with game
    length, so it can make a losing draw look break-even or hide one that
    is. Without by_outcome only whole-episode returns exist (potential term
    included; :func:`draw_return_has_potential`): the rewards and outcomes
    lists give them exactly, and a legacy row, which has the per-episode
    rewards but not which episode drew, gives a bound -- the draws' total is
    at least the row's total minus its ``wins + losses`` largest episode
    returns (``exact`` False).
    """
    by_outcome = row.get("reward_components_by_outcome")
    if isinstance(by_outcome, Mapping):
        draws = by_outcome.get("draws") or {}
        n = int(draws.get("episodes") or 0)
        parts = REWARD_COMPONENTS if with_potential else tuple(c for c in REWARD_COMPONENTS if c != "shaping_delta")
        if n:
            return sum(float(draws.get(c) or 0.0) for c in parts) / n, True
        return None, True
    rewards, outcomes = row.get("rewards"), row.get("outcomes")
    if isinstance(rewards, list) and isinstance(outcomes, list) and len(rewards) == len(outcomes):
        values = [float(r) for r, o in zip(rewards, outcomes, strict=True) if o == "draws"]
        return (sum(values) / len(values), True) if values else (None, True)
    draws_n = row.get("draws")
    if not draws_n:
        return None, True
    decisive = int(row.get("wins") or 0) + int(row.get("losses") or 0)
    if isinstance(rewards, list) and len(rewards) == decisive + int(draws_n):
        ordered = sorted((float(r) for r in rewards), reverse=True)
        return sum(ordered[decisive:]) / int(draws_n), decisive == 0
    if decisive == 0 and row.get("avg_reward") is not None:
        return float(row["avg_reward"]), True
    return None, False


def draw_return_has_potential(row: Mapping[str, Any] | None) -> bool:
    """Whether :func:`draw_return` of ``row`` could not leave the potential term out (no per-outcome components)."""
    return bool(row) and not isinstance(row.get("reward_components_by_outcome"), Mapping)  # type: ignore[union-attr]


def _eval_throughput(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Agent steps per second of primary eval: sum of episode lengths / sum of primary eval seconds."""
    steps = seconds = 0.0
    for r in rows:
        lengths = r.get("lengths")
        if not isinstance(lengths, list):
            continue
        primary_secs = r.get("primary_eval_seconds")
        if isinstance(primary_secs, (int, float)) and primary_secs > 0:
            secs: float = float(primary_secs)
        else:
            raw_secs = r.get("eval_seconds")
            if r.get("other_mode") or r.get("confirmation") or not isinstance(raw_secs, (int, float)) or raw_secs <= 0:
                continue
            secs = float(raw_secs)
        steps += float(sum(lengths))
        seconds += secs
    return steps / seconds if seconds > 0 else None


def _train_throughput(rows: Sequence[Mapping[str, Any]], max_gap_s: float = 3600.0) -> float | None:
    """Env steps per second of training between consecutive rows of one session (their evals taken out)."""
    timed = sorted(
        (float(r["wall_time"]), int(r["timesteps"]), float(r.get("eval_seconds") or 0.0))
        for r in rows
        if isinstance(r.get("wall_time"), (int, float)) and r.get("timesteps") is not None
    )
    steps = seconds = 0.0
    for (t0, s0, _), (t1, s1, eval_s) in zip(timed, timed[1:], strict=False):
        train_s = (t1 - t0) - eval_s
        if 0 < t1 - t0 < max_gap_s and s1 > s0 and train_s > 0:
            steps += s1 - s0
            seconds += train_s
    return steps / seconds if seconds > 0 else None


def _components_mismatch(row: Mapping[str, Any]) -> bool:
    """Whether a row's reward components per episode differ from its avg_reward (beyond rounding)."""
    comps, episodes, avg = row.get("reward_components"), row.get("episodes"), row.get("avg_reward")
    if not isinstance(comps, Mapping) or not episodes or avg is None:
        return False
    total = sum(float(comps.get(c) or 0.0) for c in REWARD_COMPONENTS) / int(episodes)
    return abs(total - float(avg)) > max(0.01, 1e-4 * abs(float(avg)))


def _is_stalled_stage(run: RunRecord, stage: StageRecord) -> bool:
    return run.status == run_state.STALLED and run.run_status.get("stalled_stage") == stage.name


def _recorded_promotion(stage: StageRecord) -> bool | None:
    """Whether the stage promoted, by its own record, else by the run manifest's entry; None when neither says."""
    promoted = stage.extra.get("promoted")
    return promoted if isinstance(promoted, bool) else stage.manifest_promoted


def _stage_reached(run: RunRecord, stage: StageRecord) -> bool:
    """Whether anything shows the run got to this stage (so the stages before it were cleared)."""
    if run.layout == "runs_per_stage":
        return stage.outcome_hint not in (None, run_state.NOT_REACHED)
    return (
        bool(stage.rows)
        or stage.has_progress
        or _recorded_promotion(stage) is not None
        or bool(stage.outcome_hint)
        or _is_stalled_stage(run, stage)
    )


def _stage_outcome(run: RunRecord, stage: StageRecord, later_reached: bool) -> tuple[str, str]:
    """The stage's ``(outcome, rule)``: :func:`run_state.stage_outcome` on this record's evidence."""
    legacy_tail = None
    evidence = run.state.evidence if run.state is not None else None
    if (
        evidence is not None
        and not evidence.has_status_file
        and not evidence.has_manifest
        and not later_reached
        # A results table is written when a stage ends; a journal's stage was still running when the run stopped.
        and stage.rows_source in ("bootstrap_results.csv", "eval_results.json")
    ):
        legacy_tail = run_state.legacy_tail_outcome(
            _sorted_rows(stage.rows), stage.settings.get("promotion_win_rate"), stage.settings.get("patience")
        )
    return run_state.stage_outcome(
        promoted=_recorded_promotion(stage),
        has_rows=bool(stage.rows),
        has_progress=stage.has_progress,
        later_reached=later_reached,
        run_status=run.status,
        is_stalled_stage=_is_stalled_stage(run, stage),
        hint=stage.outcome_hint,
        legacy_tail=legacy_tail,
    )


def _parse_time(text: Any) -> float | None:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _value_target(policy_health: Mapping[str, Any]) -> str | None:
    """What a ``policy_health`` block's ``value_mae`` / ``value_bias`` compared V(s0) with.

    The block's own ``value_target``. A block written before the evaluator
    recorded one compared with the undiscounted episode return; None when
    the block has no value numbers at all.
    """
    target = policy_health.get("value_target")
    if target:
        return str(target)
    if any(policy_health.get(key) is not None for key in ("value_mae", "value_bias")):
        return "undiscounted"
    return None


def stage_metrics(
    run: RunRecord,
    stage: StageRecord,
    *,
    confidence: float = 0.95,
    later_reached: bool = False,
    prev_cum_end: int | None = None,
) -> dict[str, Any]:
    """One run's numbers for one stage (see :data:`DEFINITIONS`).

    ``prev_cum_end`` is the previous reached stage's ``cum_steps_end`` (None
    for the first): where this stage started, when its record has no step
    bounds.
    """
    rows = _sorted_rows(stage.rows)
    outcome, outcome_source = _stage_outcome(run, stage, later_reached)
    settings = stage.settings
    m: dict[str, Any] = {
        "stage": stage.name,
        "index": stage.index,
        "map_file": settings.get("map_file"),
        **_effective_identity(settings),
        "outcome": outcome,
        "outcome_source": outcome_source,
        "reached": outcome != "not_reached",
        "cleared": outcome == "cleared",
        "n_evals": len(rows),
        "rows_source": stage.rows_source,
        "label": "at gate",
    }
    if not m["reached"]:
        return m
    final = rows[-1] if rows else None
    if final is None and stage.rows:
        final = stage.rows[-1]
    if final is None:
        m["gate_mode"] = None  # a stage record without its eval rows (a failed best-effort write)
    else:
        m["gate_mode"] = "greedy" if final.get("deterministic", True) in (True, None) else "stochastic"
    pair_seat_seeds_cfg = (
        final.get("pair_seat_seeds")
        if (final is not None and final.get("pair_seat_seeds") is not None)
        else stage.extra.get("pair_seat_seeds", ((run.config or {}).get("eval") or {}).get("pair_seat_seeds"))
    )
    use_paired_ci = bool(pair_seat_seeds_cfg) if pair_seat_seeds_cfg is not None else (run.layout == "new")
    for mode, stochastic in (("stoch", True), ("greedy", False)):
        c = row_counts(final, stochastic=stochastic)
        src = _row_mode_source(final, stochastic=stochastic)
        for key in ("wins", "draws", "losses", "episodes", "win_rate", "draw_rate", "loss_rate"):
            m[f"{mode}_{key}"] = c.get(key) if c else None
        if c and c.get("episodes"):
            seats = _seat_counts(src, final) if use_paired_ci else None
            paired = paired_seat_interval(seats, confidence) if seats else None
            if paired is not None:
                lo, hi = paired
                m[f"{mode}_ci_method"] = "paired_seat_bonferroni_wilson"
            else:
                lo, hi = wilson_interval(int(c["wins"]), int(c["episodes"]), confidence)
                m[f"{mode}_ci_method"] = "wilson"
            m[f"{mode}_wr_lo"], m[f"{mode}_wr_hi"] = lo, hi
        else:
            m[f"{mode}_wr_lo"] = m[f"{mode}_wr_hi"] = None
            m[f"{mode}_ci_method"] = None
    patience = int(settings.get("patience") or stage.extra.get("patience") or 1)
    last_attempt = max((int(r.get("attempt") or 0) for r in rows), default=0)
    window = [r for r in rows if int(r.get("attempt") or 0) == last_attempt][-patience:]
    for mode, stochastic in (("stoch", True), ("greedy", False)):
        pooled = _pooled(window, stochastic=stochastic) if window else None
        m[f"window_{mode}_win_rate"] = pooled["win_rate"] if pooled else None
        m[f"window_{mode}_episodes"] = pooled["episodes"] if pooled else None
    by_seat = final.get("by_seat") if final else None
    for seat in ("1", "2"):
        seat_counts = by_seat.get(seat) if isinstance(by_seat, Mapping) else None
        m[f"seat{seat}_win_rate"] = seat_counts.get("win_rate") if isinstance(seat_counts, Mapping) else None

    # Steps.
    extra = stage.extra
    eval_freq = settings.get("eval_freq") or extra.get("eval_freq") or ((run.config or {}).get("eval") or {}).get("eval_freq")
    start, end = extra.get("stage_start_timesteps"), extra.get("stage_end_timesteps")
    first_ts = int(rows[0]["timesteps"]) if rows and rows[0].get("timesteps") is not None else None
    last_ts = int(rows[-1]["timesteps"]) if rows and rows[-1].get("timesteps") is not None else None
    if start is not None and end is not None:
        steps, exact = int(end) - int(start), True
    elif extra.get("steps_in_stage") is not None:
        steps, exact = int(extra["steps_in_stage"]), False
    elif last_ts is not None:
        # No step bounds (a legacy record, a stage cut short): the stage began
        # where the previous one ended. Its first eval row comes one eval
        # interval later, so "last row - first row" would be short by one
        # interval (0 for a stage cleared on its first eval).
        if prev_cum_end is not None:
            began = int(prev_cum_end)
        elif first_ts is not None and eval_freq:
            began = max(0, first_ts - int(eval_freq))  # a first stage need not start at step 0 (a warm start)
        else:
            began = 0
        steps, exact = max(0, last_ts - began), False
    else:
        steps, exact = None, False
    if outcome == "stalled" and run.run_status.get("stalled_stage") == stage.name:
        trained = run.run_status.get("trained_timesteps")
        if trained is not None:
            steps, exact = int(trained), True
    m["steps_exact"] = exact
    m["steps_to_promotion"] = steps if m["cleared"] else None
    m["trained_steps"] = steps
    m["censored"] = not m["cleared"]
    m["cum_steps_end"] = int(end) if end is not None else last_ts
    if "retries_used" in extra:
        m["retries"] = int(extra.get("retries_used") or 0)
    else:
        m["retries"] = 0
        m["retries_note"] = "no retry feature"
    m["skip_ahead"] = bool(m["cleared"] and steps is not None and eval_freq and steps <= patience * int(eval_freq))

    # Reward and captures of the final row (the gate-mode eval).
    episodes = episodes_of(final)
    comps = final.get("reward_components") if final else None
    caps = final.get("captures_by_type") if final else None
    total_caps = 0.0
    for key in CAPTURE_TYPES:
        value = (float(caps.get(key) or 0) / episodes) if (isinstance(caps, Mapping) and episodes) else None
        m[f"captures_per_ep_{key}"] = value
        total_caps += value or 0.0
    m["captures_per_ep_total"] = total_caps if isinstance(caps, Mapping) and episodes else None
    opp = final.get("opponent_captures") if final else None
    for key in ("neutral", "owned"):
        m[f"opponent_captures_per_ep_{key}"] = (
            float(opp.get(key) or 0) / episodes if isinstance(opp, Mapping) and episodes else None
        )
    for key in REWARD_COMPONENTS:
        m[f"reward_per_ep_{key}"] = (
            float(comps.get(key) or 0.0) / episodes if isinstance(comps, Mapping) and episodes else None
        )
    # Every row whose components do not add up to its average return.
    mismatched = [int(r.get("timesteps") or 0) for r in rows if _components_mismatch(r)]
    m["reward_sum_mismatch"] = bool(mismatched)
    m["reward_sum_mismatch_at"] = mismatched[:5]
    m["shaping_share_abs"] = _share_abs(comps) if isinstance(comps, Mapping) else None
    m["shaping_share_signed"] = _share_signed(comps, episodes) if isinstance(comps, Mapping) else None
    actions = final.get("action_counts") if final else None
    end_turns = actions.get("end_turn") if isinstance(actions, Mapping) else None
    turn_penalty = _turn_penalty(run, stage)
    tp_total = (
        float(end_turns) * turn_penalty
        if isinstance(end_turns, (int, float)) and turn_penalty is not None and episodes
        else None
    )
    m["reward_per_ep_turn_penalty"] = tp_total / episodes if tp_total is not None else None
    m["dense_share_abs"] = _dense_share(comps, tp_total) if isinstance(comps, Mapping) else None
    m["episode_abs_share"] = _share_abs(final.get("reward_components_abs")) if final else None
    by_outcome = final.get("reward_components_by_outcome") if final else None
    m["by_outcome"] = None
    if isinstance(by_outcome, Mapping):
        m["by_outcome"] = {}
        for outcome_name in OUTCOMES:
            b = by_outcome.get(outcome_name) or {}
            n = int(b.get("episodes") or 0)
            if not n:
                m["by_outcome"][outcome_name] = {"episodes": 0}
                continue
            nt = sum(float(b.get(c) or 0.0) for c in NON_TERMINAL) / n
            term = float(b.get("terminal") or 0.0) / n
            m["by_outcome"][outcome_name] = {
                "episodes": n,
                "non_terminal_per_ep": nt,
                "terminal_per_ep": term,
                "return_per_ep": nt + term,
            }
    draw_ret, exact_draw = draw_return(final) if final else (None, True)
    m["draw_return_per_ep"] = draw_ret
    m["draw_return_raw_per_ep"] = draw_return(final, with_potential=True)[0] if final else None
    m["draw_return_has_potential"] = draw_return_has_potential(final)
    m["draw_return_exact"] = exact_draw
    m["draw_breakeven"] = bool(draw_ret is not None and draw_ret >= 0)
    breakeven_rows = []
    for r in rows:
        value, _ = draw_return(r)
        if value is not None and value >= 0:
            breakeven_rows.append(int(r.get("timesteps") or 0))
    m["draw_breakeven_evals"] = len(breakeven_rows)
    m["draw_breakeven_at"] = breakeven_rows[:5]
    reasons = final.get("end_reasons") if final else None
    for key in END_REASONS:
        m[f"end_reason_rate_{key}"] = (
            float(reasons.get(key) or 0) / episodes if isinstance(reasons, Mapping) and episodes else None
        )
    m["flat_truncated_rate"] = final.get("flat_truncated_rate") if final else None

    # Tactical composition, combat, passivity, confirmation, policy health, and PPO optimization.
    units_built = final.get("units_built") if final else None
    if isinstance(units_built, Mapping) and episodes:
        total_built = sum(float(v or 0) for v in units_built.values())
        m["units_built_per_ep"] = total_built / episodes
        m["warrior_share"] = (float(units_built.get("W") or 0) / total_built) if total_built > 0 else None
        m["units_built_by_type_per_ep"] = {str(k): float(v or 0) / episodes for k, v in sorted(units_built.items())}
    else:
        m["units_built_per_ep"] = None
        m["warrior_share"] = None
        m["units_built_by_type_per_ep"] = None

    combat = final.get("combat_stats") if final else None
    for ckey in ("kills", "units_lost", "damage_dealt", "damage_taken", "counter_kills"):
        if isinstance(combat, Mapping) and ckey in combat and episodes:
            m[f"{ckey}_per_ep"] = float(combat.get(ckey) or 0) / episodes
        else:
            m[f"{ckey}_per_ep"] = None

    for rate_key in (
        "seize_available_rate",
        "passive_turn_rate",
        "ep_mean_own_units",
        "ep_mean_gold_banked",
        "mean_first_capture_turn",
        "mean_first_combat_turn",
    ):
        val = final.get(rate_key) if final else None
        m[rate_key] = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    conf = final.get("confirmation") if final else None
    if isinstance(conf, Mapping):
        m["confirmation"] = {
            "passed": conf.get("passed"),
            "statistic": conf.get("statistic"),
            "episodes": conf.get("episodes"),
            "win_rate": conf.get("win_rate"),
        }
    else:
        m["confirmation"] = None

    ph = final.get("policy_health") if final else None
    if isinstance(ph, Mapping):
        m["policy_health"] = dict(ph)
        m["policy_norm_entropy"] = ph.get("mean_norm_entropy")
        m["policy_greedy_disagreement"] = ph.get("greedy_disagreement_rate")
        m["policy_value_mae"] = ph.get("value_mae")
        m["policy_value_bias"] = ph.get("value_bias")
        m["policy_value_target"] = _value_target(ph)
    else:
        m["policy_health"] = None
        m["policy_norm_entropy"] = None
        m["policy_greedy_disagreement"] = None
        m["policy_value_mae"] = None
        m["policy_value_bias"] = None
        m["policy_value_target"] = None

    tm_stage = _summarize_train_metrics(run.train_metrics, stage_name=stage.name) if run.train_metrics else None
    m["train_metrics"] = tm_stage
    m["train_approx_kl_mean"] = tm_stage.get("approx_kl_mean") if tm_stage else None
    m["train_approx_kl_max"] = tm_stage.get("approx_kl_max") if tm_stage else None
    m["train_explained_variance_last"] = tm_stage.get("explained_variance_last") if tm_stage else None
    m["train_ent_coef_last"] = tm_stage.get("ent_coef_last") if tm_stage else None

    peak = extra.get("peak_win_rate")
    if peak is None:
        gates = finite(gate_win_rate(r) for r in stage.rows)
        peak = max(gates) if gates else None
    m["peak_gate_wr"] = peak
    by_attempt: dict[int, set] = {}
    for r in rows:
        if r.get("eval_seed") is not None:
            by_attempt.setdefault(int(r.get("attempt") or 0), set()).add(r["eval_seed"])
    m["eval_resampled"] = any(len(v) > 1 for v in by_attempt.values())
    m["steps_per_hour"] = steps_per_hour(rows)
    # Eval time over the wall time between consecutive rows of one session
    # (a row's eval ran just before its wall_time stamp).
    timed = sorted(
        (float(r["wall_time"]), float(r.get("eval_seconds") or 0.0))
        for r in rows
        if isinstance(r.get("wall_time"), (int, float))
    )
    spent = span = 0.0
    for (t0, _), (t1, secs) in zip(timed, timed[1:], strict=False):
        if 0 < t1 - t0 < 3600.0:
            spent, span = spent + secs, span + (t1 - t0)
    m["eval_share"] = spent / span if span > 0 else None
    m["eval_agent_steps_per_s"] = _eval_throughput(rows)
    m["train_steps_per_s"] = _train_throughput(rows)
    m["created_at"] = stage.meta.get("created_at")
    return m


def _session_hours(sessions: Sequence[Mapping[str, Any]] | None, walls: Sequence[float]) -> float | None:
    """Hours the launcher's sessions ran (``started_at`` to ``ended_at``). A session with no ``ended_at`` (still
    running, or its launcher or VM died: a Colab recycle, a reboot, a SIGKILL) runs to its last eval row before
    the next session's start, or to the run's last eval row when it is the last session. None without a session
    that has a start."""
    timed = []
    for session in sessions or []:
        start = _parse_time(session.get("started_at"))
        if start is None:  # a Vertex submission: no process times
            continue
        timed.append((start, _parse_time(session.get("ended_at"))))
    if not timed:
        return None
    timed.sort(key=lambda se: se[0])
    total = 0.0
    for i, (start, end) in enumerate(timed):
        if end is None:
            next_start = timed[i + 1][0] if i + 1 < len(timed) else math.inf
            own = [w for w in walls if start <= w < next_start]
            end = max(own) if own else start
        total += max(0.0, end - start)
    return total / 3600.0


def _active_hours(walls: Sequence[float], cap_factor: float = 3.0) -> float | None:
    """The eval rows' span with each gap capped at ``cap_factor`` x the median gap (pauses between sessions)."""
    gaps = sorted(b - a for a, b in zip(walls, walls[1:], strict=False) if b > a)
    mid = median(gaps)
    if mid is None:
        return None
    cap = cap_factor * mid
    return sum(min(g, cap) for g in gaps) / 3600.0


def resume_rollbacks(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What the run manifest's ``resume_rollbacks`` says the run's resumes rolled back (see ``DEFINITIONS``).

    Read leniently: a manifest written before the key existed has none, and
    an entry that is not a mapping, or a value that is not a count, is kept
    as unknown (None) instead of failing the report.
    """
    raw = manifest.get("resume_rollbacks")
    entries: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        item = item if isinstance(item, Mapping) else {}
        manifest_ts = _as_count(item.get("manifest_timesteps"))
        checkpoint_ts = _as_count(item.get("checkpoint_timesteps"))
        steps = manifest_ts - checkpoint_ts if manifest_ts is not None and checkpoint_ts is not None else None
        entries.append(
            {
                "at": item.get("at") if isinstance(item.get("at"), str) else None,
                "stage": item.get("stage") if isinstance(item.get("stage"), str) else None,
                "attempt": _as_count(item.get("attempt")),
                "manifest_timesteps": manifest_ts,
                "checkpoint_timesteps": checkpoint_ts,
                "steps_dropped": steps if steps is None or steps >= 0 else None,
                "evals_dropped": _as_count(item.get("evals_dropped")),
            }
        )

    def total(key: str) -> int | None:
        known = [e[key] for e in entries if e[key] is not None]
        return sum(known) if known or not entries else None

    return {
        "rollback_count": len(entries),
        "rollback_steps_dropped": total("steps_dropped"),
        "rollback_evals_dropped": total("evals_dropped"),
        "resume_rollbacks": entries,
    }


def run_metrics(
    run: RunRecord, *, confidence: float = 0.95, sessions: Sequence[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Every stage's metrics and the run-level summary of one run.

    ``sessions`` (the group manifest's launch sessions of this run) give its
    active hours; without them they are estimated from the eval rows.
    """
    reached_flags = [_stage_reached(run, s) for s in run.stages]
    stages = []
    prev_cum_end: int | None = None
    for i, stage in enumerate(run.stages):
        later = any(reached_flags[i + 1 :])
        m = stage_metrics(run, stage, confidence=confidence, later_reached=later, prev_cum_end=prev_cum_end)
        if m["reached"] and m.get("cum_steps_end") is not None:
            prev_cum_end = int(m["cum_steps_end"])
        stages.append(_without_nonfinite(m))
    reached = [s for s in stages if s["reached"]]
    cleared = [s for s in stages if s["cleared"]]
    stalled = [s for s in stages if s["outcome"] == "stalled"]
    cum = finite(s.get("cum_steps_end") for s in stages)
    # Wall clock: from the eval rows' wall_time, else the stage records' created_at.
    walls = sorted(float(r["wall_time"]) for s in run.stages for r in s.rows if isinstance(r.get("wall_time"), (int, float)))
    wall_h = active_h = None
    wall_source = active_source = None
    if len(walls) > 1:
        wall_h = (walls[-1] - walls[0]) / 3600.0
        active_h = _active_hours(walls)
        active_source = "eval rows (gaps capped)"
        wall_source = "eval rows"
    else:
        created = sorted(t for t in (_parse_time(s.meta.get("created_at")) for s in run.stages) if t is not None)
        if len(created) > 1:
            wall_h = (created[-1] - created[0]) / 3600.0
            wall_source = "stage records (approx.; excludes the first stage)"
    # The launcher's sessions, when given, replace the active-hours estimate (not the wall clock).
    from_sessions = _session_hours(sessions, walls)
    if from_sessions is not None:
        active_h, active_source = from_sessions, "launcher sessions"
    # Steps/h per map: a stage's own rate, else from consecutive stage records.
    rates: dict[str, list[float]] = {}
    prev_t = prev_cum = None
    for m, stage in zip(stages, run.stages, strict=True):
        rate = m.get("steps_per_hour")
        t = _parse_time(stage.meta.get("created_at"))
        cum_end = m.get("cum_steps_end")
        if rate is None and t is not None and prev_t is not None and cum_end is not None and prev_cum is not None:
            dt = t - prev_t
            if dt > 0 and cum_end > prev_cum:
                rate = (cum_end - prev_cum) / dt * 3600.0
        if rate is not None and m.get("map_file"):
            rates.setdefault(str(m["map_file"]), []).append(rate)
        if t is not None:
            prev_t, prev_cum = t, cum_end
    # Throughput per map: the median of its stages' values.
    throughput: dict[str, dict[str, list[float]]] = {}
    for m in stages:
        if not m.get("map_file"):
            continue
        for key in ("train_steps_per_s", "eval_agent_steps_per_s"):
            if m.get(key) is not None:
                throughput.setdefault(str(m["map_file"]), {}).setdefault(key, []).append(float(m[key]))
    status = run.run_status
    manifest = run.manifest
    train_summary = _summarize_train_metrics(run.train_metrics) if run.train_metrics else None
    held_out = _summarize_held_out_evals(run.held_out_evals, stages) if run.held_out_evals else []
    summary = {
        "run_id": run.run_id,
        "label": run.label,
        "path": run.path,
        "seed": run.seed,
        "group": run.group,
        "layout": run.layout,
        "status": run.status,
        "gate_mode": next((s["gate_mode"] for s in reached if s.get("gate_mode")), None),
        "stages_total": len(stages),
        "stages_reached": len(reached),
        "stages_cleared": len(cleared),
        "deepest_stage": reached[-1]["stage"] if reached else None,
        "stalled_stage": status.get("stalled_stage") or (stalled[-1]["stage"] if stalled else None),
        "total_steps": int(max(cum)) if cum else None,
        "wall_clock_h": wall_h,
        "active_h": active_h,
        "wall_clock_source": wall_source,
        "active_source": active_source,
        "resume_count": int(status.get("resume_count", manifest.get("resume_count", 0)) or 0),
        **resume_rollbacks(manifest),
        "retries_used": sum(int(s.get("retries") or 0) for s in stages),
        "metadata_write_failures": status.get("metadata_write_failures", manifest.get("metadata_write_failures")),
        "git": run.git.get("short") or (run.git.get("commit") or "")[:7] or None,
        "created_at": next((s.meta.get("created_at") for s in run.stages if s.meta.get("created_at")), None),
        "steps_per_hour_by_map": {k: median(v) for k, v in sorted(rates.items())},
        "throughput_by_map": {m: {k: median(v) for k, v in sorted(d.items())} for m, d in sorted(throughput.items())},
        "train_metrics_summary": train_summary,
        "held_out_evals": held_out,
        "notes": list(run.notes),
        # A torn last line of a journal is what a kill leaves: a note, not a flag.
        "unreadable_artifacts": [_issue_text(i, run.path) for i in run.issues if i.kind != TORN_TAIL],
    }
    return {**_without_nonfinite(summary), "stages": stages}


def _json_safe(obj: Any, path: str = "", found: list[str] | None = None) -> Any:
    """``obj`` with every NaN / infinite float replaced by None; the replaced keys' paths are added to ``found``.

    The trainer writes its records with ``json.dumps`` defaults, so a value
    head that went non-finite leaves ``NaN`` in an eval row. ``summary.json``
    is strict JSON and a table cell reading ``nan`` says nothing, so such a
    value is reported as missing and named in a flag instead.
    """
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        if found is not None:
            found.append(path)
        return None
    if isinstance(obj, Mapping):
        return {k: _json_safe(v, f"{path}.{k}" if path else str(k), found) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, f"{path}[{i}]", found) for i, v in enumerate(obj)]
    return obj


def _without_nonfinite(record: Mapping[str, Any]) -> dict[str, Any]:
    """A run's or stage's metrics made JSON-safe, with the keys that were NaN / inf under ``nonfinite_values``."""
    found: list[str] = []
    safe = _json_safe(record, "", found)
    safe["nonfinite_values"] = found
    return safe


# ---------------------------------------------------------------------------
# Replicates, aggregation across seeds
# ---------------------------------------------------------------------------


def _own_warm_start(recorded: Any, run_dir: Path) -> str | None:
    """``recorded`` (a run's ``warm_start_path``) relative to ``run_dir`` when it names a file of that run, else None.

    ``train_bootstrap.py --build-bc`` writes the warm start into the run
    directory and records that path, so every seed of a group records its
    own. The path is the one the trainer saw: it lies inside the run
    directory as resolved from here (the test ``train_bootstrap.py`` makes),
    or, for a run directory read somewhere else than where it trained
    (restored from a bucket, copied), it goes through a directory of the run
    directory's name to a file that is in the run directory. A copy fetched
    without its checkpoints (``run_seeds.py fetch`` leaves out every ``.zip``
    but ``final_model.zip``) has no such file; it still holds the build's
    record under ``charts/bc/``, which is taken for it.
    """
    if not isinstance(recorded, str) or not recorded:
        return None
    path = Path(recorded)
    try:
        inside = path.resolve().relative_to(run_dir.resolve())
    except (OSError, ValueError):
        parts = path.parts
        names = [i for i, part in enumerate(parts[:-1]) if part == run_dir.name]
        if not names:
            return None
        inside = Path(*parts[names[-1] + 1 :])
        built_here = any((run_dir / "charts" / "bc" / name).is_file() for name in BC_BUILD_RECORDS)
        if not (run_dir / inside).is_file() and not built_here:
            return None
    return inside.as_posix() if inside.parts else None


def _replicate_config(record: RunRecord) -> tuple[dict[str, Any], bool]:
    """``record``'s config as replicates are compared, and whether its warm start is its own (``_own_warm_start``).

    A key retired from the schema is in records written before its removal
    and absent from later ones; that is not a different configuration. A
    run's own warm start is named by its path in the run directory: the
    seeds of a --build-bc group each built one there (review bcv-m1).
    """
    config = strip_retired(record.config or {})
    run_dir = getattr(record, "path", None)  # a record that names no directory has no warm start of its own
    own = _own_warm_start(config.get("warm_start_path"), Path(run_dir)) if run_dir else None
    if own is not None:
        config["warm_start_path"] = f"<run dir>/{own}"
    return config, own is not None


def _map_path(path: Any) -> Any:
    """A recorded map path from its last ``maps`` directory on (``maps/1v1/beginner.csv``), else its file name.

    The absolute path differs between the machines a group ran on (a local
    checkout, a Vertex image); two maps may share a file name.
    """
    if not isinstance(path, str) or not path:
        return path
    parts = path.replace("\\", "/").split("/")
    anchors = [i for i, part in enumerate(parts[:-1]) if part == "maps"]
    return "/".join(parts[anchors[-1] :]) if anchors else parts[-1]


def _bc_build(run_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """``(settings, problems)``: what the warm start ``train_bootstrap.py --build-bc`` built in ``run_dir`` was built with.

    The build's settings are CLI arguments, not config fields: they are in
    the ``bc_config`` of ``charts/bc/scenario_stats.json`` and
    ``bc_training_stats.json`` (:data:`BC_BUILD_SETTINGS`), and the
    scenarios' content in ``scenario_stats.json`` (:data:`BC_SCENARIO_SETTINGS`,
    a map by :func:`_map_path`). None when neither file holds a ``bc_config``
    with content: run directories written before the build recorded it hold
    an empty one, or (``--skip-plots``) no file. ``problems`` names a file
    that could not be read.
    """
    issues: list[ReadIssue] = []
    stats_name, training_name = BC_BUILD_RECORDS
    stats = read_json(run_dir / "charts" / "bc" / stats_name, on_error="record", expect=dict, issues=issues)
    training = read_json(run_dir / "charts" / "bc" / training_name, on_error="record", expect=dict, issues=issues)
    problems = [_issue_text(issue, run_dir) for issue in issues]
    recorded = [d["bc_config"] for d in (stats, training) if d and isinstance(d.get("bc_config"), Mapping) and d["bc_config"]]
    if not recorded:
        return None, problems
    settings: dict[str, Any] = {key: recorded[0].get(key) for key in BC_BUILD_SETTINGS}
    scenarios = (stats or {}).get("scenarios")
    if isinstance(scenarios, list):
        settings["scenarios"] = [
            {key: _map_path(s[key]) if key == "map_file" else s[key] for key in BC_SCENARIO_SETTINGS if key in s}
            for s in scenarios
            if isinstance(s, Mapping)
        ]
    return settings, problems


def _bc_build_differences(resolved: Sequence[RunRecord], own: Sequence[bool]) -> tuple[list[str], list[str]]:
    """``(differences, notes)`` between the BC builds of the runs whose warm start is their own (review removal-1)."""
    builds: list[tuple[str, dict[str, Any]]] = []
    unrecorded: list[str] = []
    notes: list[str] = []
    for record, is_own in zip(resolved, own, strict=True):
        if not is_own:
            continue
        settings, problems = _bc_build(Path(record.path))
        notes += [f"{record.label}: {problem}" for problem in problems]
        if settings is None:
            unrecorded.append(record.label)
        else:
            builds.append((record.label, settings))
    if unrecorded:
        notes.append(
            f"BC build settings of {', '.join(unrecorded)} not recorded (no bc_config in charts/bc/scenario_stats.json "
            "or bc_training_stats.json); not compared"
        )
    diffs: list[str] = []
    if builds:
        ref_label, ref = builds[0]
        for label, other in builds[1:]:
            # The scenarios of a build whose scenario_stats.json is gone are not a difference, but are not compared.
            for key in sorted(set(ref) ^ set(other)):
                note = f"bc_build.{key} of {ref_label if key not in ref else label} not recorded; not compared"
                if note not in notes:
                    notes.append(note)
            shared = sorted(set(ref) & set(other))
            for path in diff_paths({k: ref[k] for k in shared}, {k: other[k] for k in shared}):
                diffs.append(f"{ref_label} vs {label}: bc_build.{path}")
    return diffs, notes


def replicate_differences(runs: Sequence[RunRecord]) -> tuple[list[str], list[str]]:
    """``(differences, notes)``: where the runs' configs differ beyond seed, device and what the runner does not read.

    Only the fields the curriculum runner reads are compared
    (:func:`curriculum_fields.is_consumed`), less :data:`REPLICATE_IGNORED`;
    a differing path that names no field of this code's config (in neither
    ``CONSUMED_CONFIG_FIELDS`` nor ``UNREAD_FIELD_HINTS``) gets a note;
    retired keys (``retired_config.strip_retired``) are left out too, so the
    same config recorded by two versions of the code is one configuration. A
    ``warm_start_path`` inside the run's own directory (``--build-bc``) is
    compared by its path there and by the settings the BC build recorded
    (``bc_build.*``, :func:`_bc_build`; a run that recorded none gets a note);
    a warm start from elsewhere is compared as recorded.
    """
    notes: list[str] = []
    resolved = [r for r in runs if r.config_source == "resolved_config.yaml" and r.config is not None]
    missing = [r.run_id for r in runs if r not in resolved]
    if missing:
        notes.append(f"no resolved_config.yaml to check: {', '.join(missing)}")
    if len(resolved) < 2:
        return [], notes
    ref = resolved[0]
    diffs: list[str] = []
    compared = [_replicate_config(r) for r in resolved]
    own = [r.label for r, (_, is_own) in zip(resolved, compared, strict=True) if is_own]
    if own:
        notes.append(
            f"warm_start_path of {', '.join(own)}: a warm start in the run's own directory (built there by "
            "--build-bc), compared by its path in that directory and by the BC build settings it recorded"
        )
    ref_config = compared[0][0]
    for other, (other_config, _) in zip(resolved[1:], compared[1:], strict=True):
        unknown: list[str] = []
        for path in diff_paths(ref_config, other_config):
            if curriculum_fields.is_consumed(path, _REPLICATE_COMPARED):
                diffs.append(f"{ref.label} vs {other.label}: {path}")
            elif not curriculum_fields.is_consumed(path) and not curriculum_fields.is_consumed(
                path, curriculum_fields.UNREAD_FIELD_HINTS
            ):
                unknown.append(path)
        if unknown:
            # Not a difference: newer code may have added a field its runner
            # does not read, and this code cannot tell which.
            notes.append(
                f"{ref.label} vs {other.label}: {', '.join(unknown)}: not a field of this code's config (a record "
                "written by newer code, or edited by hand); not compared"
            )
    bc_diffs, bc_notes = _bc_build_differences(resolved, [is_own for _, is_own in compared])
    return diffs + bc_diffs, notes + bc_notes


def _stage_union(orders: Iterable[Sequence[str]]) -> list[str]:
    """Stage names of every run, in curriculum order (a name new to the union goes after its predecessor)."""
    union: list[str] = []
    for order in orders:
        prev: str | None = None
        for name in order:
            if name not in union:
                union.insert(union.index(prev) + 1 if prev is not None and prev in union else len(union), name)
            prev = name
    return union


def unique_labels(labels: Sequence[str], run_ids: Sequence[str]) -> list[str]:
    """``labels`` with every label two runs share suffixed by the run id (``s42@<run id>``).

    Per-run values are keyed by label; two runs of the same seed (the whole
    legacy archive is seed 42) would otherwise overwrite each other.
    """
    counts: dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    out = [f"{lab}@{rid}" if counts[lab] > 1 else lab for lab, rid in zip(labels, run_ids, strict=True)]
    seen: dict[str, int] = {}
    for i, lab in enumerate(out):  # the same run read twice: number the copies
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            out[i] = f"{lab}#{seen[lab]}"
    return out


def aggregate(run_summaries: Sequence[Mapping[str, Any]], *, label: str = "group") -> dict[str, Any]:
    """Per stage across runs: reached / cleared counts and describe() of every :data:`AGG_METRICS` value.

    Per-run values and outcomes are keyed by each run's label, made unique
    (:func:`unique_labels`) when two runs share one.
    """
    order = _stage_union([s["stage"] for s in r["stages"]] for r in run_summaries)
    keys = unique_labels([str(r["label"]) for r in run_summaries], [str(r.get("run_id")) for r in run_summaries])
    stages = []
    for index, name in enumerate(order):
        per_run = [
            (key, next((s for s in r["stages"] if s["stage"] == name), None))
            for key, r in zip(keys, run_summaries, strict=True)
        ]
        reached = [(lab, s) for lab, s in per_run if s is not None and s["reached"]]
        identities = [_effective_identity(s) for _, s in reached]
        common_identity = {
            k: identities[0][k] if all(s[k] == identities[0][k] for s in identities) else None
            for k in (identities[0] if identities else {})
        }
        entry: dict[str, Any] = {
            "stage": name,
            "index": index,
            "map_file": next((s.get("map_file") for _, s in reached if s.get("map_file")), None),
            **common_identity,
            "opponents_or_seat_rule_vary": any(s != identities[0] for s in identities),
            "n_runs": len(run_summaries),
            "n_reached": len(reached),
            "n_cleared": sum(1 for _, s in reached if s["cleared"]),
            "n_stalled": sum(1 for _, s in reached if s["outcome"] == "stalled"),
            "outcomes": {lab: (s["outcome"] if s is not None else "not_reached") for lab, s in per_run},
            "metrics": {},
        }
        for metric in AGG_METRICS:
            values = {lab: s.get(metric) for lab, s in reached}
            if metric == "steps_to_promotion":
                values = {lab: s.get(metric) for lab, s in reached if s["cleared"]}
            stats = describe(list(values.values()))
            stats["values"] = values
            entry["metrics"][metric] = stats
        entry["seed_sensitive"] = entry["n_cleared"] > 0 and entry["n_stalled"] > 0
        stages.append(entry)
    return {"label": label, "n_runs": len(run_summaries), "stage_order": order, "stages": stages}


# ---------------------------------------------------------------------------
# Comparison against a baseline run or group
# ---------------------------------------------------------------------------

COMPARABLE_FIELDS = ("map_file", "opponent", "opponent_kwargs", "max_turns", "promotion_win_rate", "patience")


def _norm_opponent(name: Any) -> Any:
    if not isinstance(name, str):
        return name
    key = name.strip().lower()
    if key == "bot":
        return "simple"
    if key.endswith("bot") and len(key) > 3:
        return key[:-3]
    return key


def _norm_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _norm_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])) if v is not None}
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return _norm_opponent(value)
    if isinstance(value, list):
        return [_norm_value(v) for v in value]
    return value


def _norm_setting(key: str, value: Any) -> Any:
    if key in ("opponent", "eval_opponent"):
        return _norm_opponent(value)
    if key in ("opponent_kwargs", "eval_opponent_kwargs"):
        return _norm_value(value or {})
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def stage_comparability(base: Mapping[str, Any] | None, group: Mapping[str, Any] | None) -> tuple[bool, list[str], list[str]]:
    """``(comparable, differing fields, unverified fields)`` of two stages' settings."""
    base, group = base or {}, group or {}
    differing, unverified = [], []
    base = {**base, **_effective_identity(base)}
    group = {**group, **_effective_identity(group)}
    fields = [*COMPARABLE_FIELDS, "seat_aggregate"]
    # Older gates used their training policy. Its difference, if any, is already reported.
    for key in ("opponent", "opponent_kwargs"):
        if any(_norm_setting(key, s[key]) != _norm_setting(key, s[f"eval_{key}"]) for s in (base, group)):
            fields.append(f"eval_{key}")
    for key in fields:
        a, b = base.get(key), group.get(key)
        if key not in ("opponent_kwargs", "eval_opponent_kwargs") and (a is None or b is None):
            unverified.append(key)
            continue
        if _norm_setting(key, a) != _norm_setting(key, b):
            differing.append(f"{key}: {a!r} vs {b!r}")
    return not differing, differing, unverified


def _get(d: Mapping[str, Any] | None, *keys: str) -> Any:
    cur: Any = d
    for key in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(key)
    return cur


def _gate_mode_of(config: Mapping[str, Any] | None, *, legacy: bool) -> str | None:
    if config is None:
        return None
    ev = config.get("eval") or {}
    det = ev.get("eval_deterministic")
    if det is None:
        det = True if legacy else False
    return "greedy" if det else "stochastic"


def config_deltas(
    base: Mapping[str, Any] | None, group: Mapping[str, Any] | None, *, base_legacy: bool
) -> list[dict[str, Any]]:
    """Setting differences between a baseline config and the group's (raw dicts; ``None`` = unset)."""
    if base is None or group is None:
        return []
    out: list[dict[str, Any]] = []

    def add(path: str, a: Any, b: Any) -> None:
        if _norm_value(a) != _norm_value(b):
            out.append({"field": path, "baseline": a, "group": b})

    rc_a = _get(base, "env", "reward_config") or {}
    rc_b = _get(group, "env", "reward_config") or {}
    for key in sorted(set(rc_a) | set(rc_b)):
        add(f"env.reward_config.{key}", rc_a.get(key), rc_b.get(key))
    for key in ("max_steps", "max_turns", "max_actions_per_turn", "max_flat_actions", "engine_overrides", "action_space_type"):
        add(f"env.{key}", _get(base, "env", key), _get(group, "env", key))
    ppo_a, ppo_b = base.get("ppo") or {}, group.get("ppo") or {}
    for key in sorted(set(ppo_a) | set(ppo_b)):
        if key == "device":
            continue
        add(f"ppo.{key}", ppo_a.get(key), ppo_b.get(key))
    add("gate mode", _gate_mode_of(base, legacy=base_legacy), _gate_mode_of(group, legacy=False))
    for key in ("eval_freq", "n_eval_episodes", "resample_eval_seeds"):
        add(f"eval.{key}", _get(base, "eval", key), _get(group, "eval", key))
    names_a = [s.get("name") for s in (_get(base, "curriculum", "stages") or []) if isinstance(s, Mapping)]
    names_b = [s.get("name") for s in (_get(group, "curriculum", "stages") or []) if isinstance(s, Mapping)]
    only_a = [n for n in names_a if n not in names_b]
    only_b = [n for n in names_b if n not in names_a]
    if only_a:
        out.append({"field": "stages only in the baseline", "baseline": only_a, "group": None})
    if only_b:
        out.append({"field": "stages only in the group", "baseline": None, "group": only_b})
    shared_a = [n for n in names_a if n in names_b]
    shared_b = [n for n in names_b if n in names_a]
    if shared_a != shared_b:
        out.append({"field": "order of the shared stages", "baseline": shared_a, "group": shared_b})
    return out


def _stage_settings_map(runs: Sequence[RunRecord]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for run in runs:
        for stage in run.stages:
            out.setdefault(stage.name, {**stage.settings, **_effective_identity(stage.settings)})
    return out


@dataclass
class Side:
    """One side of a comparison: a group (or a single run as a group of one)."""

    label: str
    agg: dict[str, Any]
    runs: list[dict[str, Any]]
    settings: dict[str, dict[str, Any]]
    config: dict[str, Any] | None
    legacy: bool
    git: str | None
    created_at: str | None
    source: str


def side_from_runs(label: str, records: Sequence[RunRecord], summaries: Sequence[Mapping[str, Any]], source: str) -> Side:
    first = records[0] if records else None
    return Side(
        label=label,
        agg=aggregate(summaries, label=label),
        runs=[dict(s) for s in summaries],
        settings=_stage_settings_map(records),
        config=first.config if first else None,
        legacy=bool(first and first.layout != "new"),
        git=summaries[0].get("git") if summaries else None,
        created_at=summaries[0].get("created_at") if summaries else None,
        source=source,
    )


def side_from_summary(label: str, summary: Mapping[str, Any], source: str) -> Side:
    group = summary.get("group") or {}
    stages = summary.get("stages") or []
    agg = {"label": label, "n_runs": group.get("n_runs"), "stage_order": [s["stage"] for s in stages], "stages": list(stages)}
    runs = [dict(r) for r in summary.get("runs") or []]
    config = group.get("config")
    settings = {}
    for name, values in (group.get("stage_settings") or {}).items():
        # Schema 1 summaries from before stage-specific gates store the global rule in config.
        seat_rule = ((config or {}).get("eval") or {}).get("seat_aggregate", "mean" if config else None)
        settings[name] = {"seat_aggregate": seat_rule, **values}
    return Side(
        label=label,
        agg=agg,
        runs=runs,
        settings=settings,
        config=config,
        legacy=False,
        git=runs[0].get("git") if runs else None,
        created_at=runs[0].get("created_at") if runs else None,
        source=source,
    )


def _metric(stage: Mapping[str, Any] | None, name: str, stat: str = "mean") -> Any:
    if not stage:
        return None
    return ((stage.get("metrics") or {}).get(name) or {}).get(stat)


def compare(baseline: Side, group: Side) -> dict[str, Any]:
    """The comparison block of the report for ``group`` against ``baseline`` (stages matched by name)."""
    base_stages = {s["stage"]: s for s in baseline.agg["stages"]}
    rows = []
    for name in group.agg["stage_order"]:
        if name not in base_stages:
            continue
        b = base_stages[name]
        g = next(s for s in group.agg["stages"] if s["stage"] == name)
        comparable, differing, unverified = stage_comparability(baseline.settings.get(name), group.settings.get(name))
        if b.get("opponents_or_seat_rule_vary") or g.get("opponents_or_seat_rule_vary"):
            comparable = False
            differing.append("opponents or seat rules vary within the seed group")
        b_steps = _metric(b, "steps_to_promotion", "median")
        g_steps = _metric(g, "steps_to_promotion", "median")
        b_greedy = _metric(b, "greedy_win_rate")
        g_greedy = _metric(g, "greedy_win_rate")
        b_stoch = _metric(b, "stoch_win_rate")
        g_stoch = _metric(g, "stoch_win_rate")
        b_share = _metric(b, "shaping_share_abs")
        g_share = _metric(g, "shaping_share_abs")
        rows.append(
            {
                "stage": name,
                "comparable": comparable,
                "differing": differing,
                "unverified": unverified,
                "baseline_eval_opponent": _effective_identity(baseline.settings.get(name) or {})["eval_opponent"],
                "group_eval_opponent": g.get("eval_opponent"),
                "baseline_n_runs": b.get("n_runs"),
                "baseline_n_reached": b.get("n_reached"),
                "baseline_n_cleared": b.get("n_cleared"),
                "baseline_outcomes": b.get("outcomes"),
                "baseline_steps": b_steps,
                "baseline_trained_steps": _metric(b, "trained_steps", "median"),
                "baseline_greedy_wr": b_greedy,
                "baseline_greedy_draw_rate": _metric(b, "greedy_draw_rate"),
                "baseline_stoch_wr": b_stoch,
                "baseline_stoch_draw_rate": _metric(b, "stoch_draw_rate"),
                "baseline_captures_per_ep": _metric(b, "captures_per_ep_total"),
                "baseline_shaping_share_abs": b_share,
                "baseline_cum_steps": _metric(b, "cum_steps_end"),
                "group_n_runs": g.get("n_runs"),
                "group_n_reached": g.get("n_reached"),
                "group_n_cleared": g.get("n_cleared"),
                "group_steps_median": g_steps,
                "group_steps_min": _metric(g, "steps_to_promotion", "min"),
                "group_steps_max": _metric(g, "steps_to_promotion", "max"),
                "group_greedy_wr": g_greedy,
                "group_greedy_wr_min": _metric(g, "greedy_win_rate", "min"),
                "group_greedy_wr_max": _metric(g, "greedy_win_rate", "max"),
                "group_stoch_wr": g_stoch,
                "group_stoch_wr_min": _metric(g, "stoch_win_rate", "min"),
                "group_stoch_wr_max": _metric(g, "stoch_win_rate", "max"),
                "group_greedy_draw_rate": _metric(g, "greedy_draw_rate"),
                "group_stoch_draw_rate": _metric(g, "stoch_draw_rate"),
                "group_captures_per_ep": _metric(g, "captures_per_ep_total"),
                "group_shaping_share_abs": g_share,
                "delta_greedy_wr": (g_greedy - b_greedy) if g_greedy is not None and b_greedy is not None else None,
                "delta_stoch_wr": (g_stoch - b_stoch) if g_stoch is not None and b_stoch is not None else None,
                "steps_ratio": (g_steps / b_steps) if g_steps is not None and b_steps else None,
                "delta_shaping_share_abs": (g_share - b_share) if g_share is not None and b_share is not None else None,
            }
        )
    shared = [r for r in rows if r["baseline_n_reached"] and r["group_n_reached"]]
    order = group.agg["stage_order"]
    deepest = max(shared, key=lambda r: order.index(r["stage"]))["stage"] if shared else None
    names = [r["stage"] for r in rows]
    caveats = []
    if baseline.git:
        caveats.append(f"baseline code: git {baseline.git}" + (f" (group: {group.git})" if group.git else ""))
    if baseline.legacy:
        created = (baseline.created_at or "")[:10]
        caveats.append(
            "the baseline is a legacy record (no per-row gate mode): it predates the eval-gate change"
            + (
                ", and the opponent-freeze fix, engine and bot legality and the MDP fixes"
                if created and created < EVAL_GATE_CHANGE_DATE
                else " (check its git hash against the opponent-freeze, legality and MDP fixes)"
            )
            + (f"; created {created}" if created else "")
        )
    base_modes = {r.get("gate_mode") for r in baseline.runs if r.get("gate_mode")}
    if base_modes == {"greedy"}:
        caveats.append("the baseline gated on the greedy policy: compare greedy win rates only")
    if any(st.get("eval_resampled") for r in baseline.runs for st in r.get("stages") or [] if isinstance(st, Mapping)):
        caveats.append("the baseline resampled its eval set every eval block")
    if any(
        st.get("reached") and not st.get("steps_exact")
        for r in baseline.runs
        for st in r.get("stages") or []
        if isinstance(st, Mapping)
    ):
        caveats.append(
            "the baseline's stage steps are approximate (no stage step bounds recorded: the stage's last eval row "
            "minus the previous stage's last eval row)"
        )
    caveats.append("numbers are the promoting (gate-selected) evals, 'at gate'; treat the comparison as qualitative")
    return {
        "label": baseline.label,
        "source": baseline.source,
        "n_baseline_runs": len(baseline.runs),
        "config_deltas": config_deltas(baseline.config, group.config, base_legacy=baseline.legacy),
        "caveats": caveats,
        "stages": rows,
        "shared_stages": names,
        "deepest_shared_stage_reached": deepest,
        "cleared_among_shared": {
            "baseline": {
                r.get("label"): sum(1 for s in r.get("stages") or [] if s.get("cleared") and s.get("stage") in names)
                for r in baseline.runs
            },
            "group": {
                r.get("label"): sum(1 for s in r.get("stages") or [] if s.get("cleared") and s.get("stage") in names)
                for r in group.runs
            },
        },
    }


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------


def _nonfinite_detail(keys: Sequence[str]) -> str:
    shown = ", ".join(keys[:8]) + (f" and {len(keys) - 8} more" if len(keys) > 8 else "")
    return f"NaN or inf in the records, reported as missing: {shown}"


def _rollback_detail(run: Mapping[str, Any]) -> str:
    """What a run's rolled-back resumes dropped, in total and per resume."""
    steps, evals = run.get("rollback_steps_dropped"), run.get("rollback_evals_dropped")
    dropped = " and ".join(
        part
        for part in (
            None if steps is None else f"{steps:,} env step(s)",
            None if evals is None else f"{evals} eval row(s)",
        )
        if part
    )
    head = f"{run['rollback_count']} resume(s) found run_manifest.json ahead of latest.zip and rolled back to it"
    head += f", dropping {dropped} recorded after it (trained and measured again)" if dropped else ""
    parts = []
    for entry in run.get("resume_rollbacks") or []:
        where = f"'{entry['stage']}'" if entry.get("stage") else "stage unknown"
        if entry.get("attempt") is not None:
            where += f" attempt {entry['attempt']}"
        if entry.get("manifest_timesteps") is not None and entry.get("checkpoint_timesteps") is not None:
            where += f": step {entry['manifest_timesteps']:,} -> {entry['checkpoint_timesteps']:,}"
        if entry.get("evals_dropped") is not None:
            where += f", {entry['evals_dropped']} eval(s)"
        parts.append(where)
    return f"{head} ({'; '.join(parts)})" if parts else head


def _diverged_detail(count: int, first: Any) -> str:
    return f"{count} rollout(s) with NaN/inf in train/*" + (f" from step {int(first):,}" if first is not None else "")


def collect_flags(
    runs: Sequence[Mapping[str, Any]], agg: Mapping[str, Any], missing_runs: Sequence[str] = ()
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for name in missing_runs:
        flags.append(
            {
                "kind": "missing_run",
                "run": name,
                "stage": None,
                "detail": "listed in the group manifest but has no run records here (not started, or not fetched): "
                "not in any number of this report",
            }
        )
    for run in runs:
        if run.get("nonfinite_values"):
            flags.append(
                {
                    "kind": "nonfinite_value",
                    "run": run["label"],
                    "stage": None,
                    "detail": _nonfinite_detail(run["nonfinite_values"]),
                }
            )
        # Diverged rollouts of a stage that is not in the per-stage loop below
        # (it never reached an eval) are reported for the run.
        run_tm = run.get("train_metrics_summary") or {}
        staged = sum(int((s.get("train_metrics") or {}).get("nonfinite_rollouts") or 0) for s in run["stages"])
        if int(run_tm.get("nonfinite_rollouts") or 0) > staged:
            flags.append(
                {
                    "kind": "train_diverged",
                    "run": run["label"],
                    "stage": None,
                    "detail": _diverged_detail(int(run_tm["nonfinite_rollouts"]), run_tm.get("first_nonfinite_timesteps"))
                    + " (the whole run)",
                }
            )
        if run.get("unreadable_artifacts"):
            flags.append(
                {
                    "kind": "unreadable_artifact",
                    "run": run["label"],
                    "stage": None,
                    "detail": "; ".join(run["unreadable_artifacts"]),
                }
            )
        if run.get("metadata_write_failures"):
            flags.append(
                {
                    "kind": "metadata_write_failures",
                    "run": run["label"],
                    "stage": None,
                    "detail": str(run["metadata_write_failures"]),
                }
            )
        if run.get("resume_count"):
            flags.append(
                {
                    "kind": "resumed",
                    "run": run["label"],
                    "stage": None,
                    "detail": f"{run['resume_count']} resume(s); not bit-reproducible",
                }
            )
        if run.get("rollback_count"):
            flags.append(
                {
                    "kind": "resume_rollback",
                    "run": run["label"],
                    "stage": None,
                    "detail": _rollback_detail(run),
                }
            )
        for s in run["stages"]:
            if not s["reached"]:
                continue
            if s.get("nonfinite_values"):
                flags.append(
                    {
                        "kind": "nonfinite_value",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": _nonfinite_detail(s["nonfinite_values"]),
                    }
                )
            stage_tm = s.get("train_metrics") or {}
            if stage_tm.get("nonfinite_rollouts"):
                flags.append(
                    {
                        "kind": "train_diverged",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": _diverged_detail(
                            int(stage_tm["nonfinite_rollouts"]), stage_tm.get("first_nonfinite_timesteps")
                        ),
                    }
                )
            if s.get("skip_ahead"):
                flags.append(
                    {
                        "kind": "skip_ahead",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": f"cleared in {s.get('steps_to_promotion'):,} env steps "
                        "(<= patience x eval_freq: the carried-in policy passed the gate almost at once)",
                    }
                )
            if s.get("draw_breakeven_evals"):
                exact = "" if s.get("draw_return_exact", True) else " (legacy lower bound)"
                exact += " (potential term included)" if s.get("draw_return_has_potential") else ""
                flags.append(
                    {
                        "kind": "draw_breakeven",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": f"{s['draw_breakeven_evals']} eval(s) where a draw returned >= 0{exact}; e.g. at {s.get('draw_breakeven_at')}",
                    }
                )
            if (s.get("flat_truncated_rate") or 0) > 0:
                flags.append(
                    {
                        "kind": "flat_truncated",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": f"flat_truncated_rate {s['flat_truncated_rate']:.4f}",
                    }
                )
            rate = s.get("end_reason_rate_max_steps_truncate")
            if rate is not None and rate > MAX_STEPS_TRUNCATE_FLAG:
                flags.append(
                    {
                        "kind": "max_steps_truncate",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": f"{rate:.1%} of final-eval episodes truncated at max_steps",
                    }
                )
            if s.get("reward_sum_mismatch"):
                flags.append(
                    {
                        "kind": "reward_sum_mismatch",
                        "run": run["label"],
                        "stage": s["stage"],
                        "detail": f"reward components do not sum to avg_reward at {s.get('reward_sum_mismatch_at')}",
                    }
                )
    for st in agg["stages"]:
        if st.get("seed_sensitive"):
            detail = ", ".join(f"{lab}: {o}" for lab, o in st["outcomes"].items())
            flags.append({"kind": "seed_sensitive", "run": None, "stage": st["stage"], "detail": detail})
    flags.extend(_value_target_flags(runs))
    return flags


def _value_target_flags(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``value_target_mixed``: value_mae / value_bias measured against different returns, in one table.

    The evaluator once compared V(s0) with the undiscounted episode return
    and now compares it with the discounted one the critic is trained on
    (``policy_value_target``). A run resumed across that change has stages of
    both kinds, and a group may hold runs of both: per run, and per stage
    across runs (whose across-seed statistics then mix the two).
    """
    flags: list[dict[str, Any]] = []
    by_stage: dict[str, dict[str, list[str]]] = {}
    for run in runs:
        in_run: dict[str, list[str]] = {}
        for s in run["stages"]:
            target = s.get("policy_value_target") if s.get("reached") else None
            if target:
                in_run.setdefault(target, []).append(s["stage"])
                by_stage.setdefault(s["stage"], {}).setdefault(target, []).append(run["label"])
        if len(in_run) > 1:
            listed = "; ".join(f"{target}: {', '.join(names)}" for target, names in sorted(in_run.items()))
            flags.append(
                {
                    "kind": "value_target_mixed",
                    "run": run["label"],
                    "stage": None,
                    "detail": f"policy_value_mae / policy_value_bias compare V(s0) with different returns in this run's "
                    f"stages ({listed}); compare them within one target only",
                }
            )
    for stage_name, targets in by_stage.items():
        if len(targets) > 1 or "mixed" in targets:
            listed = "; ".join(f"{target}: {', '.join(labels)}" for target, labels in sorted(targets.items()))
            flags.append(
                {
                    "kind": "value_target_mixed",
                    "run": None,
                    "stage": stage_name,
                    "detail": f"policy_value_mae / policy_value_bias compare V(s0) with different returns across runs "
                    f"({listed}); their across-seed statistics mix them",
                }
            )
    return flags


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _is_missing(x: Any) -> bool:
    """None, or a NaN / infinite float: nothing a table cell can show as a number."""
    return x is None or (isinstance(x, float) and not math.isfinite(x))


def _pct(x: Any, digits: int = 0) -> str:
    return "—" if _is_missing(x) else f"{100 * float(x):.{digits}f}%"


def _num_fmt(x: Any, digits: int = 2) -> str:
    if _is_missing(x):
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) >= 1000):
        return f"{int(x):,}"
    return f"{float(x):.{digits}f}"


def _steps(x: Any) -> str:
    if _is_missing(x):
        return "—"
    x = float(x)
    if abs(x) >= 1e6:
        return f"{x / 1e6:.2f}M"
    if abs(x) >= 1e4:
        return f"{x / 1e3:.0f}k"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"


def _range(stats: Mapping[str, Any] | None, fmt: Any, centre: str = "mean") -> str:
    if not stats or stats.get(centre) is None:
        return "—"
    if stats.get("n", 0) <= 1 or stats.get("min") == stats.get("max"):
        return fmt(stats[centre])
    return f"{fmt(stats[centre])} [{fmt(stats['min'])}–{fmt(stats['max'])}]"


def _wdl(s: Mapping[str, Any], mode: str) -> str:
    if s.get(f"{mode}_win_rate") is None:
        return "—"
    if s.get(f"{mode}_wins") is None:
        return _pct(s[f"{mode}_win_rate"])
    ci = ""
    if s.get(f"{mode}_wr_lo") is not None:
        ci = f" [{_pct(s[f'{mode}_wr_lo'])}–{_pct(s[f'{mode}_wr_hi'])}]"
    return f"{s[f'{mode}_wins']}/{s[f'{mode}_draws']}/{s[f'{mode}_losses']} {_pct(s[f'{mode}_win_rate'])}{ci}"


def _caps(s: Mapping[str, Any]) -> str:
    if s.get("captures_per_ep_total") is None:
        return "—"
    return "/".join(f"{float(s.get(f'captures_per_ep_{k}') or 0):.1f}" for k in CAPTURE_TYPES)


def _diverged_cell(tm: Any) -> str:
    """The diagnostics table's count of NaN / inf rollouts ("⚠ 2 (from 12,288)"); "—" without train metrics."""
    if not isinstance(tm, Mapping) or tm.get("nonfinite_rollouts") is None:
        return "—"
    count = int(tm["nonfinite_rollouts"])
    if not count:
        return "0"
    first = tm.get("first_nonfinite_timesteps")
    return f"⚠ {count}" + (f" (from {int(first):,})" if first is not None else "")


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def resumes_cell(run: Mapping[str, Any]) -> Any:
    """A run's resumes, with the rolled-back ones marked: ``2 (1 rolled back)``.

    ``run`` is a :func:`run_metrics` or :func:`run_progress` result: the
    per-seed table of the report and the ``run_seeds.py status`` table.
    """
    count = run.get("resume_count", 0)
    rolled = run.get("rollback_count") or 0
    return f"{count} ({rolled} rolled back)" if rolled else count


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


_CI_METHOD_TEXT = {
    "wilson": "Wilson on the pooled counts",
    "paired_seat_bonferroni_wilson": "per-seat Wilson with a Bonferroni adjustment (seats share their eval seeds)",
}


def render_report(summary: Mapping[str, Any]) -> str:
    """``report.md`` from a :func:`build_summary` result."""
    group = summary["group"]
    runs = summary["runs"]
    stages = summary["stages"]
    out: list[str] = []
    title = group.get("id") or "seed runs"
    out.append(f"# Seed validation report: {title}")
    out.append("")
    out.append(f"Generated {summary['generated_at']} by scripts/eval/summarize_seeds.py (schema {summary['schema_version']}).")
    out.append("")
    out.append("## Provenance and gate settings")
    out.append("")
    gate = group.get("gate") or {}
    runs_text = ", ".join(f"{r['label']} ({r['run_id']})" for r in runs)
    missing_runs = list(group.get("missing_runs") or [])
    if missing_runs:
        expected = group.get("n_expected") or len(runs) + len(missing_runs)
        runs_text += f" — {len(runs)} of {expected} expected; missing: {', '.join(missing_runs)}"
    # The interval behind each rate depends on what the row records (DEFINITIONS["ci_method"]).
    methods = sorted(
        {str(st[key]) for r in runs for st in r["stages"] for key in ("stoch_ci_method", "greedy_ci_method") if st.get(key)}
    )
    confidence_pct = int(round(100 * summary["inputs"]["confidence"]))
    if not methods:
        intervals = "no win-rate intervals (no eval counts)"
    else:
        intervals = f"rates with two-sided {confidence_pct}% intervals: " + ", ".join(
            _CI_METHOD_TEXT.get(m, m) for m in methods
        )
        if len(methods) > 1:
            intervals += " (which one, per stage and mode: the *_ci_method columns of per_seed_stage.csv)"
    prov = [
        ("runs", runs_text),
        ("config", f"{group.get('config_path') or '—'} (digest {str(group.get('config_digest') or '—')[:12]})"),
        ("git", ", ".join(sorted({str(r.get("git")) for r in runs if r.get("git")})) or "—"),
        (
            "gate",
            f"{gate.get('mode') or '—'} policy; both modes recorded: {_num_fmt(gate.get('eval_both_modes'))}; "
            f"criterion {gate.get('promotion_criterion') or '—'}; eval_freq {_num_fmt(gate.get('eval_freq'))}; "
            f"n_eval_episodes {_num_fmt(gate.get('n_eval_episodes'))}; seats {gate.get('eval_seats') or '—'}; "
            f"n_eval_envs {_num_fmt(gate.get('n_eval_envs'))}",
        ),
        ("replicate check", group["replicate_check"]["verdict"]),
        (
            "numbers",
            f"the final (promoting) eval of each stage, 'at gate' (gate-selected, biased upward near the threshold); {intervals}",
        ),
    ]
    out += _table(["", ""], prov)
    for diff in group["replicate_check"]["differences"][:20]:
        out.append(f"- config difference: {diff}")
    for note in group["replicate_check"]["notes"]:
        out.append(f"- note: {note}")
    out.append("")

    out.append("## 1. Per-seed outcome")
    out.append("")
    out += _table(
        [
            "seed",
            "status",
            "cleared",
            "deepest stage",
            "stalled at",
            "env steps",
            "wall h",
            "active h",
            "resumes",
            "retries",
            "meta fails",
            "gate",
        ],
        (
            [
                r["label"],
                r["status"],
                f"{r['stages_cleared']}/{r['stages_total']}",
                r.get("deepest_stage") or "—",
                r.get("stalled_stage") or "—",
                _steps(r.get("total_steps")),
                _num_fmt(r.get("wall_clock_h"), 1),
                _num_fmt(r.get("active_h"), 1),
                resumes_cell(r),
                r.get("retries_used", 0),
                "—" if r.get("metadata_write_failures") is None else r["metadata_write_failures"],
                r.get("gate_mode") or "—",
            ]
            for r in runs
        ),
    )
    out.append("")

    out.append("## 2. Per stage across seeds")
    out.append("")
    gate_rows = []
    for run in runs:
        for stage in run["stages"]:
            if stage.get("eval_opponent") and (
                stage["eval_opponent"] != stage.get("opponent")
                or stage.get("eval_opponent_kwargs") != stage.get("opponent_kwargs")
                or stage.get("seat_aggregate") == "min"
            ):
                train = stage["opponent"]
                if stage.get("opponent_kwargs"):
                    train += " " + json.dumps(stage["opponent_kwargs"], sort_keys=True)
                measured = stage["eval_opponent"]
                if stage.get("eval_opponent_kwargs"):
                    measured += " " + json.dumps(stage["eval_opponent_kwargs"], sort_keys=True)
                gate_rows.append([run["label"], stage["stage"], train, measured, stage.get("seat_aggregate") or "unknown"])
    if gate_rows:
        out.append("Win rates pool outcomes against the evaluation opponent. A minimum-seat gate uses the weaker seat.")
        out.append("")
        out += _table(["run", "stage", "training opponent", "evaluation opponent", "gate seat rule"], gate_rows)
        out.append("")
    out.append(
        "Mean [min–max] over the seeds that reached the stage; steps: median [min–max] over the seeds that cleared it. "
        "Captures per episode are tower/building/HQ in the gate-mode eval. t-intervals are in per_stage.csv and summary.json."
    )
    out.append("")
    header = [
        "#",
        "stage",
        "cleared/reached",
        "steps to promote",
        "stoch WR",
        "greedy WR",
        "stoch draw",
        "captures/ep",
        "shaping abs",
        "dense share",
        "stoch WR per seed",
    ]
    table_rows = []
    for st in stages:
        met = st["metrics"]
        caps = "/".join(
            "—"
            if (met.get(f"captures_per_ep_{k}") or {}).get("mean") is None
            else f"{met[f'captures_per_ep_{k}']['mean']:.1f}"
            for k in CAPTURE_TYPES
        )
        per_seed = " ".join(f"{lab}={_pct(v)}" for lab, v in (met["stoch_win_rate"].get("values") or {}).items())
        table_rows.append(
            [
                st["index"] + 1,
                st["stage"],
                f"{st['n_cleared']}/{st['n_reached']}" + (" ⚠" if st.get("seed_sensitive") else ""),
                _range(met["steps_to_promotion"], _steps, "median"),
                _range(met["stoch_win_rate"], _pct),
                _range(met["greedy_win_rate"], _pct),
                _range(met["stoch_draw_rate"], _pct),
                caps,
                _range(met["shaping_share_abs"], lambda x: f"{x:.2f}"),
                _range(met["dense_share_abs"], lambda x: f"{x:.2f}"),
                per_seed or "—",
            ]
        )
    out += _table(header, table_rows)
    out.append("")

    out.append("## 3. Per-seed detail")
    out.append("")
    out.append(
        "draw return/ep: the mean return of the final eval's draws without the potential term (its undiscounted "
        "eval sum drifts with game length); (+Φ) marks a row that records whole-episode returns only, (≥) a legacy "
        "lower bound."
    )
    for r in runs:
        out.append("")
        out.append(f"### {r['label']} — {r['run_id']} ({r['status']}, {r['layout']} layout)")
        out.append("")
        detail = []
        for s in r["stages"]:
            if not s["reached"]:
                continue
            steps = s.get("steps_to_promotion") if s["cleared"] else s.get("trained_steps")
            steps_txt = _steps(steps) + ("" if s["cleared"] else " (censored)") + ("" if s.get("steps_exact") else " ~")
            detail.append(
                [
                    s["index"] + 1,
                    s["stage"],
                    s["outcome"],
                    steps_txt,
                    _wdl(s, "stoch"),
                    _wdl(s, "greedy"),
                    "/".join(_pct(s.get(f"seat{seat}_win_rate")) for seat in (1, 2)),
                    s.get("retries", 0),
                    _caps(s),
                    "—" if s.get("shaping_share_abs") is None else f"{s['shaping_share_abs']:.2f}",
                    "—" if s.get("dense_share_abs") is None else f"{s['dense_share_abs']:.2f}",
                    "—"
                    if s.get("draw_return_per_ep") is None
                    else f"{s['draw_return_per_ep']:+.1f}"
                    + ("" if s.get("draw_return_exact", True) else " (≥)")
                    + (" (+Φ)" if s.get("draw_return_has_potential") else ""),
                    _steps(s.get("cum_steps_end")),
                ]
            )
        out += _table(
            [
                "#",
                "stage",
                "outcome",
                "steps",
                "stoch W/D/L",
                "greedy W/D/L",
                "gate WR seat 1/2",
                "retries",
                "captures/ep T/B/H",
                "shaping abs",
                "dense share",
                "draw return/ep",
                "cum steps",
            ],
            detail,
        )
        by_map = r.get("steps_per_hour_by_map") or {}
        if by_map:
            out.append("")
            out.append("Steps/h by map: " + ", ".join(f"{Path(k).stem} {_steps(v)}" for k, v in by_map.items()))
        throughput = r.get("throughput_by_map") or {}
        if throughput:
            out.append("")
            out.append(
                "Throughput by map (train env steps/s, evals excluded / eval agent steps/s): "
                + ", ".join(
                    f"{Path(k).stem} {_num_fmt(v.get('train_steps_per_s'), 0)} / {_num_fmt(v.get('eval_agent_steps_per_s'), 0)}"
                    for k, v in throughput.items()
                )
            )
        diag_rows = []
        for s in r["stages"]:
            if not s.get("reached"):
                continue
            tm = s.get("train_metrics")
            ph = s.get("policy_health")
            if tm or ph:
                diag_rows.append(
                    [
                        s["stage"],
                        _num_fmt(s.get("units_built_per_ep"), 1),
                        _num_fmt(s.get("kills_per_ep"), 1),
                        _pct(s.get("passive_turn_rate")),
                        _num_fmt(ph.get("mean_norm_entropy") if isinstance(ph, Mapping) else None, 2),
                        _pct(ph.get("greedy_disagreement_rate") if isinstance(ph, Mapping) else None),
                        _num_fmt(ph.get("value_mae") if isinstance(ph, Mapping) else None, 1),
                        _num_fmt(tm.get("approx_kl_mean") if isinstance(tm, Mapping) else None, 4),
                        _num_fmt(tm.get("explained_variance_last") if isinstance(tm, Mapping) else None, 2),
                        _num_fmt(tm.get("ent_coef_last") if isinstance(tm, Mapping) else None, 4),
                        _diverged_cell(tm),
                    ]
                )
        if diag_rows:
            out.append("")
            out.append("Tactical, policy health, and PPO optimization diagnostics:")
            out.append("")
            out += _table(
                [
                    "stage",
                    "units/ep",
                    "kills/ep",
                    "passive turns",
                    "norm H",
                    "greedy diff",
                    "val MAE",
                    "KL mean",
                    "EV last",
                    "ent_coef",
                    "NaN/inf rollouts",
                ],
                diag_rows,
            )
            if any(
                isinstance(s.get("train_metrics"), Mapping) and s["train_metrics"].get("nonfinite_rollouts")
                for s in r["stages"]
            ):
                out.append("")
                out.append(
                    "⚠ Training diverged: the KL, EV and ent_coef cells are over the finite rollouts only; "
                    "the NaN/inf rollouts are counted in the last column."
                )
        held_out = r.get("held_out_evals") or []
        if held_out:
            out.append("")
            out.append("Held-out checkpoint evaluations (vs at-gate WR):")
            out.append("")
            ho_rows = []
            for report in held_out:
                src = report.get("source_file") or Path(str(report.get("checkpoint") or "")).name or "—"
                for hs in report.get("stages") or []:
                    ho_rows.append(
                        [
                            src,
                            hs.get("stage") or "—",
                            _pct(hs.get("stoch_win_rate")),
                            "—"
                            if hs.get("delta_vs_gate_stoch") is None
                            else f"{100 * float(hs['delta_vs_gate_stoch']):+.0f} pp",
                            _pct(hs.get("greedy_win_rate")),
                            "—"
                            if hs.get("delta_vs_gate_greedy") is None
                            else f"{100 * float(hs['delta_vs_gate_greedy']):+.0f} pp",
                        ]
                    )
            if ho_rows:
                out += _table(["report", "stage", "held-out stoch", "Δ vs gate", "held-out greedy", "Δ vs gate"], ho_rows)
        for note in r.get("notes") or []:
            out.append(f"- note: {note}")
    out.append("")

    out.append("## 4. Comparison")
    out.append("")
    if not summary["comparisons"]:
        out.append("No --compare baseline given.")
        out.append("")
    for comp in summary["comparisons"]:
        out.append(f"### Against {comp['label']} ({comp['n_baseline_runs']} run(s))")
        out.append("")
        for c in comp["caveats"]:
            out.append(f"- {c}")
        out.append(
            f"- deepest shared stage reached: {comp['deepest_shared_stage_reached'] or '—'}; stages cleared among the "
            f"{len(comp['shared_stages'])} shared: baseline "
            + ", ".join(f"{k}={v}" for k, v in comp["cleared_among_shared"]["baseline"].items())
            + "; group "
            + ", ".join(f"{k}={v}" for k, v in comp["cleared_among_shared"]["group"].items())
        )
        out.append("")
        if comp["config_deltas"]:
            out.append("Config deltas (baseline → group):")
            out.append("")
            out += _table(
                ["field", "baseline", "group"],
                ([d["field"], json.dumps(d["baseline"]), json.dumps(d["group"])] for d in comp["config_deltas"]),
            )
            out.append("")
        has_base_stoch = any(r.get("baseline_stoch_wr") is not None for r in comp["stages"])
        has_base_greedy = any(r.get("baseline_greedy_wr") is not None for r in comp["stages"])
        use_stoch_cols = has_base_stoch and not has_base_greedy
        rows = []
        for r in comp["stages"]:
            if r["baseline_n_runs"] == 1:
                b_out = next(iter((r.get("baseline_outcomes") or {}).values()), "—")
            else:
                b_out = f"{r['baseline_n_cleared']}/{r['baseline_n_reached']}"
            b_steps = r["baseline_steps"] if r["baseline_steps"] is not None else r.get("baseline_trained_steps")
            b_steps_txt = _steps(b_steps) + ("" if r["baseline_steps"] is not None or b_steps is None else " (censored)")
            g_steps = (
                "—"
                if r["group_steps_median"] is None
                else (
                    _steps(r["group_steps_median"])
                    + (
                        ""
                        if r["group_steps_min"] == r["group_steps_max"]
                        else f" [{_steps(r['group_steps_min'])}–{_steps(r['group_steps_max'])}]"
                    )
                )
            )
            if use_stoch_cols:
                rows.append(
                    [
                        r["stage"] + ("" if r["comparable"] else " ✗"),
                        b_out,
                        b_steps_txt,
                        _pct(r["baseline_stoch_wr"]),
                        _pct(r["baseline_stoch_draw_rate"]),
                        _num_fmt(r["baseline_captures_per_ep"], 1),
                        _num_fmt(r["baseline_shaping_share_abs"]),
                        f"{r['group_n_cleared']}/{r['group_n_runs']}",
                        g_steps,
                        _range(
                            {
                                "mean": r["group_stoch_wr"],
                                "min": r["group_stoch_wr_min"],
                                "max": r["group_stoch_wr_max"],
                                "n": 2,
                            },
                            _pct,
                        ),
                        _pct(r["group_stoch_draw_rate"]),
                        _num_fmt(r["group_captures_per_ep"], 1),
                        _num_fmt(r["group_shaping_share_abs"]),
                        "—" if r["delta_stoch_wr"] is None else f"{100 * r['delta_stoch_wr']:+.0f} pp",
                        "—" if r["steps_ratio"] is None else f"{r['steps_ratio']:.2f}×",
                        "—" if r["delta_shaping_share_abs"] is None else f"{r['delta_shaping_share_abs']:+.2f}",
                    ]
                )
            else:
                row_vals = [
                    r["stage"] + ("" if r["comparable"] else " ✗"),
                    b_out,
                    b_steps_txt,
                    _pct(r["baseline_greedy_wr"]),
                    _pct(r["baseline_greedy_draw_rate"]),
                    _num_fmt(r["baseline_captures_per_ep"], 1),
                    _num_fmt(r["baseline_shaping_share_abs"]),
                    f"{r['group_n_cleared']}/{r['group_n_runs']}",
                    g_steps,
                    _range(
                        {
                            "mean": r["group_greedy_wr"],
                            "min": r["group_greedy_wr_min"],
                            "max": r["group_greedy_wr_max"],
                            "n": 2,
                        },
                        _pct,
                    ),
                    _range(
                        {"mean": r["group_stoch_wr"], "min": r["group_stoch_wr_min"], "max": r["group_stoch_wr_max"], "n": 2},
                        _pct,
                    ),
                    _pct(r["group_greedy_draw_rate"]),
                    _num_fmt(r["group_captures_per_ep"], 1),
                    _num_fmt(r["group_shaping_share_abs"]),
                    "—" if r["delta_greedy_wr"] is None else f"{100 * r['delta_greedy_wr']:+.0f} pp",
                    "—" if r["steps_ratio"] is None else f"{r['steps_ratio']:.2f}×",
                    "—" if r["delta_shaping_share_abs"] is None else f"{r['delta_shaping_share_abs']:+.2f}",
                ]
                if has_base_stoch:
                    row_vals.extend(
                        [
                            _pct(r["baseline_stoch_wr"]),
                            "—" if r["delta_stoch_wr"] is None else f"{100 * r['delta_stoch_wr']:+.0f} pp",
                        ]
                    )
                rows.append(row_vals)
        if use_stoch_cols:
            headers = [
                "stage",
                "base outcome",
                "base steps",
                "base stoch WR",
                "base stoch draw",
                "base captures/ep",
                "base shaping",
                "cleared",
                "steps median",
                "stoch WR",
                "stoch draw",
                "captures/ep",
                "shaping",
                "Δ stoch WR",
                "steps ratio",
                "Δ shaping",
            ]
        else:
            headers = [
                "stage",
                "base outcome",
                "base steps",
                "base greedy WR",
                "base greedy draw",
                "base captures/ep",
                "base shaping",
                "cleared",
                "steps median",
                "greedy WR",
                "stoch WR",
                "greedy draw",
                "captures/ep",
                "shaping",
                "Δ greedy WR",
                "steps ratio",
                "Δ shaping",
            ]
            if has_base_stoch:
                headers.extend(["base stoch WR", "Δ stoch WR"])
        out += _table(headers, rows)
        incomparable = [r for r in comp["stages"] if not r["comparable"]]
        if incomparable:
            out.append("")
            out.append("✗ not comparable (settings differ):")
            for r in incomparable:
                out.append(f"- {r['stage']}: {'; '.join(r['differing'])}")
        unverified = sorted({f for r in comp["stages"] for f in r["unverified"]})
        if unverified:
            out.append(f"- unverified (a side does not record it): {', '.join(unverified)}")
        out.append("")

    out.append("## 5. Flags")
    out.append("")
    if not summary["flags"]:
        out.append("None.")
    for f in summary["flags"]:
        where = " / ".join(x for x in (f.get("run"), f.get("stage")) if x)
        out.append(f"- **{f['kind']}** {where}: {f['detail']}")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# The whole summary, and its files
# ---------------------------------------------------------------------------


def _generated_at() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch and epoch.strip().isdigit():
        return datetime.fromtimestamp(int(epoch), UTC).isoformat(timespec="seconds")
    return datetime.now(UTC).isoformat(timespec="seconds")


def _gate_settings(config: Mapping[str, Any] | None, legacy: bool) -> dict[str, Any]:
    config = config or {}
    ev = config.get("eval") or {}
    cur = config.get("curriculum") or {}
    return {
        "mode": _gate_mode_of(config, legacy=legacy) if config else None,
        "eval_both_modes": ev.get("eval_both_modes", LEGACY_EVAL_DEFAULTS["eval_both_modes"] if legacy else None),
        "promotion_criterion": cur.get("promotion_criterion"),
        "eval_freq": ev.get("eval_freq"),
        "n_eval_episodes": ev.get("n_eval_episodes"),
        "eval_seats": ev.get("eval_seats"),
        "n_eval_envs": ev.get("n_eval_envs"),
        "resample_eval_seeds": ev.get("resample_eval_seeds"),
    }


def build_summary(
    records: Sequence[RunRecord],
    *,
    confidence: float = 0.95,
    group_id: str | None = None,
    config_path: str | None = None,
    config_digest: str | None = None,
    baselines: Sequence[Side] = (),
    inputs: Mapping[str, Any] | None = None,
    allow_mixed: bool = False,
    sessions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    missing_runs: Sequence[str] = (),
) -> dict[str, Any]:
    """Everything the report and the files show (``summary.json``'s content).

    ``sessions`` maps a run id (its directory name) to its launch sessions in
    the group manifest (active hours). Runs that share a label (the same
    seed) are labelled ``s<seed>@<run id>`` throughout. ``missing_runs``
    names the seeds the group manifest lists but that have no run records:
    the report says how many of the expected runs it covers.
    """
    ordered = sorted(records, key=lambda r: (r.seed is None, r.seed if r.seed is not None else 0, r.run_id))
    for record, lab in zip(ordered, unique_labels([r.label for r in ordered], [r.run_id for r in ordered]), strict=True):
        if lab != record.label:
            record.label_override = lab
    summaries = [run_metrics(r, confidence=confidence, sessions=(sessions or {}).get(r.run_id)) for r in ordered]
    diffs, notes = replicate_differences(ordered)
    if diffs:
        verdict = f"FAILED: {len(diffs)} difference(s) beyond seed, device and what the curriculum runner does not read" + (
            " (allowed by --allow-mixed)" if allow_mixed else ""
        )
    elif len([r for r in ordered if r.config_source == "resolved_config.yaml"]) >= 2:
        verdict = "ok: the runs' resolved configs differ only in seed, device and what the curriculum runner does not read"
    else:
        verdict = "not checked (fewer than two resolved configs)"
    if group_id is None:
        # Run dirs named <group>_s<seed> of one group name it.
        groups = {r.group for r in ordered}
        group_id = groups.pop() if len(groups) == 1 else None
    side = side_from_runs(group_id or "group", ordered, summaries, source="inputs")
    agg = side.agg
    first = ordered[0] if ordered else None
    config = dict(first.config) if first and first.config else None
    if config is not None:
        config.pop("seed", None)
    group = {
        "id": group_id,
        "config_path": config_path or (first.config_source if first else None),
        "config_digest": config_digest,
        "n_runs": len(ordered),
        "n_expected": len(ordered) + len(missing_runs),
        "missing_runs": list(missing_runs),
        "replicate_check": {"verdict": verdict, "differences": diffs, "notes": notes, "passed": not diffs},
        "gate": _gate_settings(first.config if first else None, legacy=bool(first and first.layout != "new")),
        "stage_order": agg["stage_order"],
        "stage_settings": side.settings,
        "config": config,
    }
    comparisons = [compare(b, side) for b in baselines]
    flags = collect_flags(summaries, agg, missing_runs)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _generated_at(),
        "inputs": {"confidence": confidence, **dict(inputs or {})},
        "group": group,
        "definitions": DEFINITIONS,
        "runs": [{k: v for k, v in s.items()} for s in summaries],
        "stages": agg["stages"],
        "comparisons": comparisons,
        "flags": flags,
    }
    # run_metrics already reports a run's NaN / inf values; this covers the
    # rest (a raw config, a baseline) so the files are strict JSON throughout.
    elsewhere: list[str] = []
    summary = _json_safe(summary, "", elsewhere)
    if elsewhere:
        summary["flags"].append(
            {"kind": "nonfinite_value", "run": None, "stage": None, "detail": _nonfinite_detail(elsewhere)}
        )
    return summary


_RUN_COLUMNS = (
    "label",
    "run_id",
    "seed",
    "status",
    "layout",
    "gate_mode",
    "stages_total",
    "stages_reached",
    "stages_cleared",
    "deepest_stage",
    "stalled_stage",
    "total_steps",
    "wall_clock_h",
    "active_h",
    "active_source",
    "resume_count",
    "rollback_count",
    "rollback_steps_dropped",
    "rollback_evals_dropped",
    "retries_used",
    "metadata_write_failures",
    "git",
    "path",
)

_STAGE_COLUMNS = (
    "stage",
    "index",
    "map_file",
    "opponent",
    "opponent_kwargs",
    "eval_opponent",
    "eval_opponent_kwargs",
    "seat_aggregate",
    "outcome",
    "outcome_source",
    "gate_mode",
    "n_evals",
    "steps_to_promotion",
    "trained_steps",
    "steps_exact",
    "censored",
    "cum_steps_end",
    "retries",
    "skip_ahead",
    "stoch_wins",
    "stoch_draws",
    "stoch_losses",
    "stoch_episodes",
    "stoch_win_rate",
    "stoch_wr_lo",
    "stoch_wr_hi",
    "stoch_ci_method",
    "stoch_draw_rate",
    "greedy_wins",
    "greedy_draws",
    "greedy_losses",
    "greedy_episodes",
    "greedy_win_rate",
    "greedy_wr_lo",
    "greedy_wr_hi",
    "greedy_ci_method",
    "greedy_draw_rate",
    "window_stoch_win_rate",
    "window_greedy_win_rate",
    "seat1_win_rate",
    "seat2_win_rate",
    "peak_gate_wr",
    "captures_per_ep_tower",
    "captures_per_ep_building",
    "captures_per_ep_hq",
    "opponent_captures_per_ep_neutral",
    "opponent_captures_per_ep_owned",
    "units_built_per_ep",
    "warrior_share",
    "kills_per_ep",
    "units_lost_per_ep",
    "damage_dealt_per_ep",
    "damage_taken_per_ep",
    "counter_kills_per_ep",
    "seize_available_rate",
    "passive_turn_rate",
    "ep_mean_own_units",
    "ep_mean_gold_banked",
    "policy_norm_entropy",
    "policy_greedy_disagreement",
    "policy_value_mae",
    "policy_value_bias",
    "policy_value_target",
    "train_approx_kl_mean",
    "train_approx_kl_max",
    "train_explained_variance_last",
    "train_ent_coef_last",
    "reward_per_ep_action",
    "reward_per_ep_shaping_delta",
    "reward_per_ep_invalid_penalty",
    "reward_per_ep_terminal",
    "reward_per_ep_turn_penalty",
    "reward_sum_mismatch",
    "shaping_share_abs",
    "shaping_share_signed",
    "dense_share_abs",
    "episode_abs_share",
    "draw_return_per_ep",
    "draw_return_raw_per_ep",
    "draw_return_has_potential",
    "draw_return_exact",
    "draw_breakeven",
    "draw_breakeven_evals",
    "end_reason_rate_hq_capture",
    "end_reason_rate_elimination",
    "end_reason_rate_max_turns_draw",
    "end_reason_rate_max_steps_truncate",
    "end_reason_rate_resign",
    "flat_truncated_rate",
    "eval_resampled",
    "steps_per_hour",
    "eval_share",
    "eval_agent_steps_per_s",
    "train_steps_per_s",
    "rows_source",
    "label",
)


def _csv_value(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        # Step counts become floats in describe(); "%.6g" would round 5,849,088 to 5.84909e+06.
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.12g}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return v


def _csv_text(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([_csv_value(v) for v in row])
    return buffer.getvalue()


def write_outputs(summary: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """report.md, runs.csv, per_seed_stage.csv, per_stage.csv, comparison.csv and summary.json under ``out_dir``.

    Every file is rendered before the first is written, and each is written
    whole (summary.json first), so a summary that cannot be rendered leaves an
    earlier report in ``out_dir`` as it was instead of half replaced.
    """
    out = Path(out_dir)
    texts: dict[str, str] = {}
    texts["summary.json"] = json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n"
    texts["report.md"] = render_report(summary)
    texts["runs.csv"] = _csv_text(_RUN_COLUMNS, ([r.get(c) for c in _RUN_COLUMNS] for r in summary["runs"]))
    texts["per_seed_stage.csv"] = _csv_text(
        ("run_label", "run_id", "seed", *_STAGE_COLUMNS),
        (
            [r["label"], r["run_id"], r["seed"], *[s.get(c) for c in _STAGE_COLUMNS]]
            for r in summary["runs"]
            for s in r["stages"]
        ),
    )
    stat_cols = ("n", "mean", "sd", "min", "max", "median", "ci95_lo", "ci95_hi")
    texts["per_stage.csv"] = _csv_text(
        (
            "stage",
            "index",
            "opponent",
            "opponent_kwargs",
            "eval_opponent",
            "eval_opponent_kwargs",
            "seat_aggregate",
            "opponents_or_seat_rule_vary",
            "n_runs",
            "n_reached",
            "n_cleared",
            "seed_sensitive",
            "metric",
            *stat_cols,
            "values",
        ),
        (
            [
                st["stage"],
                st["index"],
                st.get("opponent"),
                st.get("opponent_kwargs"),
                st.get("eval_opponent"),
                st.get("eval_opponent_kwargs"),
                st.get("seat_aggregate"),
                st.get("opponents_or_seat_rule_vary"),
                st["n_runs"],
                st["n_reached"],
                st["n_cleared"],
                st["seed_sensitive"],
                metric,
                *[stats.get(c) for c in stat_cols],
                stats.get("values"),
            ]
            for st in summary["stages"]
            for metric, stats in st["metrics"].items()
        ),
    )
    comp_cols = (
        "stage",
        "comparable",
        "baseline_eval_opponent",
        "group_eval_opponent",
        "baseline_n_cleared",
        "baseline_n_reached",
        "baseline_steps",
        "baseline_greedy_wr",
        "baseline_greedy_draw_rate",
        "baseline_captures_per_ep",
        "baseline_shaping_share_abs",
        "baseline_cum_steps",
        "group_n_cleared",
        "group_n_runs",
        "group_steps_median",
        "group_steps_min",
        "group_steps_max",
        "group_greedy_wr",
        "group_greedy_wr_min",
        "group_greedy_wr_max",
        "group_stoch_wr",
        "group_stoch_wr_min",
        "group_stoch_wr_max",
        "group_greedy_draw_rate",
        "group_captures_per_ep",
        "group_shaping_share_abs",
        "delta_greedy_wr",
        "steps_ratio",
        "delta_shaping_share_abs",
        "differing",
        "unverified",
    )
    texts["comparison.csv"] = _csv_text(
        ("baseline", *comp_cols),
        ([c["label"], *[r.get(col) for col in comp_cols]] for c in summary["comparisons"] for r in c["stages"]),
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        write_text_atomic(out / name, text)
    return {
        name: out / name
        for name in ("report.md", "runs.csv", "per_seed_stage.csv", "per_stage.csv", "comparison.csv", "summary.json")
    }


def load_summary(path: str | Path) -> dict[str, Any]:
    """A ``summary.json`` of this tool (FileNotFoundError without one; ValueError, naming the file, if it is not one)."""
    data = read_json(path, on_error="raise", expect=dict)
    if data is None:
        raise FileNotFoundError(f"no such file: {path}")
    if data.get("schema_version") != SCHEMA_VERSION or "stages" not in data:
        raise ValueError(f"{path} is not a summarize_seeds.py summary.json (schema {SCHEMA_VERSION})")
    return data


def is_summary_json(path: str | Path) -> bool:
    p = Path(path)
    if not (p.is_file() and p.suffix == ".json"):
        return False
    try:
        return load_summary(p) is not None
    except (ValueError, OSError):
        return False


def baseline_side(label: str, spec: str, *, confidence: float = 0.95) -> Side:
    """A ``--compare LABEL=PATH`` baseline: a run dir, a bootstrap_results.csv, a summary.json or runs_per_stage.csv:RUN_ID."""
    if is_summary_json(spec):
        return side_from_summary(label, load_summary(spec), source=spec)
    record = read_run(spec)
    return side_from_runs(label, [record], [run_metrics(record, confidence=confidence)], source=spec)


# ---------------------------------------------------------------------------
# Progress of one run (``run_seeds.py status``)
# ---------------------------------------------------------------------------


def run_progress(run_dir: str | Path) -> dict[str, Any]:
    """Where a run is: its state, current stage, steps, last gate win rate, stages cleared, resumes (and rollbacks), steps/h.

    Read through :func:`read_run_dir` and :func:`run_metrics`, so the status
    table and the report count the same stages as cleared. ``state`` is the
    launcher's (:class:`run_state.RunState` ``kind``); ``stage`` is the stage
    in progress or stalled, else the first one not cleared (None for a
    completed run).
    """
    record = read_run_dir(run_dir)
    metrics = run_metrics(record)
    names = [s.name for s in record.stages]
    current = record.manifest.get("current")
    current = current if isinstance(current, Mapping) else {}
    stage = current.get("stage") or record.run_status.get("stalled_stage")
    if not stage:
        stage = next((m["stage"] for m in metrics["stages"] if not m["cleared"]), None)
    by_name = {s.name: s for s in record.stages}
    stage_rows = _sorted_rows(by_name[stage].rows) if stage in by_name else []
    all_rows = [r for s in record.stages for r in s.rows]
    timesteps = current.get("latest_timesteps")
    if timesteps is None:
        timesteps = max((int(r["timesteps"]) for r in all_rows if _as_count(r.get("timesteps")) is not None), default=None)
    state = record.state or run_state.classify_run(run_dir)
    return {
        "state": state.kind,
        "stage": stage,
        "stage_index": (names.index(stage) + 1) if stage in names else None,
        "n_stages": len(names),
        "timesteps": timesteps,
        "last_gate_wr": gate_win_rate(stage_rows[-1]) if stage_rows else None,
        "stages_cleared": metrics["stages_cleared"],
        "resume_count": metrics["resume_count"],
        "rollback_count": metrics["rollback_count"],
        "steps_per_hour": steps_per_hour(all_rows),
        "problems": list(state.problems),
    }


# ---------------------------------------------------------------------------
# Cross-run directory discovery & consolidated analysis tables
# ---------------------------------------------------------------------------

_RUN_DIR_RE = re.compile(r"^\d{8}_\d{6}(_[a-z0-9][\w-]*)?$")
_ALL_DEFAULT_UNITS = ("W", "M", "C", "A", "K", "R", "S", "B")


def discover_bootstrap_runs(root: str | Path) -> list[Path]:
    """Return bootstrap run folders under ``root`` sorted oldest-first by timestamp prefix."""
    root_p = Path(root)
    if not root_p.exists():
        raise FileNotFoundError(f"Bootstrap root not found: {root_p}")
    return sorted(
        (p for p in root_p.iterdir() if p.is_dir() and _RUN_DIR_RE.match(p.name)),
        key=lambda p: p.name,
    )


def _extract_stage_meta_fingerprint(run_dir: Path) -> dict[str, Any]:
    """Extract git, library, hardware, and runtime env metadata from the first stage config.json."""
    for meta_path in sorted(run_dir.glob("*/config.json")):
        # read_run_dir has read these files and recorded what it could not use; this pass skips those.
        payload = read_json(meta_path, on_error="record", expect=dict, issues=[])
        if payload is None:
            continue
        meta = payload.get("meta") or {}
        git = meta.get("git") or {}
        libs = meta.get("libraries") or {}
        hw = meta.get("hardware") or {}
        env_cfg = payload.get("env_config") or {}
        reward = env_cfg.get("reward_config") or {}
        extra = payload.get("extra") or {}
        return {
            "has_run_meta": True,
            "meta_source_stage": meta_path.parent.name,
            "meta_seed": payload.get("seed"),
            "meta_created_at": meta.get("created_at"),
            "meta_enabled_units": env_cfg.get("enabled_units"),
            "meta_turn_penalty": reward.get("turn_penalty"),
            "meta_map_file": env_cfg.get("map_file"),
            "meta_gate_criterion": (extra.get("promotion") or {}).get("criterion", "point"),
            "git_commit": git.get("commit"),
            "git_short": git.get("short"),
            "git_dirty": git.get("dirty"),
            "lib_reinforcetactics": libs.get("reinforcetactics"),
            "lib_torch": libs.get("torch"),
            "lib_numpy": libs.get("numpy"),
            "lib_gymnasium": libs.get("gymnasium"),
            "lib_stable_baselines3": libs.get("stable_baselines3"),
            "lib_sb3_contrib": libs.get("sb3_contrib"),
            "hw_platform": hw.get("platform"),
            "hw_python": hw.get("python"),
            "hw_cpu_count": hw.get("cpu_count"),
            "hw_ram_gb": hw.get("ram_gb"),
            "hw_gpu_name": hw.get("gpu_name"),
            "hw_gpu_count": hw.get("gpu_count"),
            "hw_torch_cuda_available": hw.get("torch_cuda_available"),
            "hw_torch_cuda_version": hw.get("torch_cuda_version"),
        }
    return {"has_run_meta": False}


def _resolve_units_provenance(record: RunRecord, fp: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve enabled unit roster with auditable provenance (config_json > yaml > default)."""
    if fp.get("has_run_meta") and "meta_enabled_units" in fp:
        meu = fp.get("meta_enabled_units")
        if meu is None:
            eu, explicit = list(_ALL_DEFAULT_UNITS), False
        else:
            eu, explicit = sorted(set(str(u) for u in meu)), True
        source = "config_json"
    elif isinstance(record.config, Mapping) and isinstance(record.config.get("env"), Mapping):
        yaml_eu = record.config["env"].get("enabled_units")
        if yaml_eu is None:
            eu, explicit = list(_ALL_DEFAULT_UNITS), False
        else:
            eu, explicit = sorted(set(str(u) for u in yaml_eu)), True
        source = "yaml"
    else:
        eu, explicit, source = list(_ALL_DEFAULT_UNITS), False, "default"
    return {
        "enabled_units": eu,
        "enabled_units_str": ",".join(eu),
        "enabled_units_count": len(eu),
        "enabled_units_explicit": explicit,
        "enabled_units_source": source,
    }


_TRACE_DIR_RE = re.compile(r"^eval_([0-9]+)$")


def _stage_trace_steps(stage_dir: Path) -> list[int]:
    """Return sorted numeric steps from ``<stage_dir>/traces/eval_<step>/`` directories."""
    traces_root = stage_dir / "traces"
    if not traces_root.is_dir():
        return []
    steps: list[int] = []
    for child in traces_root.iterdir():
        if not child.is_dir():
            continue
        match = _TRACE_DIR_RE.fullmatch(child.name)
        if match:
            steps.append(int(match.group(1)))
    return sorted(steps)


def summarize_run_dirs(
    run_dirs: Sequence[str | Path],
    *,
    confidence: float = 0.95,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Analyse a collection of bootstrap run directories via :func:`read_run_dir` + :func:`run_metrics`.

    Returns ``(summary_rows, per_stage_rows, detail_records)`` suitable for
    writing ``runs_summary.csv``, ``runs_per_stage.csv``, and ``runs_detail.json``
    in ``notebooks/bootstrap_run_analysis.ipynb`` without requiring torch or SB3.

    A run's ``termination`` and each stage's ``outcome`` are the report's
    (:func:`run_state.classify_run`, :func:`run_state.stage_outcome`), written
    in the vocabulary these tables have always used (``aborted``,
    ``not_started``); ``outcome_source`` names the rule that decided a stage.
    A run whose records cannot be read still gets its row, with the problem
    under ``error`` / ``notes``.
    """
    summary_rows: list[dict[str, Any]] = []
    per_stage_rows: list[dict[str, Any]] = []
    detail_records: list[dict[str, Any]] = []

    for raw_dir in run_dirs:
        run_dir = Path(raw_dir)
        record = read_run_dir(run_dir)
        metrics = run_metrics(record, confidence=confidence)
        fp = _extract_stage_meta_fingerprint(run_dir)
        units_info = _resolve_units_provenance(record, fp)

        def _as_map(val: Any) -> Mapping[str, Any]:
            return val if isinstance(val, Mapping) else {}

        cfg = _as_map(record.config)
        env_cfg = _as_map(cfg.get("env"))
        ppo_cfg = _as_map(cfg.get("ppo"))
        eval_cfg = _as_map(cfg.get("eval"))
        curr_cfg = _as_map(cfg.get("curriculum"))
        reward_cfg = _as_map(env_cfg.get("reward_config"))

        source_yaml = run_state.source_yaml(run_dir)
        if record.config_source == "resolved_config.yaml":
            config_name = source_yaml.stem if source_yaml is not None else "resolved_config"
        elif record.config_source:
            config_name = Path(record.config_source).stem
        else:
            config_name = None

        manifest_completed: dict[str, Mapping[str, Any]] = {
            str(entry["stage"]): entry
            for entry in (record.manifest.get("completed") or [])
            if isinstance(entry, Mapping) and entry.get("stage")
        }
        manifest_current: Mapping[str, Any] = _as_map(record.manifest.get("current"))

        gate_mode = metrics.get("gate_mode")
        policy_name = ppo_cfg.get("policy", "MultiInputPolicy")
        stages = metrics["stages"]
        run_stage_rows: list[dict[str, Any]] = []
        previous_end = 0

        for st_rec, st in zip(record.stages, stages, strict=True):
            stage_name = st_rec.name
            extra = st_rec.extra
            entry = manifest_completed.get(stage_name) or {}
            bounds = _as_map(entry.get("summary"))
            progress = manifest_current if manifest_current.get("stage") == stage_name else {}
            sorted_rows = _sorted_rows(st_rec.rows)
            evals_run = len(sorted_rows)
            ts_values = [int(r["timesteps"]) for r in sorted_rows if isinstance(r.get("timesteps"), (int, float))]
            first_step = ts_values[0] if ts_values else None
            last_step = ts_values[-1] if ts_values else None
            trace_steps = _stage_trace_steps(run_dir / stage_name)
            first_trace_step = trace_steps[0] if trace_steps else None
            last_trace_step = trace_steps[-1] if trace_steps else None

            raw_start = extra.get(
                "stage_start_timesteps",
                bounds.get("stage_start_timesteps", progress.get("stage_start_timesteps")),
            )
            raw_end = extra.get("stage_end_timesteps", bounds.get("stage_end_timesteps"))
            latest_ts = progress.get("latest_timesteps")
            known_steps = [
                int(v)
                for v in (last_step, raw_end, latest_ts, last_trace_step)
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            end_step = max(known_steps) if known_steps else None
            start_step = (
                int(raw_start) if isinstance(raw_start, (int, float)) and not isinstance(raw_start, bool) else previous_end
            )
            if end_step is not None:
                previous_end = max(previous_end, end_step)
            steps_in_stage = max(0, end_step - start_step) if end_step is not None else 0

            outcome = run_state.notebook_stage_outcome(st["outcome"])

            st_mode = st.get("gate_mode") or gate_mode
            last_row = sorted_rows[-1] if sorted_rows else {}
            st_final_wr = last_row.get("win_rate") if isinstance(last_row.get("win_rate"), (int, float)) else None
            if st_final_wr is None:
                st_final_wr = st.get("stoch_win_rate") if st_mode == "stochastic" else st.get("greedy_win_rate")
                if st_final_wr is None:
                    st_final_wr = st.get("stoch_win_rate") or st.get("greedy_win_rate")
            row_wrs = [float(r["win_rate"]) for r in sorted_rows if isinstance(r.get("win_rate"), (int, float))]
            st_peak_wr = max(row_wrs) if row_wrs else st.get("peak_gate_wr")

            opp_kw = st_rec.settings.get("opponent_kwargs") or {}
            eval_opp_kw = st_rec.settings.get("eval_opponent_kwargs") or {}
            eu_ov = st_rec.settings.get("enabled_units_override")
            seat_agg = st_rec.settings.get("seat_aggregate") or extra.get("seat_aggregate") or last_row.get("seat_aggregate")

            stage_row: dict[str, Any] = {
                "run_id": record.run_id,
                "config_name": config_name,
                "policy": policy_name,
                "stage_name": stage_name,
                "stage_index": st_rec.index,
                "map_file": st.get("map_file") or st_rec.settings.get("map_file"),
                "opponent": st_rec.settings.get("opponent"),
                "eval_opponent": st_rec.settings.get("eval_opponent") or st_rec.settings.get("opponent"),
                "seat_aggregate": seat_agg,
                "opponent_kwargs": json.dumps(opp_kw, sort_keys=True),
                "eval_opponent_kwargs": json.dumps(eval_opp_kw, sort_keys=True),
                "opponent_max_actions": opp_kw.get("max_actions") if isinstance(opp_kw, Mapping) else None,
                "opponent_p_hard": opp_kw.get("p_hard") if isinstance(opp_kw, Mapping) else None,
                "opponent_easy": opp_kw.get("easy") if isinstance(opp_kw, Mapping) else None,
                "opponent_hard": opp_kw.get("hard") if isinstance(opp_kw, Mapping) else None,
                "max_turns": st_rec.settings.get("max_turns"),
                "promotion_win_rate": st_rec.settings.get("promotion_win_rate"),
                "patience": st_rec.settings.get("patience"),
                "max_timesteps": st_rec.settings.get("max_timesteps"),
                "n_eval_episodes": st_rec.settings.get("n_eval_episodes"),
                "enabled_units_override_str": ",".join(eu_ov) if isinstance(eu_ov, list) else None,
                "outcome": outcome,
                "outcome_source": st.get("outcome_source"),
                "reached": outcome != "not_started",
                "cleared": outcome == "cleared",
                "evals_run": evals_run,
                "first_step": first_step,
                "last_step": last_step,
                "steps_in_stage": steps_in_stage,
                "last_recorded_step": end_step,
                "first_trace_step": first_trace_step,
                "last_trace_step": last_trace_step,
                "steps_to_promotion": st.get("steps_to_promotion"),
                "cum_steps_end": end_step,
                "retries": st.get("retries"),
                "gate_mode": st_mode,
                "peak_win_rate": st_peak_wr,
                "final_win_rate": st_final_wr,
                "final_avg_reward": last_row.get("avg_reward"),
                "final_avg_turns": last_row.get("avg_turns"),
                "stoch_win_rate": st.get("stoch_win_rate"),
                "greedy_win_rate": st.get("greedy_win_rate"),
                "seat1_win_rate": st.get("seat1_win_rate"),
                "seat2_win_rate": st.get("seat2_win_rate"),
                "stoch_ci_method": st.get("stoch_ci_method"),
                "greedy_ci_method": st.get("greedy_ci_method"),
                "shaping_share_abs": st.get("shaping_share_abs"),
                "units_built_per_ep": st.get("units_built_per_ep"),
                "warrior_share": st.get("warrior_share"),
                "seize_available_rate": st.get("seize_available_rate"),
                "passive_turn_rate": st.get("passive_turn_rate"),
                "policy_norm_entropy": st.get("policy_norm_entropy"),
                "policy_greedy_disagreement": st.get("policy_greedy_disagreement"),
                "policy_value_mae": st.get("policy_value_mae"),
                "policy_value_bias": st.get("policy_value_bias"),
                "policy_value_target": st.get("policy_value_target"),
                "train_approx_kl_mean": st.get("train_approx_kl_mean"),
                "train_approx_kl_max": st.get("train_approx_kl_max"),
                "train_explained_variance_last": st.get("train_explained_variance_last"),
                "train_ent_coef_last": st.get("train_ent_coef_last"),
            }
            run_stage_rows.append(stage_row)
            per_stage_rows.append(stage_row)

        active_stages = [s for s in run_stage_rows if s["outcome"] != "not_started"]
        cleared_stages = [s for s in run_stage_rows if s["outcome"] == "cleared"]
        stalled_stages = [s for s in run_stage_rows if s["outcome"] == "stalled"]
        last_active = active_stages[-1] if active_stages else None
        total_evals_logged = sum(int(s["evals_run"]) for s in run_stage_rows)
        total_env_steps = max(
            (int(s["last_recorded_step"]) for s in run_stage_rows if s["last_recorded_step"] is not None), default=0
        )

        error: str | None = None
        config_issues = [i for i in record.issues if Path(i.path).suffix in (".yaml", ".yml")]
        if config_issues:
            error = f"unreadable_config: {config_issues[0].path}"
        elif record.config is None:
            error = "no_yaml_config_found"
        elif not (run_dir / "bootstrap_results.csv").is_file() and not active_stages:
            error = "no_bootstrap_csv"

        if last_active is not None:
            ci_method = (
                last_active.get("stoch_ci_method") if gate_mode == "stochastic" else last_active.get("greedy_ci_method")
            ) or (last_active.get("stoch_ci_method") or last_active.get("greedy_ci_method"))
        else:
            ci_method = None

        tm = metrics.get("train_metrics_summary") or {}
        termination = run_state.notebook_termination(record.status)

        summary_row: dict[str, Any] = {
            "run_id": record.run_id,
            "seed_group": record.group,
            "run_path": str(run_dir),
            "layout": record.layout,
            "error": error,
            "config_name": config_name,
            "config_source": record.config_source,
            "meta_source_stage": fp.get("meta_source_stage"),
            "seed": record.seed,
            "run_status": record.run_status.get("status"),
            "run_status_stalled_stage": metrics.get("stalled_stage"),
            "termination": termination,
            "stage_count": len(run_stage_rows),
            "stages_reached": len(active_stages),
            "stages_cleared": len(cleared_stages),
            "stages_stalled": len(stalled_stages),
            "completed_curriculum": bool(run_stage_rows) and len(cleared_stages) == len(run_stage_rows),
            "final_stage": last_active["stage_name"] if last_active else None,
            "final_stage_outcome": last_active["outcome"] if last_active else None,
            "final_stage_peak_wr": last_active["peak_win_rate"] if last_active else None,
            "final_stage_final_wr": last_active["final_win_rate"] if last_active else None,
            "total_evals_logged": total_evals_logged,
            "total_env_steps": total_env_steps,
            "wall_clock_h": metrics.get("wall_clock_h"),
            "active_h": metrics.get("active_h"),
            "resume_count": metrics.get("resume_count", 0),
            "rollback_count": metrics.get("rollback_count", 0),
            "rollback_steps_dropped": metrics.get("rollback_steps_dropped"),
            "rollback_evals_dropped": metrics.get("rollback_evals_dropped"),
            "retries_used": metrics.get("retries_used", 0),
            "gate_mode": gate_mode,
            "gate_criterion": curr_cfg.get("promotion_criterion") or fp.get("meta_gate_criterion"),
            "ci_method": ci_method,
            # Phase B architectural / MDP settings
            "policy": policy_name,
            "turn_discounting": bool(ppo_cfg.get("turn_discounting", False)),
            "per_turn_potential": bool(env_cfg.get("per_turn_potential", False)),
            "include_action_descriptors": bool(env_cfg.get("include_action_descriptors", False)),
            "screen_episodes": eval_cfg.get("screen_episodes", 0),
            "action_space_type": env_cfg.get("action_space_type"),
            "flat_action_version": env_cfg.get("flat_action_version"),
            "reward_turn_penalty": reward_cfg.get("turn_penalty"),
            "meta_turn_penalty": fp.get("meta_turn_penalty"),
            # Unit roster provenance
            **{k: v for k, v in units_info.items() if k != "enabled_units"},
            # Phase C1 training & policy-health diagnostics
            "train_rollouts": tm.get("n_rollouts"),
            "train_approx_kl_mean": tm.get("approx_kl_mean"),
            "train_approx_kl_max": tm.get("approx_kl_max"),
            "train_clip_fraction_mean": tm.get("clip_fraction_mean"),
            "train_explained_variance_last": tm.get("explained_variance_last"),
            "train_value_loss_last": tm.get("value_loss_last"),
            "train_nonfinite_rollouts": tm.get("nonfinite_rollouts"),
            "final_policy_norm_entropy": last_active.get("policy_norm_entropy") if last_active else None,
            "final_policy_greedy_disagreement": last_active.get("policy_greedy_disagreement") if last_active else None,
            "final_policy_value_mae": last_active.get("policy_value_mae") if last_active else None,
            "final_policy_value_bias": last_active.get("policy_value_bias") if last_active else None,
            "final_policy_value_target": last_active.get("policy_value_target") if last_active else None,
            "final_passive_turn_rate": last_active.get("passive_turn_rate") if last_active else None,
            "final_seize_available_rate": last_active.get("seize_available_rate") if last_active else None,
            "final_warrior_share": last_active.get("warrior_share") if last_active else None,
            "held_out_eval_count": len(metrics.get("held_out_evals") or []),
            # Git / library / hardware fingerprint
            "git_commit": fp.get("git_commit") or record.git.get("commit"),
            "git_short": fp.get("git_short") or metrics.get("git"),
            "git_dirty": fp.get("git_dirty") if "git_dirty" in fp else record.git.get("dirty"),
            "lib_reinforcetactics": fp.get("lib_reinforcetactics"),
            "lib_torch": fp.get("lib_torch"),
            "lib_numpy": fp.get("lib_numpy"),
            "lib_gymnasium": fp.get("lib_gymnasium"),
            "lib_stable_baselines3": fp.get("lib_stable_baselines3"),
            "lib_sb3_contrib": fp.get("lib_sb3_contrib"),
            "hw_python": fp.get("hw_python"),
            "hw_gpu_name": fp.get("hw_gpu_name"),
            "hw_cpu_count": fp.get("hw_cpu_count"),
            "notes": "; ".join(record.notes) if record.notes else None,
        }
        summary_rows.append(summary_row)

        detail_records.append(
            {
                **summary_row,
                "enabled_units": units_info["enabled_units"],
                "held_out_evals": metrics.get("held_out_evals") or [],
                "train_metrics_summary": metrics.get("train_metrics_summary"),
                "resume_rollbacks": metrics.get("resume_rollbacks") or [],
                "stages": run_stage_rows,
            }
        )

    return summary_rows, per_stage_rows, detail_records
