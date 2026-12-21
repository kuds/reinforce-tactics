#!/usr/bin/env python3
"""Aggregate bootstrap runs across seeds into the §2.1 validation report.

Reads each run's raw records (JSON, YAML, CSV; no torch or SB3 needed) and
writes, under ``--out-dir``:

    report.md            provenance and gate settings; 1 per-seed outcome;
                         2 per stage across seeds; 3 per-seed detail;
                         4 comparison with each --compare baseline; 5 flags
    runs.csv             one row per run
    per_seed_stage.csv   one row per (run, stage)
    per_stage.csv        one row per (stage, metric): n, mean, sd, min, max,
                         median, 95% t-interval, per-seed values
    comparison.csv       one row per (baseline, shared stage)
    summary.json         all of it, plus the metric definitions (schema 1)

Inputs: run directories (new or legacy layout), ``--group-manifest`` (a
``seed_group.json`` written by scripts/train/run_seeds.py; its runs are
read from the manifest's root), and/or ``--glob``. ``--compare LABEL=PATH``
adds a baseline: a run dir, a ``bootstrap_results.csv``, a ``summary.json``
of this tool (group against group), or ``runs_per_stage.csv:RUN_ID``.

A directory counts as a run only if it holds a run's records (a config, a
results CSV, a run manifest or status, or a stage folder). ``--glob`` skips
the matches that do not (``<root>/*`` also matches ``_groups`` and a report
folder) and every name starting with ``_`` or ``.``; a directory named on
the command line that is not a run is an error.

A seed the group manifest lists but that has no run records here (not
started, or not fetched) is left out, and the report says so: its ``runs`` line reads "3 of 5 expected", the
seed gets a ``missing_run`` flag, and ``summary.json`` lists it under
``group.missing_runs``. ``--require-all-seeds`` turns that into exit 1.

A record of a run that cannot be used (a torn JSON file, a YAML that does
not parse, a bad line of an eval journal) is left out and named: in the
run's notes, in an ``unreadable_artifact`` flag and on stderr. The report is
still written from the records around it.

Exit codes: 0 ok; 1 the replicate check failed (the runs' resolved configs
differ in a field the curriculum runner reads, other than the seed and the
device: only ``curriculum_fields.CONSUMED_CONFIG_FIELDS`` is compared, less
``run_summary.REPLICATE_IGNORED``; or two warm
starts that ``--build-bc`` built in the runs' own directories were built
with different settings, as their ``charts/bc`` records say;
``--allow-mixed`` accepts it), an input was unreadable or not a run, or
``--require-all-seeds`` and a seed is missing (the report is still
written); 2 no runs, or a usage error.

Runs that share a seed (the legacy archive is all seed 42) are labelled
``s<seed>@<run id>``. With ``--group-manifest`` a run's active hours come
from its launch sessions.

Examples:
    python3 scripts/eval/summarize_seeds.py \\
        --group-manifest benchmarks/bootstrap/_groups/20260928_120000_val/seed_group.json \\
        --compare v52a=/content/drive/MyDrive/reinforce-tactics/benchmarks/bootstrap/20260601_172412
    # Off Colab: download that Drive folder (its YAML, bootstrap_results.csv and
    # stage folders) and pass the local path instead.
    python3 scripts/eval/summarize_seeds.py benchmarks/bootstrap/run_a benchmarks/bootstrap/run_b --out-dir /tmp/report
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from reinforcetactics import logsetup  # noqa: E402
from reinforcetactics.experiments import run_summary as rs  # noqa: E402
from reinforcetactics.experiments.run_state import looks_like_run_dir  # noqa: E402
from reinforcetactics.experiments.seed_runs import read_group  # noqa: E402

EXIT_OK = 0
EXIT_BAD_INPUT = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Aggregate bootstrap runs across seeds (the §2.1 validation report).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples:", 1)[1] if __doc__ and "Examples:" in __doc__ else None,
    )
    p.add_argument("run_dirs", nargs="*", help="Run directories (or a bootstrap_results.csv)")
    p.add_argument("--group-manifest", help="A seed_group.json from scripts/train/run_seeds.py")
    p.add_argument("--glob", dest="glob_pattern", help="Also read the run directories this glob matches")
    p.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="A baseline: a run dir, a bootstrap_results.csv, a summary.json, or runs_per_stage.csv:RUN_ID (repeatable)",
    )
    p.add_argument("--out-dir", help="Output directory (default: <root>/_groups/<group>/report, else ./seed_report)")
    p.add_argument("--confidence", type=float, default=0.95, help="Level of the two-sided win-rate intervals")
    p.add_argument("--allow-mixed", action="store_true", help="Report even when the runs' configs differ")
    p.add_argument(
        "--require-all-seeds",
        action="store_true",
        help="Exit 1 (after writing the report) when a seed of --group-manifest has no run records",
    )
    p.add_argument("--quiet", action="store_true", help="Do not print report.md")
    logsetup.add_log_level_argument(p)
    return p


def _manifest_runs(path: Path) -> tuple[dict, list[Path], list[str], dict[str, list]]:
    """``(manifest, run dirs, missing seeds, {run dir name: its launch sessions})``."""
    manifest = read_group(path)
    # <root>/_groups/<group>/seed_group.json: the root is where the manifest
    # sits, so the group can be summarized wherever it was copied to.
    root = path.resolve().parent.parent.parent
    dirs: list[Path] = []
    missing: list[str] = []
    sessions: dict[str, list] = {}
    for seed in manifest.get("seeds", []):
        run = (manifest.get("runs") or {}).get(str(seed)) or {}
        run_dir = root / str(run.get("run_dir"))
        sessions[run_dir.name] = list(run.get("sessions") or [])
        if looks_like_run_dir(run_dir):
            dirs.append(run_dir)
        elif run_dir.is_dir():
            # The launcher made the directory (its log, its lock); the trainer has recorded nothing in it.
            missing.append(f"s{seed} ({run_dir.name}: no run records)")
        else:
            missing.append(f"s{seed} ({run_dir.name})")
    return manifest, dirs, missing, sessions


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logsetup.configure_logging(args.log_level, default="WARNING", log_file=False)
    if not 0.5 <= args.confidence < 1.0:
        print(f"--confidence must be in [0.5, 1), got {args.confidence}", file=sys.stderr)
        return EXIT_USAGE
    inputs: list[str] = list(args.run_dirs)
    for spec in inputs:
        if Path(spec).is_dir() and not looks_like_run_dir(spec):
            print(
                f"cannot read {spec}: not a run directory (no config, results CSV, run manifest or status, or stage folder)",
                file=sys.stderr,
            )
            return EXIT_BAD_INPUT
    missing: list[str] = []
    group_id = config_path = digest = None
    sessions: dict[str, list] = {}
    default_out = Path("seed_report")
    if args.group_manifest:
        path = Path(args.group_manifest)
        try:
            manifest, dirs, missing, sessions = _manifest_runs(path)
        except (OSError, ValueError) as exc:
            print(f"cannot read {path}: {exc}", file=sys.stderr)
            return EXIT_BAD_INPUT
        for name in missing:
            print(f"note: {name} has no run records here (not started, or not fetched); left out", file=sys.stderr)
        inputs += [str(d) for d in dirs]
        group_id, config_path, digest = manifest.get("group"), manifest.get("config"), manifest.get("config_digest")
        default_out = path.parent / "report"
    if args.glob_pattern:
        for match in sorted(glob.glob(args.glob_pattern)):
            if not Path(match).is_dir() or Path(match).name.startswith(("_", ".")):
                continue  # files, and bookkeeping folders such as _groups
            if not looks_like_run_dir(match):
                print(f"note: --glob match {match} is not a run directory; skipped", file=sys.stderr)
                continue
            inputs.append(match)
    unique: dict[str, str] = {}
    for p in inputs:
        unique.setdefault(os.path.realpath(p), p)
    inputs = list(unique.values())
    if not inputs:
        print("no runs to summarize (give run directories, --group-manifest or --glob)", file=sys.stderr)
        return EXIT_USAGE

    records = []
    for spec in inputs:
        try:
            records.append(rs.read_run(spec))
        except Exception as exc:  # noqa: BLE001 - any unreadable input is reported the same way
            print(f"cannot read {spec}: {exc}", file=sys.stderr)
            return EXIT_BAD_INPUT
    baselines = []
    compare_inputs = {}
    for item in args.compare:
        label, sep, spec = item.partition("=")
        if not sep or not label or not spec:
            print(f"--compare expects LABEL=PATH, got {item!r}", file=sys.stderr)
            return EXIT_USAGE
        try:
            baselines.append(rs.baseline_side(label, spec, confidence=args.confidence))
        except Exception as exc:  # noqa: BLE001
            print(f"cannot read --compare {label}={spec}: {exc}", file=sys.stderr)
            return EXIT_BAD_INPUT
        compare_inputs[label] = spec

    summary = rs.build_summary(
        records,
        confidence=args.confidence,
        group_id=group_id,
        config_path=config_path,
        config_digest=digest,
        baselines=baselines,
        inputs={"runs": inputs, "group_manifest": args.group_manifest, "compare": compare_inputs},
        allow_mixed=args.allow_mixed,
        sessions=sessions,
        missing_runs=missing,
    )
    for run in summary["runs"]:
        for problem in run.get("unreadable_artifacts") or []:
            print(f"note: {run['label']}: {problem} (left out; flagged unreadable_artifact)", file=sys.stderr)
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    paths = rs.write_outputs(summary, out_dir)
    if not args.quiet:
        print(paths["report.md"].read_text(encoding="utf-8"))
    print(f"Wrote {', '.join(p.name for p in paths.values())} -> {out_dir}")
    check = summary["group"]["replicate_check"]
    if not check["passed"]:
        print(f"replicate check: {check['verdict']}", file=sys.stderr)
        for diff in check["differences"][:20]:
            print(f"  {diff}", file=sys.stderr)
        if not args.allow_mixed:
            return EXIT_BAD_INPUT
    if missing and args.require_all_seeds:
        print(f"--require-all-seeds: {len(missing)} seed(s) have no run records: {', '.join(missing)}", file=sys.stderr)
        return EXIT_BAD_INPUT
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
