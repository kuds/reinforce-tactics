#!/usr/bin/env python3
"""Headless CLI for the curriculum-bootstrap pipeline (the ``ppo_bootstrap`` notebook).

This mirrors ``notebooks/ppo_bootstrap.ipynb`` as a single command so the full
run — optional BC warm-start, the curriculum train (``run_curriculum``), all the
diagnostic charts, the final sanity eval, and per-stage replay videos — can run
unattended in Docker / on Vertex AI instead of in Colab.

Everything is written under ``--output-dir`` (default
``benchmarks/bootstrap/<timestamp>``):

    <output-dir>/
      bootstrap.yaml            # snapshot of the config that ran
      <stage>/                  # per-stage tensorboard, checkpoints, eval json
      checkpoints/              # flattened <stage>.zip / <stage>_best.zip
      charts/                   # every PNG (curriculum + per-stage + bc)
      videos/                   # <stage>.mp4 replay per stage
      logs/                     # run log: train.<UTC>[.<run>-s<seed>].p<pid>.log
                                # (events.*.jsonl under run_seeds); see docs/logging.md
      bootstrap_results.csv
      final_model.zip
      run_manifest.json         # progress of an unfinished run (read by --resume)

When a GCS destination is configured (``--gcs-output gs://...`` or, on Vertex,
the ``GCS_OUTPUT_URI`` / ``AIP_MODEL_DIR`` env), the whole output directory is
uploaded there at the end — including on a stall, a failure, or a SIGTERM
(Vertex cancel/preemption, ``docker stop``) — so the charts and videos survive
the ephemeral job. Under the image's entrypoint (scripts/cloud/vertex_train.py),
whose final sync after this script exits covers the same destination, the
script leaves that upload to the entrypoint (``GCS_WRAPPER_SYNC``).

A killed run (preemption, a wall-clock limit, Ctrl-C) continues with
``--resume <output-dir>``: the promoted stages are skipped and the stage that
was running continues from its rolling ``<stage>/latest.zip`` (written every
``eval.checkpoint_freq`` steps, and on SIGTERM) with the rest of its budget.
Without ``--config`` the run's own ``resolved_config.yaml`` is used (a record
written before the eval-gate change keeps its greedy gate and no stall
retries); a config that differs from it materially (curriculum, env, ppo,
eval, seed) is refused unless ``--force``. With ``--force`` the edited PPO
hyperparameters (n_steps, batch_size, n_epochs, gamma, gae_lambda, clip_range,
clip_range_vf, normalize_advantage, vf_coef, max_grad_norm, target_kl, the
learning rate and entropy settings) and the seed apply from the resume point on; a different ``ppo.policy``,
``ppo.policy_kwargs`` or ``env.action_space_type`` is refused even then, since
the checkpoint's network is what continues. A run that was started with
``--build-bc`` and stopped before the warm start was built is refused too
(``--force`` resumes it without one; ``--resume-if-exists --build-bc`` builds
it again instead).
A run directory whose ``resolved_config.yaml`` was lost resumes with
``--config <its config> --force``; that config must train the action space
of the checkpoint the resume continues (checked before anything is
written). The warm-start checkpoint need not exist any more unless stage 1
starts over.

``--resume-if-exists`` (with ``--output-dir``) makes one command serve the
first start and every restart, which is what the seed launcher
(scripts/train/run_seeds.py) and a Vertex resubmission run: a finished run
exits 0 and a stalled one 3 without training, an interrupted one resumes
(exactly as ``--resume <output-dir>``, with the same config checks), and an
empty or missing directory starts fresh. ``--seed N`` is ``--set seed=N``.

``--check-only`` loads, overrides and validates the config, prints the stage
table and exits 0 without writing anything. It makes every check the real
command makes before it trains: a config that would crash when the run starts
(no stages, an unknown device, policy or extractor class, a warm start that
does not load into the network it builds, ``--build-bc`` scenarios that the
first stage's env cannot use), a ``--resume`` of a
run that cannot be resumed and an ``--output-dir`` that already holds a run
fail here too, and with ``--resume-if-exists`` a finished or stalled directory
gets the real command's exit code. The stage table shows, per stage, how many
evals its promotion gate can judge within the budget against the number it
needs; a stage that cannot reach that number is warned about (never an error).

A fresh start refuses an ``--output-dir`` that already holds training output
(``--resume`` or ``--resume-if-exists`` continue it); starting over there would
mix two runs.

One trainer per run directory: the script holds an exclusive lock on
``<output-dir>/.train_bootstrap.lock`` for as long as it runs (taken before
``--resume-if-exists`` looks at an existing directory, or when it creates a
new one), and exits 1 without writing anything else there when another live
process holds it -- a relaunch while the first trainer still runs (an orphan
of a launcher that was killed, say). The lock ends with the process, however
it ends. On a filesystem without flock support the run goes on unlocked,
with a note.

Exit codes (so a scheduler can tell the outcomes apart):

    0    every curriculum stage promoted
    1    failure: an exception; a config that cannot start a run (a warm
         start that does not load into its network, or --build-bc scenarios
         that do not fit its first stage, say); a run directory that cannot
         be resumed (with this config: one of another action space than the
         checkpoint the resume continues, say) or that a fresh start would
         overwrite
    2    usage error, an error message on stderr (no traceback) and nothing
         written: bad arguments (argparse, a malformed --set, flags that
         cannot be combined), a --config / --set value that does not load
         or validate (the run-start checks of preflight_config included:
         no stages, an unknown device, policy or extractor class; and the
         shaping/discount pairing judged for MaskablePPO, whatever the
         config's algorithm label says, except on a resume of a run whose
         own record fails it too, which resumes with a note),
         on a resume a resolved_config.yaml that does not load, a
         warm_start_path or --bc-scenarios file that does not exist (or a
         scenario file that does not load, or names a bot or a map file
         that does not exist, a count that is not a positive integer or a
         value of the wrong type), or with --strict a config field the
         curriculum runner does not read, set away from its default (on
         --resume without --config, only the --set keys are judged: the
         run's own record is not checked)
    3    the curriculum stalled: a stage used its budget (and its retries,
         curriculum.max_retries) without promoting. Partial artifacts are
         still post-processed and uploaded.
    130  interrupted with Ctrl-C (SIGINT)
    143  terminated by SIGTERM; the output directory is uploaded on the way out

Examples:
    python3 scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml --device cuda
    python3 scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml \\
        --build-bc --gcs-output gs://my-bucket/bootstrap
    python3 scripts/train/train_bootstrap.py --resume benchmarks/bootstrap/20260927_101500
    python3 scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml --seed 1042 \\
        --output-dir benchmarks/bootstrap/20260928_120000_val_s1042 --resume-if-exists
"""

import argparse
import os
import signal
import sys
import warnings
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import NoReturn

# Force headless rendering BEFORE anything imports pygame or matplotlib. SDL and
# matplotlib both pick their backend at import time, so these must be set first.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

# Make the package importable when run as a script from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from reinforcetactics import logsetup  # noqa: E402  (standard library only: --help stays light)

# Present in a run directory while its --build-bc warm start is being built
# (one definition, shared with the builder; standard library only as well).
from reinforcetactics.experiments.run_state import BC_PENDING_MARKER  # noqa: E402

# Exit codes; see the module docstring. 130/143 follow the shell's 128+signal
# convention, which scripts/cloud/vertex_train.py also uses when it reports a
# child killed by a signal.
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_STALLED = 3
EXIT_TERMINATED = 128 + signal.SIGTERM

DEFAULT_CONFIG = "configs/ppo/bootstrap.yaml"


def _usage_error(message: str) -> NoReturn:
    """End with a usage error: the message on stderr, exit code 2, no traceback."""
    print(f"train_bootstrap.py: error: {message}", file=sys.stderr)
    raise SystemExit(EXIT_USAGE)


def _config_error(path: Path, exc: BaseException) -> NoReturn:
    """End with the usage error for a config (or run record) at ``path`` that does not load or validate."""
    from reinforcetactics.rl.cli_config import config_error_message

    _usage_error(config_error_message(path, exc))


def _check_set_keys_are_read(overrides: dict, cfg, *, strict: bool) -> None:
    """Report the ``--set`` keys the curriculum runner does not read (an error with ``--strict``).

    For ``--resume`` without ``--config``, whose config is the run's own
    record: the record is not checked (see ``_main``), but what this command
    sets on it is, as a config file passed with ``--config`` would be. So,
    as on a fresh start (``check_ignored_config_fields``), the keys reported
    are those whose field ``ignored_config_fields`` reports for ``cfg`` (the
    record with the overrides applied): a key set to its default is not.
    Otherwise the same command passed ``--strict`` on its first launch and
    was refused when it resumed.
    """
    from reinforcetactics.experiments.curriculum_fields import config_field
    from reinforcetactics.rl.bootstrap import CONSUMED_ALGORITHMS, CONSUMED_CONFIG_FIELDS, IGNORED_FIELD_HINTS
    from reinforcetactics.rl.config import IgnoredConfigFieldWarning, ignored_config_fields

    ignored = set(ignored_config_fields(cfg, CONSUMED_CONFIG_FIELDS, algorithms=CONSUMED_ALGORITHMS))
    unread = []
    for key in overrides:
        field = config_field(key)
        if field not in ignored:
            continue
        hint = IGNORED_FIELD_HINTS.get(field) or IGNORED_FIELD_HINTS.get(field.split(".", 1)[0] + ".*")
        unread.append(f"{key} ({hint})" if hint else key)
    if not unread:
        return
    it, they_have = ("it", "it has") if len(unread) == 1 else ("them", "they have")
    message = f"--set {', '.join(unread)}: train_bootstrap.py does not read {it}, so {they_have} no effect on this run"
    if strict:
        _usage_error(f"{message}; drop {it}, or run without --strict to only warn")
    warnings.warn(f"{message}. Pass --strict to make this an error.", IgnoredConfigFieldWarning, stacklevel=2)


def _states_action_space(config_path: Path, set_overrides: dict, *, from_record: bool) -> bool:
    """Whether the config a resume runs states ``env.action_space_type`` (a run's record states every field).

    The refusals that ask for the run's action space mention the default's
    change only for a config that leaves the field out.
    """
    from reinforcetactics.rl.cli_config import file_sets
    from reinforcetactics.rl.config import read_config_tree

    if from_record or "env.action_space_type" in set_overrides:
        return True
    return file_sets(read_config_tree(config_path), "env.action_space_type")


def _built_bc_warm_start(run_dir: Path) -> str | None:
    """The BC warm start ``run_dir``'s record names (as recorded), when --build-bc finished writing it there.

    --build-bc saves the checkpoint inside the run directory and only then
    records it as ``warm_start_path``. A record written before the build
    names the config's own warm start (a file outside the run) or none, so a
    recorded path that exists inside the run directory means the build
    finished, whatever ``BC_PENDING_MARKER`` says. None otherwise.
    """
    from reinforcetactics.rl.bootstrap import load_recorded_config

    record = run_dir / "resolved_config.yaml"
    if not record.is_file():
        return None
    recorded = load_recorded_config(record).warm_start_path
    if not recorded:
        return None
    checkpoint = Path(recorded)
    if checkpoint.is_file() and checkpoint.resolve().is_relative_to(run_dir.resolve()):
        return str(recorded)
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the curriculum-bootstrap pipeline headlessly (CLI mirror of ppo_bootstrap.ipynb).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to the bootstrap YAML config (default: {DEFAULT_CONFIG}, or with --resume the run's resolved_config.yaml)",
    )
    p.add_argument("--output-dir", type=str, default=None, help="Output dir (default: benchmarks/bootstrap/<timestamp>)")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="RUN_DIR",
        help="Continue the interrupted run in RUN_DIR (its output dir): skip the promoted stages, resume the "
        "running one from its latest checkpoint",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="With --resume: continue even though the config differs materially from RUN_DIR/resolved_config.yaml "
        "(or, with --config, although that record is missing)",
    )
    p.add_argument(
        "--device", type=str, default=None, help="Device: cpu, cuda, or auto (default: the config's ppo.device, 'auto')"
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="Override a config value (dotted key), e.g. --set env.enabled_units='[W,M,C,A,K]'. Repeatable.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Fail when the config sets fields the curriculum runner does not read (default: warn)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="The run's seed (cfg.seed), applied after --set; the same as --set seed=N, which it cannot be combined with",
    )
    p.add_argument(
        "--resume-if-exists",
        action="store_true",
        help="With --output-dir: exit 0 if the run there finished, 3 if it stalled, resume it if it was interrupted, "
        "start it if the directory is new (the idempotent per-seed command of scripts/train/run_seeds.py)",
    )
    p.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        metavar="N",
        help="torch.set_num_threads(N) in the training process (default: leave torch's choice)",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Load, override and validate the config, print the stage table, and exit without writing anything",
    )

    # Behaviour-cloning warm-start (notebook section 3c-3e). Off by default;
    # supports both multi_discrete and flat_discrete (incl. SpatialPointerPolicy).
    p.add_argument("--build-bc", action="store_true", help="Build a BC warm-start before the curriculum")
    p.add_argument(
        "--bc-scenarios", type=str, default="configs/imitation/bc_beginner_warmstart.yaml", help="BC scenarios YAML"
    )
    p.add_argument("--bc-epochs", type=int, default=60, help="BC training epochs")
    p.add_argument("--bc-batch-size", type=int, default=128, help="BC batch size")
    p.add_argument("--bc-learning-rate", type=float, default=3e-4, help="BC learning rate")
    p.add_argument("--bc-seed", type=int, default=42, help="BC seed")
    p.add_argument("--bc-end-turn-weight", type=float, default=30.0, help="BC end_turn demo loss weight")

    # Post-training artifacts.
    p.add_argument("--skip-plots", action="store_true", help="Skip chart generation")
    p.add_argument("--skip-videos", action="store_true", help="Skip per-stage replay videos")
    p.add_argument("--sanity-episodes", type=int, default=100, help="Final sanity-eval episodes (0 to skip)")

    # GCS persistence.
    p.add_argument(
        "--gcs-output",
        type=str,
        default=None,
        help="gs:// base to upload the output dir to (default: GCS_OUTPUT_URI / AIP_MODEL_DIR env)",
    )
    p.add_argument("--no-gcs", action="store_true", help="Never upload to GCS even if an env URI is set")
    logsetup.add_log_level_argument(p)
    return p


def _write_resolved_config(cfg, output_dir: Path) -> None:
    """Record the config the run uses, with the runner's derived values filled in.

    ``resolve_config`` fills ``env.pad_to_size`` and
    ``env.flat_action_version`` the way ``run_curriculum`` will, so the
    record rebuilds the run's observation and action spaces; the unresolved
    dump left pad_to_size null for every mixed-size curriculum (review
    rltrain-13). Atomic, and not best effort: ``--resume`` checks its config
    against this record, and a run that trained on without it could not be
    resumed (review boot-3), so a failure stops the run before it trains.
    """
    from reinforcetactics.rl.bootstrap import write_run_record

    try:
        write_run_record(cfg, output_dir)
    except Exception as exc:  # noqa: BLE001 - any failure to write the record ends the run
        raise SystemExit(
            f"could not write {output_dir / 'resolved_config.yaml'} ({exc}); not training: without its config "
            "record the run could not be resumed"
        ) from None


def _print_stage_table(cfg) -> None:
    from reinforcetactics.rl.bootstrap import curriculum_feasibility, feasibility_warnings

    stages = cfg.curriculum.stages
    print(f"Config stages: {len(stages)} | enabled_units={cfg.env.enabled_units} | n_envs={cfg.env.n_envs} | seed={cfg.seed}")
    for s, evals in zip(stages, curriculum_feasibility(cfg), strict=True):
        gate = f" eval_opp={s.for_evaluation().opponent}" if s.eval_opponent else ""
        if s.eval_seat_aggregate:
            gate += f" seat_aggregate={s.eval_seat_aggregate}"
        # Evals the gate can judge inside the budget (fewest-most, by where
        # the stage starts between two evals) against the number it needs.
        low, high = evals["gate_evals_min"], evals["gate_evals_aligned"]
        span = f"{low}" if low == high else f"{low}-{high}"
        print(
            f"  {s.name:<30s} opp={s.opponent:<10s}{gate} WR>={s.promotion_win_rate:>4.0%} "
            f"budget={s.max_timesteps:>12,} gate_evals={span} (needs {evals['needed']})"
        )
    budget = sum(s.max_timesteps for s in stages)
    worst = sum(s.max_timesteps * (1 + s.resolve_max_retries(cfg.curriculum)) for s in stages)
    print(f"  total budget: {budget:,} env steps ({worst:,} if every stage used all its retries)")
    # Never an error, --strict included: configs/ppo/advanced_bridge_pilot.yaml
    # is unpromotable on purpose (review boot-2).
    for warning in feasibility_warnings(cfg):
        print(f"  [warn] {warning}")


# Subdirectories a run directory may hold before training writes anything:
# the seed launcher's per-session logs, and folders other tools create.
_NON_TRAINING_DIRS = frozenset({"logs", "charts", "videos", "checkpoints", "tensorboard"})
_TRAINING_FILES = ("run_manifest.json", "bootstrap_results.csv", "train_metrics.csv")


def _training_output(output_dir: Path) -> list[str]:
    """What in ``output_dir`` is output of a training run (empty: nothing is)."""
    found = [name for name in _TRAINING_FILES if (output_dir / name).exists()]
    if output_dir.is_dir():
        for child in sorted(output_dir.iterdir()):
            if child.is_dir() and child.name not in _NON_TRAINING_DIRS and any(p.is_file() for p in child.rglob("*")):
                found.append(f"{child.name}/")
    return found


def _recorded_stall_verdict(status: dict) -> str:
    """Why the run stalled, as its ``run_status.json`` records it.

    The ``verdict`` the runner wrote; a record from before it was written
    gets the same sentence derived from its gate record. Printing the peak
    point win rate next to the threshold instead read as a pass for a
    Wilson or rolling gate that never reached it (review rep-10).
    """
    verdict = status.get("verdict")
    if isinstance(verdict, str) and verdict:
        return verdict
    from reinforcetactics.rl.bootstrap import stall_verdict

    try:
        return stall_verdict(
            status.get("peak_win_rate"), float(status["threshold"]), status.get("patience"), status.get("gate")
        )
    except (KeyError, TypeError, ValueError):
        return "no verdict recorded"


def _resume_if_exists(args) -> int | None:
    """Decide what ``--resume-if-exists`` does with ``--output-dir``, before any output is written.

    Returns an exit code when there is nothing to train (the run finished:
    0; it stalled: 3), or None to go on -- with ``args.resume`` set when the
    directory holds an interrupted run, which then resumes exactly as
    ``--resume <output-dir>`` would (the config checks against its record
    included). With ``--build-bc``, the command that started the run repeated:
    a run whose warm start is built continues with the checkpoint its record
    names, and one stopped while it was being built, before anything trained,
    starts over and builds it. A directory with training output but no
    ``resolved_config.yaml`` is refused (SystemExit): it is not a run this
    script can continue, and starting over would mix two runs.
    """
    # The launcher's and the report's classifier (stdlib only), so the three
    # cannot disagree about what a directory holds.
    from reinforcetactics.experiments import run_state

    if args.resume:
        _usage_error("--resume-if-exists decides by itself whether to resume; drop --resume")
    if not args.output_dir:
        _usage_error("--resume-if-exists needs --output-dir (the run directory to start or continue)")
    output_dir = Path(args.output_dir)
    state = run_state.classify_run(output_dir)
    if state.kind == run_state.COMPLETED:
        print(f"{output_dir}: already complete (run_status.json: completed_curriculum); nothing to do")
        return EXIT_OK
    if state.kind == run_state.STALLED:
        status = dict(state.evidence.status or {})
        print(
            f"{output_dir}: stalled at stage '{status.get('stalled_stage')}' ({_recorded_stall_verdict(status)}; "
            f"{status.get('retries_used', 0)} retry/retries); a stall is a result, not resumed (exit {EXIT_STALLED})"
        )
        return EXIT_STALLED
    if state.kind == run_state.INTERRUPTED:
        # resolved_config.yaml is there and the run did not end (or it
        # completed and lost final_model.zip, which a resume rebuilds).
        if (
            args.build_bc
            and (output_dir / BC_PENDING_MARKER).exists()
            and not _training_output(output_dir)
            and _built_bc_warm_start(output_dir) is None
        ):
            # Stopped while the warm start was being built, before anything
            # trained: there is nothing to resume, and this command builds it.
            print(f"{output_dir}: stopped before its --build-bc warm start was built; building it again")
            return None
        print(f"{output_dir}: interrupted run found; resuming it")
        args.resume = str(output_dir)
        if args.build_bc:
            # The command that started the run, repeated (run_seeds.py does):
            # its --config names no warm start, or the one --build-bc
            # replaced; the run's record names the one that was built.
            args.built_bc_warm_start = _built_bc_warm_start(output_dir)
            print("  note: --build-bc ignored; the run's record already names its warm start")
            args.build_bc = False
        return None
    found = _training_output(output_dir)
    if found:
        raise SystemExit(
            f"--resume-if-exists: {output_dir} has training output ({', '.join(found[:8])}) but no resolved_config.yaml, "
            "so it is not a train_bootstrap.py run dir this command can continue; pick another --output-dir"
        )
    return None


# ---------------------------------------------------------------------------
# Behaviour cloning warm-start (optional; notebook sections 3c-3e)
# ---------------------------------------------------------------------------


def _check_bc_scenarios(cfg, args) -> None:
    """Make the checks --build-bc's build makes before it plays an episode, before anything is written.

    The build used to be the first to read --bc-scenarios, after the run
    directory and its record existed: a file it could not find, or whose
    roster, fog setting or map grid did not fit the env the first stage
    trains in, failed the run (and every --resume-if-exists relaunch) with a
    traceback, while --check-only said "Config OK" (review bc-1). A file
    that does not exist or load is a usage error (exit 2), and so is one with
    a value no episode can be played with (an unknown bot, a count that is
    not a positive integer, a value of the wrong type, a map file that does
    not exist); scenarios that do not fit are a config the run cannot start
    with (exit 1), in the builder's words.
    """
    from yaml import YAMLError

    from reinforcetactics.rl.cli_config import config_error_message
    from reinforcetactics.rl.imitation import check_bc_scenarios_for_config, load_bc_scenarios_for_config

    path = Path(args.bc_scenarios)
    if not path.is_file():
        _usage_error(f"--bc-scenarios {path} does not exist")
    try:
        scenarios = load_bc_scenarios_for_config(cfg, path)
    except (OSError, TypeError, ValueError, YAMLError) as exc:
        _usage_error(config_error_message(path, exc, label=f"--bc-scenarios {path}"))
    try:
        check_bc_scenarios_for_config(cfg, scenarios, seed=args.bc_seed)
    except TypeError as exc:
        # A value of a type the loader does not check (enabled_units: 5, say).
        _usage_error(f"--bc-scenarios {path}: {exc}")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"--bc-scenarios {path}: {exc}") from None


def _check_warm_start_loads(cfg, stage, config_path: Path) -> None:
    """Load ``cfg.warm_start_path`` as the run will, into the model it builds for ``stage``, before anything is written.

    The run builds its model from ``cfg.ppo`` on the stage's env and loads
    the warm start with ``set_parameters(exact_match=True)``. A checkpoint
    of another grid, action space or network failed there with a torch
    traceback once the run directory had been written, and on every
    relaunch, while --check-only passed it (review bc-2). Built on the CPU,
    which is enough to compare the parameters (a second or two). Exit 1, a
    config the run cannot start with, when it does not load.
    """
    from reinforcetactics.rl.bootstrap import make_stage_env
    from reinforcetactics.rl.runtime import build_ppo

    env = make_stage_env(stage, cfg.env, seed=cfg.seed, gamma=cfg.ppo.gamma)
    try:
        model = build_ppo(cfg.ppo, env, seed=cfg.seed, device="cpu")
        try:
            model.set_parameters(str(cfg.warm_start_path), exact_match=True, device="cpu")
        except Exception as exc:  # noqa: BLE001 - whatever the run's own load would raise
            detail = " ".join(str(exc).split())
            detail = detail if len(detail) <= 600 else detail[:600] + " ..."
            raise SystemExit(
                f"{config_path}: warm_start_path '{cfg.warm_start_path}' does not load into the network this config "
                f"trains in stage '{stage.name}': {type(exc).__name__}: {detail}{_warm_start_space_hint(cfg)}"
            ) from None
    finally:
        env.close()


def _warm_start_space_hint(cfg) -> str:
    """A line naming ``env.action_space_type`` when the warm start was trained on the other action space, else ''.

    A config that leaves the field out now trains flat_discrete;
    warm started from a checkpoint of an older multi_discrete run, the load
    fails on the action head's size, which says nothing about the cause.
    """
    from reinforcetactics.rl.config import ACTION_SPACE_DEFAULT_NOTE
    from reinforcetactics.rl.gym_env import action_space_kind, checkpoint_action_space

    try:
        space = checkpoint_action_space(cfg.warm_start_path)
    except Exception:  # noqa: BLE001 - only a hint: the load error above is reported either way
        return ""
    kind = action_space_kind(space)
    if kind is None or kind == cfg.env.action_space_type:
        return ""
    return (
        f"\nThe checkpoint is {kind} ({space}); this config trains {cfg.env.action_space_type} "
        f"(env.action_space_type: {ACTION_SPACE_DEFAULT_NOTE}). "
        f"State `env.action_space_type: {kind}` in the config to warm start from it."
    )


def _bc_build(cfg, output_dir: Path, args):
    """Build a BC warm-start checkpoint and point cfg.warm_start_path at it."""
    from reinforcetactics.rl.imitation import BC_VAL_FRACTION, build_bc_warmstart_for_config

    bc_model, bc_dataset, bc_stats, _checkpoint = build_bc_warmstart_for_config(
        cfg,
        output_dir,
        scenarios_path=args.bc_scenarios,
        n_epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        learning_rate=args.bc_learning_rate,
        seed=args.bc_seed,
        end_turn_weight=args.bc_end_turn_weight,
        val_fraction=BC_VAL_FRACTION,
    )
    return bc_model, bc_dataset, bc_stats


def _bc_config(args, config_path: Path) -> dict:
    """The build's arguments, under the names scripts/build_bc_warmstart.py records them (charts/bc/*.json)."""
    from reinforcetactics.rl.imitation import BC_VAL_FRACTION, bc_config_record

    return bc_config_record(
        curriculum_config=config_path,
        scenarios=args.bc_scenarios,
        n_epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        learning_rate=args.bc_learning_rate,
        seed=args.bc_seed,
        end_turn_weight=args.bc_end_turn_weight,
        val_fraction=BC_VAL_FRACTION,
    )


def _bc_diagnostics(bc_dataset, bc_stats, charts_dir: Path, plt, bc_config: dict) -> None:
    """BC statistics under charts/bc (always), with the training-curve and demo-outcome charts unless ``plt`` is None.

    The JSON carries the held-out and per-seat numbers; --skip-plots used to
    drop it with the charts (review bc-4).
    """
    from reinforcetactics.rl.imitation import save_bc_diagnostics

    saved = save_bc_diagnostics(bc_dataset, bc_stats, charts_dir, bc_config=bc_config)
    bc_charts = saved["charts_dir"]
    if plt is not None:
        from reinforcetactics.rl.viz import plot_bc_demo_outcomes, plot_bc_training_curves

        if bc_stats:
            _close(plot_bc_training_curves(bc_stats, charts_dir=bc_charts), plt)
        if getattr(bc_dataset, "scenario_stats", None):
            _close(plot_bc_demo_outcomes(bc_dataset.scenario_stats, charts_dir=bc_charts), plt)
    print(f"BC: statistics{'' if plt is None else ' and charts'} -> {bc_charts}")


def _bc_sanity_eval(cfg, bc_model, charts_dir: Path, bc_config: dict) -> None:
    """Greedy + sampling eval of the warm-start vs the bot ladder (notebook section 3e), recorded under charts/bc."""
    from reinforcetactics.rl.imitation import run_bc_sanity_eval

    run_bc_sanity_eval(bc_model, cfg, n_episodes=30, charts_dir=charts_dir, bc_config=bc_config)


# ---------------------------------------------------------------------------
# Curriculum post-processing (notebook sections 4b-9)
# ---------------------------------------------------------------------------


def _snapshot_stage_checkpoints(result, cfg, output_dir: Path):
    """Flatten per-stage checkpoints and build the stage_checkpoints map (section 4b)."""
    from reinforcetactics.rl.bootstrap import snapshot_stage_checkpoints

    stage_checkpoints = snapshot_stage_checkpoints(result, cfg, output_dir)
    print(f"Snapshotted {len(stage_checkpoints)} stage checkpoints -> {output_dir / 'checkpoints'}")
    return stage_checkpoints


def _import_pyplot():
    """``matplotlib.pyplot`` for the run's charts, or a SystemExit that says how to run without it."""
    try:
        import matplotlib.pyplot as plt  # MPLBACKEND=Agg set at the top of this file
    except ImportError as exc:
        raise SystemExit(
            f"the run's charts need matplotlib, which cannot be imported ({exc}). Install it "
            "(pip install matplotlib), or pass --skip-plots to train without charts."
        ) from None
    return plt


def _close(fig, plt) -> None:
    """Close a figure (or dict/list of figures) to free memory in long runs."""
    if fig is None:
        return
    figs = fig.values() if isinstance(fig, dict) else (fig if isinstance(fig, (list, tuple)) else [fig])
    for f in figs:
        if f is not None:
            plt.close(f)


def _curriculum_plots(result, cfg, charts_dir: Path, plt, *, output_dir: Path | None = None) -> None:
    """All curriculum + per-stage diagnostic charts (notebook section 5)."""
    from reinforcetactics.rl import viz
    from reinforcetactics.rl.bootstrap import load_curriculum_train_records

    history = result.get("history") or []
    if not history:
        print("Plots: skipped — no eval history.")
        return

    _close(viz.plot_curriculum_summary(history, cfg.curriculum.stages, charts_dir=charts_dir), plt)
    _close(viz.plot_curriculum_metrics(history, charts_dir=charts_dir), plt)
    _close(
        viz.plot_curriculum_composition_summary(history, charts_dir=charts_dir / "curriculum", final_evals_to_average=3),
        plt,
    )

    for h in history:
        if not h["results"]:
            continue
        stage_charts = charts_dir / h["stage"]
        stage_charts.mkdir(parents=True, exist_ok=True)
        _close(viz.plot_stage_diagnostics(h["results"], charts_dir=stage_charts, title_suffix=h["stage"]), plt)

    # Eval curves across the whole curriculum on the cumulative timestep axis.
    # Prefer train_metrics.csv on disk so resumed runs include earlier sessions.
    run_root = output_dir if output_dir is not None else charts_dir.parent
    train_records = load_curriculum_train_records(run_root, result)
    all_results = [r for h in history for r in h["results"]]
    stage_boundaries = [h["results"][-1]["timesteps"] for h in history[:-1] if h["results"]]
    if all_results:
        _close(
            viz.plot_eval_curves(
                all_results,
                train_records=train_records,
                opponent_label="curriculum",
                charts_dir=charts_dir,
                stage_boundaries=stage_boundaries,
            ),
            plt,
        )
    print(f"Plots: charts written under {charts_dir}")


def _final_sanity_eval(result, cfg, episodes: int, output_dir: Path | None = None) -> None:
    """Evaluate the final checkpoint on the last trained stage and record it in ``output_dir/sanity_eval.json``."""
    from reinforcetactics.rl.bootstrap import run_final_sanity_eval

    run_final_sanity_eval(result, cfg, episodes=episodes, output_dir=output_dir)


def _record_videos(result, cfg, output_dir: Path, stage_checkpoints):
    """Record one replay .mp4 per stage (notebook section 8)."""
    from reinforcetactics.rl import record_curriculum_replays

    if not stage_checkpoints:
        return []
    videos_dir = output_dir / "videos"
    summary = record_curriculum_replays(
        cfg,
        stage_checkpoints,
        videos_dir,
        deterministic=cfg.eval.eval_deterministic,
    )
    print(f"Saved {len(summary)} replay video(s) -> {videos_dir}")
    return summary


def _individual_game_stats(video_summary, charts_dir: Path, plt) -> None:
    """Per-stage individual-game stat panels from the recorded replays (section 9)."""
    if not video_summary:
        return
    from reinforcetactics.rl.viz import plot_individual_game_stats

    stats_dir = charts_dir / "individual_game_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    for entry in video_summary:
        if entry.get("step_stats"):
            _close(plot_individual_game_stats(entry, charts_dir=stats_dir, title_suffix=entry["stage"]), plt)
    print(f"Individual-game stats -> {stats_dir}")


def _maybe_upload(output_dir: Path, args) -> None:
    """Upload the run directory to GCS when configured (final, runs even on stall)."""
    from reinforcetactics.cloud.storage import resolve_output_base, synced_by_wrapper, upload_tree

    base = args.gcs_output or (None if args.no_gcs else resolve_output_base())
    if not base:
        return
    dest = f"{base.rstrip('/')}/{output_dir.name}"
    if synced_by_wrapper(output_dir, dest):
        # Under scripts/cloud/vertex_train.py, whose final sync (after this
        # process exits) writes these same objects and skips the files its
        # periodic syncs already stored. Uploading here too re-sent every file,
        # checkpoints included, and on a SIGTERM spent Vertex's shutdown grace
        # period doing so before the files that had changed got their turn.
        print(f"Leaving {output_dir} to the entrypoint's final sync -> {dest}")
        return
    print(f"Uploading {output_dir} -> {dest} ...")
    count = upload_tree(str(output_dir), dest)
    print(f"Uploaded {count} file(s) to {dest}" if count else f"No files uploaded to {dest}")


def _exit_on_sigterm(signum: int, _frame: FrameType | None) -> NoReturn:
    """Turn SIGTERM into ``SystemExit`` so ``main``'s ``finally`` upload runs.

    Python's default SIGTERM action ends the process on the spot, skipping
    every ``finally`` block, so a cancelled or preempted Vertex job
    (vertex_train.py forwards Vertex's SIGTERM here) lost its whole run
    directory. Raising unwinds the stack instead. The handler disarms itself
    first: a repeated SIGTERM must not abort the upload it is waiting for.
    SIGKILL at the end of the grace period still ends the process, which is
    why vertex_train.py also syncs the run directory periodically.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # os.write rather than print: the signal may have interrupted a print,
    # and re-entering the buffered stdout from here raises RuntimeError
    # ("reentrant call"), which would replace the SystemExit below.
    try:
        os.write(2, f"\n🛑 Received signal {signum}; stopping, then uploading the output directory.\n".encode())
    except OSError:
        pass
    raise SystemExit(EXIT_TERMINATED)


# Run dirs this invocation of main() locked; released when it returns.
_LOCKED_DIRS: list[Path] = []


def _lock_run_dir(run_dir: Path) -> int | None:
    """Hold ``run_dir``'s lock until main() returns (SystemExit if another process holds it)."""
    from reinforcetactics.experiments.seed_runs import RunLockedError, acquire_run_lock

    try:
        fd = acquire_run_lock(run_dir)
    except RunLockedError as exc:
        raise SystemExit(f"{exc}") from None
    if fd is None:
        print(f"  note: cannot lock {run_dir} (no file locks here); nothing stops a second trainer in it")
    else:
        _LOCKED_DIRS.append(run_dir)
    return fd


def main(argv: list[str] | None = None) -> int:
    """The CLI (see the module docstring); the run dir's lock is held until it returns.

    ``_main`` installs its own SIGTERM handling (raise, then ignore during the
    final upload). The caller's handler is put back on return, so an in-process
    caller (a notebook, a test) is not left ignoring SIGTERM, a disposition
    every child process it starts afterwards would inherit.
    """
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        return _main(argv)
    finally:
        from reinforcetactics.experiments.seed_runs import release_run_lock

        while _LOCKED_DIRS:
            release_run_lock(_LOCKED_DIRS.pop())
        signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)


def _main(argv: list[str] | None = None) -> int:
    # Installed first so a SIGTERM at any point after startup reaches the
    # finally block below instead of killing the process outright.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    args = build_parser().parse_args(argv)
    logsetup.configure_logging(args.log_level, default="INFO")
    set_keys = [item.partition("=")[0].strip() for item in (args.set or [])]
    if args.seed is not None and "seed" in set_keys:
        _usage_error("--seed and --set seed=... both set the seed; use one of them")
    if args.torch_threads is not None and args.torch_threads < 1:
        _usage_error(f"--torch-threads must be >= 1, got {args.torch_threads}")
    # The run dir's lock, before anything reads the directory. A directory
    # that does not exist yet is locked when it is created, below (so a run
    # refused before then writes nothing), still before anything is written
    # into it. The lock is held until main() returns.
    lock_taken = False
    early = args.resume or args.output_dir
    if not args.check_only and early and Path(early).is_dir():
        _lock_run_dir(Path(early))
        lock_taken = True
    if args.resume_if_exists:
        # Under --check-only too (it only reads): the preflight then answers
        # as the real command would for a finished or stalled directory.
        decided = _resume_if_exists(args)
        if decided is not None:
            return decided
        if args.force and not args.resume:
            print("  note: --force has no effect on a fresh start")
            args.force = False

    # Heavy imports are deferred until after arg parsing so --help works without
    # torch / sb3 / the rest of the package installed.
    from yaml import YAMLError

    import reinforcetactics.rl.bootstrap as bootstrap
    from reinforcetactics.rl.bootstrap import CurriculumStalled
    from reinforcetactics.rl.cli_config import parse_set_items
    from reinforcetactics.rl.config import (
        IgnoredConfigFieldWarning,
        apply_overrides,
        check_ignored_config_fields,
        load_config,
    )
    from reinforcetactics.rl.runtime import limit_torch_threads, resolve_device

    resume_dir = Path(args.resume) if args.resume else None
    stale_bc_marker: Path | None = None
    if resume_dir is not None:
        if args.build_bc:
            _usage_error("--resume continues a run; it cannot be combined with --build-bc")
        if args.output_dir and Path(args.output_dir).resolve() != resume_dir.resolve():
            _usage_error(f"--resume {resume_dir} writes into that directory; drop --output-dir {args.output_dir}")
        has_record = (resume_dir / "resolved_config.yaml").is_file()
        if not has_record and not (args.config and args.force):
            raise SystemExit(
                f"--resume {resume_dir}: no resolved_config.yaml there (not a train_bootstrap.py run directory, or its "
                "config record was lost). To resume a run whose record is gone, pass its config with --config and "
                "--force; that config becomes the record."
            )
        if (resume_dir / BC_PENDING_MARKER).exists() and has_record and _built_bc_warm_start(resume_dir) is not None:
            # The build finished: the record names the warm start and it is
            # there. The marker is a leftover (a run directory restored from
            # a bucket that still held it, or a kill between the record's
            # write and the marker's removal); removed below, once the run
            # is validated and --check-only has returned.
            stale_bc_marker = resume_dir / BC_PENDING_MARKER
            print(f"  note: {stale_bc_marker} is left over from a finished --build-bc; the record names the warm start")
        elif (resume_dir / BC_PENDING_MARKER).exists():
            if not args.force:
                raise SystemExit(
                    f"--resume {resume_dir}: this run was started with --build-bc and stopped before the BC warm start "
                    "was built, so resuming it would train stage 1 without one. Start a new run, or pass --force to "
                    "resume it without the warm start."
                )
            print(f"  [warn] {resume_dir} never finished its --build-bc warm start; resuming without one (--force)")
    elif args.force:
        _usage_error("--force only applies to --resume")
    # The run's own record, read back: --resume without --config.
    from_record = not args.config and resume_dir is not None
    if args.config:
        config_path = Path(args.config)
    elif resume_dir is not None:
        config_path = resume_dir / "resolved_config.yaml"
    else:
        config_path = Path(DEFAULT_CONFIG)
    try:
        # Values are YAML scalars / lists; a YAML null unsets the field.
        set_overrides = parse_set_items(args.set)
    except ValueError as exc:
        _usage_error(str(exc))
    # A config that does not load or validate, with the overrides given, is
    # a usage error: one line and exit 2 before anything is written, not a
    # traceback.
    try:
        if from_record:
            # With the meaning it had when written (a pre-change record gated
            # on the greedy policy and had no stall retries).
            cfg = bootstrap.load_recorded_config(config_path)
        else:
            cfg = load_config(config_path)
        if getattr(args, "built_bc_warm_start", None):
            # --resume-if-exists --build-bc continuing a run whose warm start is
            # built: without this the --config above differs from the run's record
            # at warm_start_path, and the resume is refused.
            cfg = apply_overrides(cfg, {"warm_start_path": args.built_bc_warm_start})
        if set_overrides:
            cfg = apply_overrides(cfg, set_overrides)
        if args.seed is not None:
            # After --set, as --set seed=N would be; on a resume the check below
            # refuses a seed that differs from the run's record (unless --force).
            cfg = apply_overrides(cfg, {"seed": args.seed})
        if args.device:
            # Recorded, like any other override. Without the flag the config's
            # own ppo.device is recorded as written: an ``auto`` stays ``auto``
            # in resolved_config.yaml, so a resume on another machine picks that
            # machine's device instead of the first one's (review cfg-13).
            cfg.ppo.device = args.device
        device = resolve_device(cfg.ppo.device)
        if args.build_bc and cfg.warm_start_path:
            # --build-bc replaces it, so it is not read: resolve_config below
            # would look for a flat_discrete table version inside it, and a
            # placeholder path names no file yet.
            print(f"BC: NOTE -- --build-bc replaces the configured warm_start_path {cfg.warm_start_path!r}")
            cfg.warm_start_path = None
        # Fail before any output or training on a warm-start checkpoint that is
        # not there (--build-bc writes its own; a resume reads it only when
        # stage 1 starts over, which the plan below checks), on a config that
        # would crash when the run starts, and report the fields the curriculum
        # runner does not read (an error with --strict).
        cfg.validate(check_files=not args.build_bc and resume_dir is None)
        bootstrap.preflight_config(cfg)
        # The shaping/discount pairing as the curriculum trains it, whatever the
        # config's algorithm label says; on a resume, a run whose own record
        # fails it too resumes with a note, which run_curriculum logs once the
        # run starts (--check-only does not get that far).
        pairing_note = bootstrap.check_turn_shaping_as_trained(cfg, resume_dir)
        if pairing_note and args.check_only:
            print(f"  [warn] {pairing_note}")
        if not from_record:
            check_ignored_config_fields(
                cfg,
                bootstrap.CONSUMED_CONFIG_FIELDS,
                entry_point="train_bootstrap.py",
                strict=args.strict,
                algorithms=bootstrap.CONSUMED_ALGORITHMS,
                hints=bootstrap.IGNORED_FIELD_HINTS,
            )
        else:
            # The run's own record: not checked as a whole. It is a full dump,
            # checked when the run was created, and what it holds in the
            # sections this runner does not read are the defaults of the code
            # that wrote it; where one of those defaults has changed since, the
            # report named it as a field "this config sets" and --strict
            # refused the resume. Only what --set changes on it is checked.
            _check_set_keys_are_read(set_overrides, cfg, strict=args.strict)
        # pad_to_size and flat_action_version exactly as run_curriculum will
        # resolve them, so the record written below (and every post-run stage
        # env: sanity eval, replays) matches training. Re-resolved after
        # --build-bc sets warm_start_path.
        cfg = bootstrap.resolve_config(cfg)
    except (KeyError, OSError, TypeError, ValueError, YAMLError) as exc:
        _config_error(config_path, exc)

    if resume_dir is not None:
        # Refuse to continue a run with a config that trains or measures
        # something else (a different curriculum, env, gate, ...) unless told to.
        try:
            differences = bootstrap.resume_config_differences(cfg, resume_dir) if has_record else []
        except bootstrap.ResumeError as exc:
            raise SystemExit(f"--resume {resume_dir}: {exc}") from None
        except (KeyError, OSError, TypeError, ValueError, YAMLError) as exc:
            # With --config, the first read of the run's record (cut short by a
            # sync, say): what --resume without --config says about the same file.
            _config_error(resume_dir / "resolved_config.yaml", exc)
        space_stated = _states_action_space(config_path, set_overrides, from_record=from_record)
        try:
            fixed = bootstrap.resume_fixed_differences(cfg, resume_dir, differences)
            if fixed:
                message = bootstrap.fixed_resume_message(fixed, resume_dir, space_stated=space_stated)
                raise SystemExit(f"--resume {resume_dir}: {message}")
            if differences and not args.force:
                listed = "\n".join(f"  {d}" for d in differences[:40])
                raise SystemExit(
                    f"--resume {resume_dir}: the config differs from the run's resolved_config.yaml at:\n{listed}\n"
                    "Resume with the run's own config (omit --config), or pass --force to continue with this one."
                )
            # What run_curriculum will decide, made here so that --check-only
            # gives the real answer and a run that cannot be resumed (it
            # stalled, a record is lost) is refused before anything is written.
            # With --force this also checks the saved gate evidence while the
            # original resolved config is still in place.
            plan = bootstrap._plan_resume(cfg, resume_dir, force=args.force)
            bootstrap.check_resume_warm_start(cfg, plan, resume_dir)
            # Before anything is written: without a record to compare (lost,
            # resumed with --config --force), a config of the other action
            # space wrote its record and then failed to load the checkpoint.
            bootstrap.check_resume_checkpoint_space(cfg, plan, space_stated=space_stated)
        except bootstrap.ResumeError as exc:
            raise SystemExit(f"--resume {resume_dir}: {exc}") from None
        # A resume reads the warm start only when it has no checkpoint to continue from.
        warm_start_stage = None
        if plan.model_path is None and not plan.completed and plan.start_index < len(cfg.curriculum.stages):
            warm_start_stage = cfg.curriculum.stages[plan.start_index]
        run_id = resume_dir.name
        output_dir = resume_dir
    else:
        warm_start_stage = cfg.curriculum.stages[0]
        differences = []
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_dir) if args.output_dir else Path("benchmarks") / "bootstrap" / run_id
        # A fresh start inside an existing run reset its manifest, appended to
        # its train_metrics.csv and TensorBoard curve and left its other
        # stages' output beside the new run's (review boot-v1).
        found = _training_output(output_dir)
        if found:
            raise SystemExit(
                f"--output-dir {output_dir} already holds a training run ({', '.join(found[:8])}); starting over "
                f"there would mix the two runs. Continue it with --resume {output_dir} (or --resume-if-exists), or "
                "pick a new --output-dir."
            )
    # What the run reads before it trains, read here as it will be, so that
    # --check-only gives the real answer and a run that would fail on it
    # fails before anything is written: --build-bc's scenarios, or the warm
    # start a freshly built model loads.
    if args.build_bc:
        _check_bc_scenarios(cfg, args)
    elif cfg.warm_start_path and warm_start_stage is not None:
        _check_warm_start_loads(cfg, warm_start_stage, config_path)
    if args.check_only:
        print(f"Config OK: {config_path}" + (f" (resuming {resume_dir})" if resume_dir is not None else ""))
        _print_stage_table(cfg)
        return EXIT_OK
    # Only the charts need matplotlib, so --check-only and --skip-plots run
    # without it; a run that will plot finds out now, not after training.
    plt = None if args.skip_plots else _import_pyplot()
    if args.torch_threads is not None:
        print(f"torch threads: {limit_torch_threads(args.torch_threads)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not lock_taken:
        _lock_run_dir(output_dir)
    if stale_bc_marker is not None:
        stale_bc_marker.unlink(missing_ok=True)
    # Log context and the run log, once the run is validated and its directory
    # locked (the records since configure_logging go into the file first). A
    # run and seed passed down by the launcher (RT_LOG_CONTEXT) are kept.
    parent = logsetup.inherited_context()
    logsetup.set_context(run=parent.get("run", output_dir.name), seed=parent.get("seed", cfg.seed))
    logsetup.add_log_file(output_dir / "logs", "train")
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    import shutil

    if resume_dir is None:
        # The source YAML, for provenance...
        shutil.copy2(config_path, output_dir / config_path.name)
        # ...and the config actually used. The ``--set`` / ``--seed`` /
        # ``--device`` overrides above already changed ``cfg``, so the copied
        # YAML alone would record ``gamma: 0.99`` for a run launched with
        # ``--set ppo.gamma=0.997``; without this a --set sweep is
        # unreproducible from its own record.
        _write_resolved_config(cfg, output_dir)
    elif differences:
        # --force: keep the record of what the first session ran, and record
        # what this one runs.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(output_dir / "resolved_config.yaml", output_dir / f"resolved_config.before_resume_{stamp}.yaml")
        _write_resolved_config(cfg, output_dir)
    # (A forced resume of a run whose record was lost: run_curriculum writes
    # the record, after it has planned from what is left of the old ones.)

    verb = "Resuming bootstrap run" if resume_dir is not None else "Bootstrap run"
    print(f"\n🚀 {verb} {run_id} on {device}")
    print(f"Output dir: {output_dir}")
    _print_stage_table(cfg)

    exit_code = EXIT_OK
    try:
        if args.build_bc:
            # Until resolved_config.yaml names the warm start, a --resume of
            # this directory must not train without it.
            marker = output_dir / BC_PENDING_MARKER
            marker.write_text("--build-bc started; removed once resolved_config.yaml names the warm start\n")
            bc_model, bc_dataset, bc_stats = _bc_build(cfg, output_dir, args)
            cfg = bootstrap.resolve_config(cfg)
            _write_resolved_config(cfg, output_dir)
            marker.unlink(missing_ok=True)
            bc_config = _bc_config(args, config_path)
            _bc_diagnostics(bc_dataset, bc_stats, charts_dir, plt, bc_config)
            _bc_sanity_eval(cfg, bc_model, charts_dir, bc_config)

        try:
            with warnings.catch_warnings():
                # Reported above (an error under --strict); run_curriculum
                # would repeat the same report.
                warnings.simplefilter("ignore", IgnoredConfigFieldWarning)
                # ``resume`` only when resuming, so a stand-in run_curriculum
                # with the historical signature keeps working.
                if resume_dir is not None:
                    result = bootstrap.run_curriculum(cfg, output_dir=output_dir, resume=True, force=args.force)
                else:
                    result = bootstrap.run_curriculum(cfg, output_dir=output_dir)
        except bootstrap.ResumeError as exc:
            # A run that cannot be resumed (it stalled, a record is lost, the
            # config differs): say why, without a traceback.
            raise SystemExit(f"--resume {resume_dir}: {exc}") from None
        except CurriculumStalled as exc:
            print(f"\n⚠️  STALLED: {exc}")
            result = exc.partial_result()
            # A stall used to exit 0, so schedulers (and Vertex, which marks a
            # job failed only on a non-zero exit) recorded it as a success.
            # The partial result is still post-processed and uploaded below.
            exit_code = EXIT_STALLED

        if result is not None:
            stage_checkpoints = _snapshot_stage_checkpoints(result, cfg, output_dir)
            if not args.skip_plots:
                try:
                    _curriculum_plots(result, cfg, charts_dir, plt)
                except Exception as exc:  # noqa: BLE001 - best-effort post-processing
                    print(f"⚠️  Post-run curriculum plots failed (continuing): {exc}", file=sys.stderr)
            try:
                _final_sanity_eval(result, cfg, args.sanity_episodes, output_dir)
            except Exception as exc:  # noqa: BLE001 - best-effort post-processing
                print(f"⚠️  Post-run sanity eval failed (continuing): {exc}", file=sys.stderr)
            video_summary = []
            if not args.skip_videos:
                try:
                    video_summary = _record_videos(result, cfg, output_dir, stage_checkpoints)
                except Exception as exc:  # noqa: BLE001 - best-effort post-processing
                    print(f"⚠️  Post-run video recording failed (continuing): {exc}", file=sys.stderr)
            if not args.skip_plots and video_summary:
                try:
                    _individual_game_stats(video_summary, charts_dir, plt)
                except Exception as exc:  # noqa: BLE001 - best-effort post-processing
                    print(f"⚠️  Post-run individual-game stats failed (continuing): {exc}", file=sys.stderr)
            if exit_code == EXIT_STALLED:
                print(f"\n⚠️  Stalled (exit code {EXIT_STALLED}). Final model: {result.get('final_model_path')}")
            else:
                print(f"\n✅ Done. Final model: {result.get('final_model_path')}")
    finally:
        # Runs on success, on a stall, when an exception propagates (the
        # interpreter then exits 1), and on SIGTERM via _exit_on_sigterm.
        # The run is over by now, so a SIGTERM from here on (a cancel that
        # lands while a finished run uploads) is ignored rather than raised
        # inside upload_tree, which cut the upload short. The exit code then
        # still reports how the run ended; SIGKILL remains the hard stop.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        _maybe_upload(output_dir, args)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
