# Logging

Every program in the repository sets up logging through one module,
[`reinforcetactics/logsetup.py`](../reinforcetactics/logsetup.py). Library code
only calls `logging.getLogger(__name__)`; an entry point (a script's `main()`,
`python main.py`, a notebook) chooses the level, the console format and the run
log. This page is the user guide: the knobs, where each program writes its
log, the context on every line, recipes for reading logs, and how to wire up
a new entry point. The design and its reasons are in
[`REVIEW_logging_design_2026-12-18.md`](REVIEW_logging_design_2026-12-18.md).

## Knobs

Highest precedence first:

1. **`--log-level SPEC`** on any entry point that takes options. Commands with
   subcommands (`run_seeds.py`, `reproduce.py`) take it after the subcommand:
   `run_seeds.py launch --log-level DEBUG ...`.
2. **`RT_LOG_LEVEL=SPEC`** in the environment. A malformed value is ignored with
   a `WARNING` (`ignoring RT_LOG_LEVEL: ...`) and the default applies; a
   malformed `--log-level` is an argparse error.
3. **The entry point's default** (table below).

A SPEC is `LEVEL` or `LEVEL,logger=LEVEL,...`, with level names in any case. A
bare `LEVEL` sets the `reinforcetactics` logger tree; `logger=LEVEL` sets any
named logger, inside the package or not. The root logger is never changed, so
`root=...` is rejected. The SPEC that wins replaces the default one: only the
default's bare level survives, and only when the winner names no bare level.

```bash
python scripts/train/train_bootstrap.py --log-level DEBUG ...                      # the whole package
python scripts/train/train_bootstrap.py --log-level INFO,reinforcetactics.rl.evaluation=DEBUG ...
RT_LOG_LEVEL=WARNING python scripts/tournament.py --test                            # quieter
```

`--log-level` made some abbreviations ambiguous, so spell these options in
full: `--log-dir` (`train_self_play.py`, `train_feudal_rl.py`) and
`--log-conversations` (`scripts/tournament.py`), whose `--log`, `--lo` and
`--l` argparse now rejects, and `--lr` (`train_alphazero.py`) and
`--learning-rate` (`build_bc_warmstart.py`), whose `--l` it
rejects. Scripts that record their
arguments now record `log_level` too (`config.json` of `train_self_play.py` and
`train_feudal_rl.py`); `train_alphazero.py`'s
logged configuration leaves it out.

Third-party loggers that are still unset (`httpx`, `httpcore`, `urllib3`, `PIL`,
`matplotlib`, `google`, `google_genai`, `openai`, `anthropic`, `imageio`,
`asyncio`) are capped at `WARNING`; a SPEC entry such as `httpx=INFO` overrides
the cap. Setting an SDK or HTTP logger to `DEBUG` (by SPEC, by a direct
`setLevel`, or with `OPENAI_LOG=debug` / `ANTHROPIC_LOG=debug`) logs one
`WARNING`, because at `DEBUG` they can write request bodies, headers and prompts.

Other environment variables:

| Variable | Effect |
|---|---|
| `RT_LOG_FORMAT=json` | JSON lines on the console (worker consoles too). Log files stay text. |
| `RT_LOG_FILES=0` | No log files: `add_log_file()` opens nothing and returns `None`. The test suite runs with it. |
| `RT_LOG_EXPLAIN=1` | Every `configure_logging()` call prints `logsetup.describe()` as JSON to stderr: levels and where they came from, root's handlers, the file, the context, the hooks. |
| `RT_LOG_CONTEXT` | Set by a parent process, not by hand: a JSON object of context fields (`run`, `seed`, `job`) the child's records and log file name carry. |
| `RT_LOG_CAPTURED=1` | Set by a parent that already redirects the child's console to a file (`run_seeds.py` launches): the child's own log file is then JSON events instead of a second text copy. |

Parents build `RT_LOG_CONTEXT`, `RT_LOG_CAPTURED` and `RT_LOG_LEVEL` for a child
with `logsetup.child_env()`, which forwards the level this process was asked for
(by flag or environment) so the child matches it. On Vertex, `CLOUD_ML_JOB_ID`
becomes the `job` field when `RT_LOG_CONTEXT` names none (whether Vertex sets it
is unverified). Docker Compose passes `RT_LOG_LEVEL` and `RT_LOG_FORMAT` through
from `.env` (see [`docker/tournament/README.md`](../docker/tournament/README.md));
`submit_vertex_job.sh` puts `RT_LOG_LEVEL` and `RT_LOG_CONTEXT` into the job's
environment when they are set.

## What each entry point does

`<UTC>` is a `YYYYmmddTHHMMSSZ` stamp and `<pid>` the process id. `[.<run>-s<seed>]`
appears only when a parent passed `run` and `seed` through `RT_LOG_CONTEXT`, so
that sibling processes writing to one directory never collide. An entry point
opens its file only once its arguments are checked (`train_bootstrap.py` also
after `--check-only` and its run lock; the tournament scripts once
`TournamentConfig.validate()` finds no error), so a refused run writes nothing into
someone else's directory, and the file starts with the records emitted before
it was opened (kept in a buffer of 1000; a `WARNING` says how many were dropped
beyond that).

| Entry point | Default | Log file |
|---|---|---|
| `scripts/train/train_bootstrap.py` | `INFO` | `<output dir>/logs/train.<UTC>[.<run>-s<seed>].p<pid>.log` |
| `scripts/train/run_seeds.py` | `INFO` | None of its own; see the next row |
| &nbsp;&nbsp;each seed it launches locally | the launcher's `--log-level` / `RT_LOG_LEVEL`, else `INFO` | Console captured in `<run dir>/logs/train.<UTC>.log` by the launcher; the trainer's records as JSON in `<run dir>/logs/events.<UTC>.<run>-s<seed>.p<pid>.jsonl` |
| &nbsp;&nbsp;each seed it submits to Vertex | `--log-level` / `RT_LOG_LEVEL` of the submission, else `INFO` | The trainer's file as above, tagged `.<run>-s<seed>`, synced with the run |
| `scripts/cloud/vertex_train.py` (no options: `RT_LOG_LEVEL` only) | `INFO` | `./logs/vertex_train.<UTC>[.<run>-s<seed>].p<pid>.log`, synced with `logs/` |
| `scripts/train/train_self_play.py` | `INFO` | `<--log-dir>/{self_play,mixed_training}_<UTC>_s<seed>/logs/train.<UTC>[...].p<pid>.log` (the run directory is `RunContext`'s; see below) |
| `scripts/train/train_feudal_rl.py` | `INFO` | `<--log-dir>/feudal_rl_<UTC>_s<seed>/logs/train.<UTC>[...].p<pid>.log` (the run directory is `RunContext`'s; see below) |
| `scripts/train/train_alphazero.py` | `INFO` | `<--checkpoint-dir>/alphazero_<UTC>[_s<seed>]/logs/train.<UTC>[...].p<pid>.log` (the run directory is `RunContext`'s; `--output-dir` names it exactly, and `--resume` continues in the checkpoint's own) |
| `scripts/tournament.py` | `INFO` | `<--output-dir>/logs/tournament.<UTC>.p<pid>.log` |
| `docker/tournament/run_tournament.py` | `INFO` | `<output.results_dir>/logs/tournament.<UTC>.p<pid>.log` (`output/results/logs/` on the host) |
| `python main.py --mode play` | `INFO`; console `WARNING` | `logs/play.<UTC>.p<pid>.log`, relative to the working directory unless `settings.json` sets `paths.logs` |
| `python main.py --mode evaluate` / `stats` | `WARNING` | None |
| `scripts/eval/bot_ladder.py`, `difficulty_report.py`, `evaluate_checkpoint.py`, `round_robin_report.py`, `summarize_seeds.py`, `scripts/eval_agent.py` | `WARNING` | None |
| `scripts/build_bc_warmstart.py` | `INFO` | None |
| `benchmarks/ppo_advanced_bridge/reproduce.py` | `ERROR` | None |
| `examples/llm_bot_demo.py` (no options: `RT_LOG_LEVEL` only) | `INFO` | None |
| Notebooks (`logsetup.notebook(...)`) | the level passed in the notebook | None |

A level applies to the console and the file alike, except where a console level
is named (`python main.py --mode play`), so the file can keep more. Worker
processes (`SubprocVecEnv` envs, the eval pool, `bot_ladder.py`'s pool) take the
parent's levels, format and context and write to stderr only; they never open a
file. A worker's console lines carry its context, so under `run_seeds.py` they
land in the captured `train.<UTC>.log` with the seed and stage on each.

Besides logger records, each file holds three kinds of record that never reach a
console handler: `say()` narrative (`INFO`, logger `reinforcetactics.console`
unless the caller names one, written when that logger is enabled for `INFO`),
every Python warning (`WARNING`, logger `py.warnings`; the console still shows
the usual warning text once, and a worker logs it on its console instead), and
uncaught exceptions (`CRITICAL "uncaught exception"` with the traceback, or
`ERROR "uncaught exception in thread <name>"`, logger `reinforcetactics.uncaught`;
a `KeyboardInterrupt` is one `INFO` line). `faulthandler` is enabled on stderr in
every entry point and worker (not in notebooks), so a hard crash prints the
Python stacks.

## Line formats

Text, on the console and in `.log` files, with UTC timestamps:

```
2026-12-18T10:00:00.123Z INFO reinforcetactics.logsetup [pid=901 run=g_s3 seed=3 stage=stage_2 stage_index=1 rank=0 proc=env-0:stage_2]: worker started
2026-12-18T10:20:00.456Z WARNING reinforcetactics.rl.bootstrap [pid=812 run=g_s3 seed=3 stage=stage_2 stage_index=1 attempt=0]: could not close an env of stage 'stage_2'
Traceback (most recent call last):
  ...
```

JSON lines (`RT_LOG_FORMAT=json` on the console, and the `events.*.jsonl` file):
an object with `ts`, `severity`, `logger`, `message`, one key per context field,
and `exc` when there is a traceback. Numbers stay numbers (`"seed": 3`). This is
a transport for log tools, not a versioned schema: compute metrics from the run's
JSONL and CSV artifacts (`eval_results.jsonl`, `eval/outcomes.jsonl`, tournament
results), which carry the same `run`, `seed`, `stage` and `game` values to join on.

## Context keys

Rendered in this order; a key is shown only when it is set (`pid` always is).

| Key | Set by | Value |
|---|---|---|
| `pid` | every record | process id |
| `run` | `train_bootstrap.py`, `train_self_play.py`, `train_feudal_rl.py`, `train_alphazero.py`; a parent's `RT_LOG_CONTEXT` wins | the run directory's name |
| `seed` | the same | the run's seed |
| `job` | Vertex jobs submitted by `run_seeds.py` (else `CLOUD_ML_JOB_ID`) | the job's display name |
| `stage`, `stage_index` | `run_curriculum`, at the start of each stage | stage name, 0-based position |
| `attempt` | `run_curriculum` | 0, then +1 per stall retry; not passed to workers, which outlive attempts |
| `rank` | workers built from `wrap_worker_fns` | the env's index |
| `proc` | records from a process other than the main one | its name: `env-<rank>[:<stage>]` or `eval-<rank>[:<stage>]` for wrapped workers; multiprocessing's own name in `bot_ladder.py`'s pool |
| `thread` | records from a thread other than the main one | e.g. `ThreadPoolExecutor-0_1` for a tournament game |
| `tournament` | `scripts/tournament.py`, `docker/tournament/run_tournament.py` | the output directory's name (`results` in Docker) |
| `game`, `turn`, `player` | `TournamentRunner`, around each game and before each turn | the scheduled game id, the turn number, the player to move |
| `session`, `bot` | reserved; nothing sets them yet | |

A tournament's `game` id is its index in the schedule, the `idNNNN` in its
replay's file name. It is not the `Game k/N` or `[k/N]` counter of the runner's
lines. A resumed tournament numbers its remaining games afresh.

## Reading logs

The context renders as `key=value` separated by spaces and closed by `]`, so
match a value with `[] ]` after it (`seed=3` would also match `seed=31`).

The trainers' narrative (stage banners, eval lines, `[retry]` and stall lines)
is still `print()`, so it goes to stdout only until it moves to `say()` (design
doc §7.3). A run log (`train.*.log`, or `events.*.jsonl` under `run_seeds.py`)
holds logger records: library records, warnings, errors and uncaught
exceptions. On a clean run it can be almost empty. Under `run_seeds.py` the
launcher's console capture (`train.<UTC>.log`) holds both.

```bash
# The records one seed of a run_seeds group logged, its workers' included
# (print() lines carry no context: read the capture itself for those)
grep -hE ' seed=3[] ]' benchmarks/bootstrap/<group>_s3/logs/train.*.log

# The Vertex wrappers of a group share one logs/ prefix; the file name says the seed
gcloud storage ls 'gs://<bucket>/jobs/<group>/logs/vertex_train.*.<group>_s3-s3.*'

# One game of a tournament: what was logged while it played (bot records,
# warnings, errors) and the runner's start and result lines. --log-level DEBUG
# adds the engine's per-turn records. The id is the schedule index (the
# replay's idNNNN), not the [k/N] counter.
grep -hE ' game=12[] ]' tournament_results/logs/tournament.*.log

# All warnings and errors of a run (add -A20 to see the traceback after an ERROR)
grep -hE '^[0-9T:.-]+Z (WARNING|ERROR|CRITICAL) ' <run dir>/logs/train.*.log
```

With `jq` over the JSON events a `run_seeds.py` child writes (`RT_LOG_CAPTURED`).
They hold the same logger records as a `train.*.log`, so on a clean run the
first two may print nothing:

```bash
# All warnings and errors of a run, one compact line each
jq -c 'select(.severity == "WARNING" or .severity == "ERROR" or .severity == "CRITICAL")' \
  <run dir>/logs/events.*.jsonl

# One seed's records across a whole group
jq -r 'select(.seed == 3) | "\(.ts) \(.severity) \(.logger): \(.message)"' \
  benchmarks/bootstrap/<group>_s*/logs/events.*.jsonl

# JSON console lines from any entry point: keep the JSON, skip other output
RT_LOG_FORMAT=json python scripts/tournament.py --test 2>&1 | jq -R -c 'fromjson? | select(.severity == "ERROR")'
```

Once the narrative goes through `say()`, the events also hold each stage's
lines, and this lists one stage and the attempts it took:

```bash
jq -r 'select(.stage == "stage_3") | [.ts, .attempt, .message] | @tsv' <run dir>/logs/events.*.jsonl
```

## Notebooks

Call `logsetup.notebook()` once, after the notebook's setup: in the first code
cell after the last setup cell, or at the end of that cell. The setup cells are
those that set API keys, wherever they are (logsetup registers the
`*_API_KEY` values it finds when it is set up, so it must come after them), and
those that clone the repository or run `pip install` before the package is
first imported (importing it earlier fails on a fresh Colab or Kaggle runtime).
An optional install further down does not move the call.
`tests/test_logging_conventions.py` checks the placement;
`kaggle_environments_smoke_test.ipynb`, which never imports the package, is
exempt.

```python
from reinforcetactics import logsetup

logsetup.notebook("INFO")  # or a SPEC: "INFO,reinforcetactics.game.llm_bot=DEBUG"
```

- A level passed to `notebook()` wins over `RT_LOG_LEVEL`. Call `notebook()`
  with no level to let `RT_LOG_LEVEL` choose, with `INFO` as the default.
- It leaves IPython's exception hooks alone, keeps no log file and returns
  `describe()`. If the kernel already has a root handler, records go there
  (without context or redaction) and it prints a one-line notice;
  `force_console=True` adds ours as well, so lines print twice.
- `export_env=True` also sets `RT_LOG_LEVEL` to the level passed, so `!python`
  cells inherit it.

## Tests

`tests/conftest.py` runs every test with `RT_LOG_FILES=0` (subprocesses inherit
it), calls `logsetup.reset()` afterwards, and fails the test that leaves a
handler, hook, context, secret, `log_once` key or open scope behind. A test that
needs a log file sets `RT_LOG_FILES=1` with `monkeypatch`.

Under pytest, root already has pytest's capture handler, so `configure_logging`
adds no console and `caplog` sees every logger record. `say()` narrative,
warnings and uncaught-exception records are file-only and never reach `caplog`:
check those with `capsys` or by reading the file `logsetup.current_log_file()`
names. `tests/test_logsetup.py` covers the module and
`tests/test_logging_wiring.py` how each entry point uses it.

## Secrets

Our handlers redact the value of every `*_API_KEY` environment variable, values
passed to `logsetup.register_secret()` (8 characters or longer), and key-shaped
tokens (`sk-...`, `AIza...`, `Bearer ...`). A handler someone else installed on
root is not redacted: one our console stepped aside for (a notebook kernel's,
pytest's), or one kept beside ours with `force_console=True`. Python's
`logging.lastResort`, used when a host has emptied root, is not either.
`logsetup.describe()["console_redacted"]` is true only when our console is on
root and no other handler is.

## Adding an entry point

A new script, CLI subcommand, docker job or benchmark:

```python
from reinforcetactics import logsetup

log = logsetup.script_logger(__file__)  # reinforcetactics.scripts.<stem>; in the package: logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(...)
    logsetup.add_log_level_argument(parser)  # on each subparser of a subcommand CLI
    args = parser.parse_args()
    logsetup.configure_logging(args.log_level, default="INFO")  # "WARNING" and log_file=False for a report
    ...  # validate, --check-only, take the run lock
    parent = logsetup.inherited_context()  # a launcher's run and seed win
    logsetup.set_context(run=parent.get("run", run_dir.name), seed=parent.get("seed", args.seed))
    logsetup.add_log_file(run_dir / "logs", "train")
```

A trainer that owns a run directory gets the last three lines from
`reinforcetactics.experiments.run_context.RunContext` instead (as
`train_self_play.py` and `train_feudal_rl.py` do): entering the context takes the run lock, sets
`run` and `seed` the same way and opens `<run dir>/logs/train.*.log`. It is
the one library module besides `reinforcetactics/cli/main.py` that may call
`set_context()` and `add_log_file()`. Its signal handler writes its one line
with `logsetup.signal_note()`; the trainer logs the rest from its main loop.

```python
run = RunContext(new_run_dir(args.log_dir, "self_play", seed=args.seed), trainer="train_self_play.py", seed=args.seed)
with run:  # lock, log context, run log, SIGTERM / SIGINT stop flag
    run.write_config(record)  # config.json with a "provenance" key, at the start
    ...  # train; stop and save when run.stop_requested
    run.finish(total_timesteps=steps)
return run.exit_code  # run_status.json is written on the way out: completed / interrupted / failed
```

`inherited_context()` is what a parent passed through `RT_LOG_CONTEXT` (and
`job` from `CLOUD_ML_JOB_ID`), never what `set_context()` added, so a second
`main()` in one interpreter takes its own run and seed. A second
`configure_logging()` with `log_file=True` starts a new run: it closes the file
the last `add_log_file()` opened and drops what `set_context()` added (what the
parent passed stays), and the next `add_log_file()` gets the records in between.
With `log_file=False` the open file and the context stay.

`configure_logging()` comes first in `main()`, right after `parse_args()` and
unconditionally: not inside an `if`, a loop or an `except`, and after no other
work, logging or early return. Helpers of the same file that only build the
parser go into `ARGUMENT_HELPERS` in `tests/test_logging_conventions.py`; a
callback that calls `set_context()` or `add_log_file()` without being called by
name from the `__main__` path goes into `ENTRY_POINT_CALLBACKS` there.

Then, depending on what it does:

- **Worker processes:** `env_fns = logsetup.wrap_worker_fns(env_fns, kind="env")`
  before `SubprocVecEnv(env_fns)`, or
  `ProcessPoolExecutor(..., initializer=logsetup.worker_init, initargs=(logsetup.worker_spec(),))`
  (the same for `multiprocessing.Pool`).
- **Child interpreters:** `env.update(logsetup.child_env(captured=..., **fields))`,
  with `captured=True` when the child's console already goes to a file. A new
  `RT_*` variable for Vertex jobs also goes into `submit_vertex_job.sh`.
- **No configure call:** an entry point that cannot call `configure_logging`
  (an asset script that never imports the package) goes into the allowlist in
  `tests/test_logging_conventions.py`, with its reason.
- **Tests:** add the script to `ENTRY_POINTS` in `tests/test_logging_wiring.py`
  (a test fails until it is there), with its arguments, default level and
  whether it opens a run log.

In library code:

- Use `logging.getLogger(__name__)`, `%`-style arguments, and `exc_info` (or
  `logger.exception`) inside `except` blocks. Never configure logging there.
- For per-item context, wrap the loop body in `with logsetup.log_context(...)`,
  or decorate the loop's owner with `@logsetup.context_scope` and call
  `logsetup.update_context(...)` inside it. `set_context` is for entry points.
  A thread does not inherit the scoped context: open the scope on the thread.
- A new context key goes into `RESERVED_KEYS` in `logsetup.py`, the design doc's
  key list and the table above.
- Narrative the user reads on stdout goes through `logsetup.say()`; repeating
  warnings through `logsetup.log_once()` or `logsetup.throttled()`.
