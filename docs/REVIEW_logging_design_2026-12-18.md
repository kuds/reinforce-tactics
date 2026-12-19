# Logging design review: one setup for every area — 2026-12-18

Scope: how logging is **set up** across the whole repository, at `7455dae`. That
covers the game engine (`core/`, `game/`), bots and LLM bots, tournaments
(`tournament/`, `scripts/tournament.py`, `docker/tournament/`), the pygame app and
CLI (`app/`, `ui/`, `cli/`, `main.py`), `utils/`, the RL pipeline (`rl/`,
`experiments/`, `cloud/`, `scripts/train/`, `scripts/eval/`, `scripts/cloud/`),
examples, benchmarks, the eight notebooks, the test suite, CI and lint.

The question this review answers: **is logging set up consistently, and can a new
area adopt it without reinventing it?** It is a companion to
[`REVIEW_rl_observability_2026-12-18.md`](REVIEW_rl_observability_2026-12-18.md).
That review asked what an RL run leaves behind for troubleshooting. Its fix F1 (a
shared `configure_logging`) was sketched only from a trainer's point of view. This
document replaces F1 with a repo-wide design, and revises step 1 of that review's
sequencing (§7.4).

How it was done:
- Four reviewers each inventoried one area: entry points, setup, outputs, process
  model, needs and constraints. A second reviewer checked every inventory item
  against the code and added what was missed (Appendix B has the counts).
- Three designers each proposed a complete design from a different starting point:
  minimal standard library, structured/observability-first, and config-first with
  per-area profiles.
- Three judges scored the designs, one per lens: correctness against the code and
  Python 3.11–3.13 behaviour (checked by running snippets), operator troubleshooting
  (walking six concrete incidents), and maintainer cost.
- One synthesizer merged the winner with the best ideas from the others. A
  throwaway prototype of the module was built and tested on 3.11, 3.12 and 3.13.
- A hostile critic checked the merged design against the code and against every
  inventoried need. Its blocker and majors are folded into this document (§9).
- The headline claims and the cited `file:line` references were then re-checked by
  hand.

---

## TL;DR

**Was a holistic review needed? Yes.** Logging is set up ad hoc in seven places, and
most entry points do not set it up at all:

- **Seven ad-hoc `basicConfig` calls.** Four run at import time
  (`train_self_play.py:74`, `train_alphazero.py:39`, `scripts/tournament.py:43`,
  `docker/tournament/run_tournament.py:45`). One runs in `vertex_train.py:229`, with
  a hard-coded `[vertex_train]` label. Two are in notebooks (`balance_analysis`,
  `llm_bot_tournament`). The five scripts use three distinct formats, and none
  carries any run, seed, game or worker identity.
- **Most entry points configure nothing.** This includes the main trainer
  (`train_bootstrap.py`), `run_seeds.py`, `train_feudal_rl.py`, every
  `scripts/eval/*` script, `cli/main.py` (the game itself) and the examples. In
  each, library `INFO` is dropped and `WARNING` prints bare through Python's
  fallback handler.
- **Ad-hoc level overrides:** `benchmarks/ppo_advanced_bridge/reproduce.py:268`
  sets the package to `ERROR`. `tests/test_search_clone_core.py:21` sets it to
  `WARNING` at import, which leaks into the whole test session.
- **Worker processes are never configured.** The self-play workers get a config
  only by accident: the import-time `basicConfig` reaches them through the
  forkserver's `__main__` preload.
- **Nothing persists.** There is no `FileHandler`, warnings capture or crash hook
  anywhere in the repo. 208 `print()` calls in 22 library files and 72 f-string
  log calls make the output inconsistent.

The good news: logger *naming* is already right. Every module logger in the package
uses `getLogger(__name__)`. The one exception, `core/serialization.py:41`, is
deliberate. What is missing is one place that does the setup, with a slot for
each area's own context.

**The design (§3) is one standard-library-only module, `reinforcetactics/logsetup.py`.**
It is the only code that adds handlers, sets levels or installs hooks:

- Every entry point calls `configure_logging()` first, then `add_log_file()` once
  it knows where its run, tournament or session directory is.
- One UTC text format carries pid and context, such as
  `run=… seed=… stage=… rank=…` or `tournament=… game=… turn=…`.
- Context has two tiers: process-wide, set by entry points, and scoped, set by
  library loops so it cannot go stale.
- Workers get their config from a small picklable spec, so it works under fork,
  forkserver and spawn.
- Warnings and uncaught exceptions are captured by chaining hooks that do not break
  pytest or IPython.
- When pytest or Jupyter already own the console, the console handler steps aside.
- Third-party noise is capped and API keys are redacted.
- Lint rules plus an AST test make the conventions stick.

**Extending it to a new area takes about four lines (§4).**

**Revised step 1 (§7).**
- *PR 1a* adds the module, its tests and the lint ratchets, and changes no
  behaviour.
- *PR 1b* wires every entry point and worker site, without changing any message
  text.
- The operator-facing items move to step 2: the Vertex console tee, the
  `faulthandler` file and the eval-pool timeout.

---

## 1. Current state by area

| Area | Setup today | Problems |
|---|---|---|
| Main RL trainers: `train_bootstrap.py`, `run_seeds.py`, `train_feudal_rl.py` | None. The narrative goes through `print` (31, 36 and 35 calls). `run_seeds` redirects each child's stdout to `<run>/logs/train.<UTC>.log`. | Library `INFO` is dropped. `WARNING` prints bare, with no time, logger or run. There is no file when run without `run_seeds`. Warnings never reach a file. |
| Other trainers: `train_self_play.py`, `train_alphazero.py` | Import-time `basicConfig` (`:74`, `:39`) | Console only. The self-play run dir exists but gets no log. AlphaZero has no per-run directory: it writes into a shared `checkpoint_dir`. |
| RL worker processes: `SubprocVecEnv` at `rl/masking.py:502`, `rl/self_play.py:1769` and `train_feudal_rl.py:178`; eval pool at `rl/evaluation.py:1633` | None. These use the forkserver start method (SB3's default; the eval pool can also use spawn, `:1625`), which preloads `__main__` but not `main()`-time state. | Worker records have no rank or pid, and their tracebacks reach no run file. A dead eval worker hangs the bare `recv()` at `evaluation.py:1646` (prior review F5). |
| RL library (`rl/**`) | `getLogger(__name__)`; prints in `bootstrap` 29, `imitation` 9, `viz` 9, `callbacks` 6 | No stage or attempt context. Narrative prints never reach a file. Two `LOG014` sites. |
| Vertex (`scripts/cloud/`) | `basicConfig` in `main()` (`vertex_train.py:229`). The child `Popen` at `:283` inherits stdout. | The child's console exists only in Cloud Logging. The exit code (`:330`) is logged after the final sync (`:324`), so it never reaches the uploaded logs. `./logs` from every seed of a group syncs under one GCS prefix (`storage.py:28`, `seed_runs.py:1340-1342`). |
| Tournaments | Import-time `basicConfig` in `scripts/tournament.py:43` and `docker/tournament/run_tournament.py:45`. Games run on a `ThreadPoolExecutor` (`runner.py:223-224`). | No per-game context: the game id appears only inside f-strings (`runner.py:241`). Logs are not saved with the results, which are uploaded only on success (`run_tournament.py:383`). `TournamentRunner` is constructed outside `try` (`scripts/tournament.py:159`, `run_tournament.py:363`). 67 f-string log calls. |
| LLM bots (`game/llm_bot.py`) | The SDKs are imported lazily (`:1933`, `:2031`) | No redaction. Prompt and response text is not level-gated consistently. SDK and HTTP-client DEBUG output can include request bodies. |
| Eval scripts (`scripts/eval/*`, `scripts/eval_agent.py`) | None. `bot_ladder.py:905` uses `ProcessPoolExecutor` with the platform default start method. | Pool children inherit whatever the parent had and have no rank. |
| GUI app and CLI (`app/`, `ui/`, `cli/`, `main.py`) | None. `cli/main.py` calls `get_settings()`/`ensure_directories()` (`:34-38`) before `parse_args()` (`:97`). | Diagnostics are mixed into the terminal via `print` (`app/game_loop` 46, `cli/commands` 34, `app/input_handler` 18, …). There is no session log a player could attach to a bug report. `Done` is printed unconditionally (`:114`). |
| Utils (`utils/`) | None; prints in `file_io` 18, `settings` 7 | I/O errors are reported by `print` without a traceback. |
| Benchmarks | `reproduce.py:268` sets the package logger to `ERROR` | An ad-hoc level, with no flag and no file. |
| Notebooks (8) | `basicConfig` in 2. `llm_bot_tournament` also sets logger levels (DEBUG, CRITICAL) in later cells. | `INFO` is invisible in the other 6. `basicConfig` is a no-op if the kernel already has a root handler. Re-running cells has no defined behaviour. |
| Tests | `conftest.py` has no logging handling. 12 test files use `caplog`. | The import-time level in `test_search_clone_core.py:21` leaks across the session. Nothing stops library code from configuring logging. |
| Warnings | `warnings.warn` for config mistakes (`IgnoredConfigFieldWarning`, raised from `train_bootstrap.py:651`) and the feudal `RuntimeWarning`. | Warnings never reach a log file. |

---

## 2. Key decisions

| Question | Decision | Why | Rejected |
|---|---|---|---|
| Where does the helper live? | `reinforcetactics/logsetup.py`: package root, standard library only, imports nothing from `reinforcetactics` or third parties | The game, app, tournaments, notebooks and worker processes all need it. It must import before torch or SB3, and worker specs must unpickle without heavy modules. | `experiments/provenance.py` (prior review §5.4: RL-specific, and the file doesn't exist); structlog or loguru (a new dependency, and pickling across forkserver) |
| Who configures? | Only applications: `scripts/**`, `docker/**`, `benchmarks/**`, `examples/**`, `main.py`, `cli/main.py`, notebooks. Library code only emits. | The standard library-vs-application split. It is enforceable by lint (§5). | — |
| `basicConfig`, `dictConfig` or a config file? | None of them. `logsetup` tags the handlers it owns and drops and re-adds only those, so calls are idempotent. | `basicConfig` is a no-op whenever root already has a handler, which is always true under pytest. `dictConfig` closes existing handlers and disables existing loggers. `force=True` removes pytest's capture handler. | A `RT_LOG_CONFIG` dictConfig file (handler classes are an injection surface; a file under `configs/` would also trip the shipped-config glob tests) |
| Touch the root logger's level? | Never. Levels are set on the `reinforcetactics` tree and on named loggers only. | Notebook users' own loggers and other libraries keep their behaviour. | Forcing root to `WARNING` (silences a notebook user's own `INFO`) |
| What if root already has a handler (pytest, Jupyter, a host app)? | The console handler **steps aside**, so lines aren't duplicated. The file is still attached. `describe()` and `RT_LOG_EXPLAIN=1` show what happened. `force_console=True` adds ours anyway; the foreign handler stays, unredacted. | Duplicate console lines are the commonest logging complaint. Stepping aside keeps `caplog` intact. | Adding our console handler alongside (duplicates); stepping aside silently |
| How are warnings captured? | A **chaining** `warnings.showwarning` hook: it records the warning, then forwards to the previous hook. `logging.captureWarnings` is banned. | `captureWarnings(True)` called inside a `catch_warnings` block is undone when the block exits, and every later `captureWarnings(True)` is then a no-op (checked on 3.11, 3.12, 3.13). pytest wraps every test in such a block. The chained hook keeps `pytest.warns` and `catch_warnings(record=True)` working. | `captureWarnings` (both other designs); toggling it off and on inside a recorder, which steals warnings from active recorders and would break `tests/test_config_consumption.py:365-369` and `tests/test_entry_point_config_fixes.py:546-569` |
| How are uncaught exceptions handled? | Chain `sys.excepthook` and `threading.excepthook`. The first writes a file-only `CRITICAL` record (`INFO` for `KeyboardInterrupt`); the second an `ERROR` record, and none for `SystemExit`, which Python ignores in a thread. Then each calls the previous hook. `faulthandler.enable()` unless already enabled. | Exactly one traceback on stderr plus a record in the file. IPython's hook is preserved, and `notebook()` installs no exception hooks (only the chaining warnings hook). | Replacing the hook (loses IPython's); also logging the traceback to the console (doubles it) |
| Which formats? | One UTC text format, the same for console and file, with `[pid=… k=v …]`. JSON lines are opt-in (`RT_LOG_FORMAT=json`). No colours and no `RichHandler`. | One greppable format everywhere, with the pid to tell workers apart. Cloud Logging's handling of JSON on Vertex stderr is unverified (§11). | Local-time console with UTC files; an automatic JSON switch on GCP; `RichHandler` (misbehaves under `rich.live` and when output is captured) |
| How are files laid out? | One file per process, `<dir>/<name>.<UTC>[.<run>-s<seed>].p<pid>.log`; workers never open files. | Matches the runbook glob `train.*.log` (`docs/validation_run.md:162`). Per-pid files avoid shared `O_APPEND`, which is unsafe on GCS FUSE and NFS. Restarts never clobber earlier files. | One shared file per run |
| When is the file attached? | After argument validation, `--check-only` and the run lock (`train_bootstrap.py:697-699`). Records emitted earlier are buffered and flushed into the file (§3.1). | A check-only run or a lock failure must not create files in someone else's run dir, but config warnings must still land in the run log. | Attaching at configure time |
| Which context mechanism? | Two tiers. A **process tier** (`set_context`), set by entry points and seen by every thread. A **scoped tier** (`log_context`, `update_context`, `@context_scope`) backed by a `ContextVar`, used by library loops. | A library loop like `run_curriculum` would otherwise leave a stale `stage`/`attempt` behind in a long-lived notebook kernel. | Letting the library set process context; per-module `LoggerAdapter`s (don't reach other modules' loggers) |
| How do workers get their config? | A picklable spec passed through the env-fn wrapper or the executor `initargs`, with an origin-pid check. | Forkserver preloads only `__main__`, and env vars set after the forkserver starts are stale. The pid check makes in-process pools a no-op. Under forkserver, `parent_process()` is the forkserver, not the origin. Python 3.14 makes forkserver the Linux default for every pool, so this matters beyond SB3. | Environment variables; a `parent_process()` check; `sitecustomize` |
| How do child interpreters get context? | `child_env()` returns `RT_LOG_LEVEL`, `RT_LOG_CONTEXT` (JSON) and `RT_LOG_CAPTURED` for the caller to merge into the child's environment. | `run_seeds` and `vertex_train` start fresh interpreters. The JSON survives the `yaml_squote` quoting in `submit_vertex_job.sh`. | Appending CLI flags to the child's command (every trainer parser would need them) |
| What can the user set? | `--log-level SPEC` > `RT_LOG_LEVEL` > the entry point's default. Never in training YAML or tournament JSON. | Logging is an operator concern. It must not change config digests or `--strict` validation. | A `logging:` section in the training YAML |
| What happens to `print()`? | Product output stays `print`. Library narrative uses `say()` (§3.7). Diagnostics use a logger. Lint plus a per-file count ratchet stop new library prints now; each file's existing count may only go down (§5). | Stops new debt at once without a big-bang conversion that would break tests asserting on stdout. | Converting all prints in step 1; enabling the rule only after converting |
| Should logs become the structured event bus? | No. The JSONL/JSON artifacts stay the system of record; logs share their context keys so the two can be joined (§3.10). | Metrics readers need versioned schemas, and log lines don't have them. | Emitting metrics as log records |
| A `NullHandler` on `reinforcetactics`? | No. | With no handlers configured, `logging.lastResort` still shows WARNING and above to someone who imports the package from an ad-hoc script. A `NullHandler` would hide them. | The usual library `NullHandler` idiom |

---

## 3. The module: `reinforcetactics/logsetup.py`

### 3.1 Public API

| Function | Behaviour | Called from |
|---|---|---|
| `configure_logging(level=None, *, default="INFO", console_level=None, force_console=False, hooks=True, log_file=True)` | Idempotent. Checks every argument before it changes anything. Applies the level spec to the `reinforcetactics` tree and named loggers, resetting levels a previous call applied. Caps the noisy third-party loggers (§3.8). Reads `RT_LOG_CONTEXT` into the process context and registers the value of every `*_API_KEY` env var as a secret. Adds a stderr console handler unless root already has a foreign handler. Installs the chaining warnings hook; with `hooks=True`, also the chained excepthooks and `faulthandler`. Attaches a bounded in-memory buffer so records emitted before `add_log_file()` are not lost. The buffer stays until `add_log_file()` runs, so a process that never opens a file (eval and report scripts) passes `log_file=False`. A malformed log call is reported the way `logging` reports one (`--- Logging error ---`) and never raises into the caller. A context value that cannot be formatted is written as `<unprintable>`, in text and JSON alike. | First line of every application `main()` after `parse_args()`. `cli/main.py` calls it twice: once before `get_settings()` (`:34`) so settings warnings are formatted, then again after `parse_args()` (`:97`) with `--log-level`. |
| `add_log_file(log_dir, name) -> Path \| None` | Opens a file handler **eagerly** inside `try` (see §9 for why) at `<log_dir>/<name>.<UTC>[.<run>-s<seed>].p<pid>.log`. If the context from a parent (`RT_LOG_CONTEXT`) has `run`/`seed`, they form the bracketed tag, so files from different seeds sharing a directory never collide. Flushes the early-record buffer into it, then takes the buffer's place on root, so a record another thread sends meanwhile lands exactly once, after the buffered ones. Replaces any earlier owned file. It never raises on I/O errors: on `OSError` it logs one `WARNING` and returns `None`. A `name` that is not a plain stem (`[A-Za-z0-9_.-]+`) is a `ValueError`, a programming mistake. Returns `None` when `RT_LOG_FILES=0`. With `RT_LOG_CAPTURED=1` it writes `events.<UTC>[.<run>-s<seed>].p<pid>.jsonl` instead (§3.2). | Entry points, after validation and locking |
| `notebook(level=None, *, force_console=False, export_env=False) -> dict` | `configure_logging(hooks=False, log_file=False)`, leaving IPython's excepthooks alone and keeping no early buffer (a kernel has no run log until step 3). Prints a one-line notice when it steps aside for a kernel handler. Returns `describe()`. | The first code cell after a notebook's setup/install cell |
| `set_context(**fields)` | Process-wide fields; `None` deletes one. The dict is swapped copy-on-write, so formatters on other threads never see it mid-update. | Entry points only (and `RunContext`, §7) |
| `log_context(**fields)` (context manager) | Pushes scoped fields and restores them on exit. A new thread does not inherit them unless the caller uses `contextvars.copy_context().run`. | `runner._execute_game` (`runner.py:299`), the GUI game session |
| `update_context(**fields)` | Updates the innermost open scope. Outside a scope it is a no-op that logs once; it never raises from an observability call. | `run_curriculum` stage loop (`bootstrap.py:1981`) and attempt bump (`:2137`); per-turn updates in the tournament runner (`:403`) |
| `@context_scope` | Runs the function in a copied context with a scope open, so updates are discarded on return. | `bootstrap.run_curriculum` (`:1764`), `TournamentRunner.run` |
| `current_context() -> dict` | Process tier merged with the scoped tier | `worker_spec`, `child_env`, `RunContext` |
| `child_env(*, captured=False, **fields) -> dict[str, str]` | `RT_LOG_CONTEXT` (JSON of `current_context()` plus fields), `RT_LOG_LEVEL` if set, `RT_LOG_CAPTURED=1` if the child's stdout already goes to a file | `run_seeds` call site, `vertex_train` child env (`:255`), the Vertex job env |
| `worker_spec(**fields) -> dict` | Picklable snapshot: levels, console level, format, context (less `attempt`, unless `fields` names it), origin pid | `wrap_worker_fns`, executor `initargs` |
| `worker_init(spec=None, *, rank=None, kind="worker")` | No-op in the origin process (in-process `DummyVecEnv` or a local pool). Otherwise it does five things. It names the process `<kind>-<rank>:<stage>`. It drops inherited owned handlers, so file descriptors are never shared after `fork`. It applies the levels, format and context plus `rank`; under `fork` it also drops the forking thread's scoped context, so the context is the spec's whatever the start method. It adds a stderr console (workers never open files), unless root has a foreign handler inherited through `fork`, in which case it steps aside as `configure_logging` does. It registers the `*_API_KEY` env values as secrets, installs the warnings hook and `faulthandler`, then logs `worker started`. A fork made while another thread was inside `logsetup` cannot deadlock it: the module lock is re-created in the child. | `_WorkerFn.__call__`; `ProcessPoolExecutor(initializer=…)` |
| `wrap_worker_fns(fns, *, kind="env", **fields) -> list` | Wraps each env fn in a picklable callable that runs `worker_init` and then the fn. SB3's worker calls the env fn inside the child (`subproc_vec_env.py:29`, SB3 2.9.2), and so does `_pool_worker`, so config runs before the env is built. | `masking.py:502`, `self_play.py:1769`, `train_feudal_rl.py:178`, and inside `_ProcessEvalPool.__init__` |
| `script_logger(__file__) -> Logger` | `getLogger("reinforcetactics.scripts.<stem>")`. It uses the stem, not the path, because `docker/tournament/Dockerfile` copies `run_tournament.py` to `/app/`. | Module level of every script |
| `add_log_level_argument(parser)` | Adds `--log-level SPEC` with standard help | Every argparse entry point, once per subparser |
| `say(text, *, file=None, logger=None)` | `print(text)` unchanged, plus a file-only `INFO` record. The record is handed straight to the owned file handler (or the early buffer), bypassing the logger hierarchy, so no foreign handler sees it and it never doubles on a console. It is written when `reinforcetactics.console` (or `logger`) is enabled for `INFO`, so a `WARNING` default leaves it out of the file. | Library narrative that users read on stdout (`rl/bootstrap.py`, `rl/callbacks.py`, `rl/imitation.py`, `rl/saved_policy.py`) |
| `log_once(logger, level, key, msg, *args)`, `throttled(logger, interval_s)` | Once-per-process and time-throttled emission; the throttled line after a quiet spell says how many were suppressed, whatever the message's `%` and args. Generalizes `_RateLimitedWarning` (`gym_env.py:505`). | Per-step and per-turn warnings in `rl/**`, `game/**` |
| `signal_note(msg)` | Async-signal-safe `os.write(2, …)` | Signal handlers (§3.6) |
| `register_secret(value)`, `redact(text)` | Owned handlers redact registered values and key-shaped patterns (§3.8). Values shorter than 8 characters are ignored. A registered value belongs to its process: fork workers inherit it, but spawn and forkserver workers register only `*_API_KEY` env values. | `configure_logging`, LLM key resolution, the UI API-keys menu |
| `current_log_file()`, `describe()`, `reset()` | The current file path (to print it for users); a dict with `levels`, `level_source`, `root_handlers`, `stepped_aside`, `console_redacted` (true only when our console is on root and no foreign handler is), `file`, `context`, `warnings_hook` and `excepthook`; and a reset for tests that restores hooks and only the levels `logsetup` itself set, removes owned handlers, clears context and the `log_once` cache | Entry points; `RT_LOG_EXPLAIN`; `tests/conftest.py` |

### 3.2 Formats and files

Text (console and file are identical):

```
%(asctime)s.%(msecs)03dZ %(levelname)s %(name)s [pid=N k=v …]: %(message)s
2026-12-18T10:00:00.123Z INFO reinforcetactics.rl.bootstrap [pid=812 run=r1 seed=3 stage=s2 attempt=1]: stage complete
```

- **Text records:** timestamps are UTC. Tracebacks are appended, ANSI escapes are
  stripped and registered secrets are redacted.
- **JSON lines** (`RT_LOG_FORMAT=json`, and the `RT_LOG_CAPTURED` file): `ts`,
  `severity`, `logger`, `message`, the context keys and `exc`. They are a transport
  for log platforms, not a versioned schema.

Where files go:

| Entry point | Log file |
|---|---|
| `train_bootstrap` | `<run>/logs/train.<UTC>[.<run>-s<seed>].p<pid>.log` (still matches the runbook's `train.*.log`). The tag appears only when a parent passed `run`/`seed`; it is reduced to `[A-Za-z0-9_.-]` and at most 80 characters. |
| `run_seeds` children | Their stdout already goes to `<run>/logs/train.<UTC>.log` (`seed_runs.py:1102-1104`). The child gets `RT_LOG_CAPTURED=1`, so `logsetup` writes `<run>/logs/events.<UTC>.<run>-s<seed>.p<pid>.jsonl` rather than a second text copy. |
| `train_self_play` | `<log_dir>/<name>_<ts>/logs/` |
| `train_feudal_rl` | its run dir `/logs/` |
| `train_alphazero` | `<checkpoint_dir>/logs/` until it gets a per-run directory (§8) |
| Tournaments | `<output_dir>/logs/tournament.<UTC>.p<pid>.log`, uploaded with the results in `finally` (area step) |
| `vertex_train` | `./logs/vertex_train.<UTC>.<run>-s<seed>.p<pid>.log`. The run and seed come from `RT_LOG_CONTEXT`, because every seed of a group syncs `./logs` to the same GCS prefix and the wrapper is always PID 1 in its container. |
| `cli play` | `play.<UTC>.p<pid>.log` under the data directory `ensure_directories()` creates |

### 3.3 Levels and knobs

- **Precedence:** `--log-level SPEC` > `RT_LOG_LEVEL` > the entry point's default.
  The SPEC that wins replaces the default one: the default's per-logger entries
  are dropped, and only its bare level still applies when the winner names no
  bare level. A bad `--log-level` is an argparse error; a bad `RT_LOG_LEVEL` is
  ignored with a `WARNING`, and the default applies.
- **SPEC:** `LEVEL` or `LEVEL,logger=LEVEL,…`. A bare `LEVEL` applies to
  `reinforcetactics`. `root=` is rejected, because root is never touched.
- **Defaults:**

  | Entry point | Default |
  |---|---|
  | Trainers, `run_seeds`, `vertex_train`, tournaments, notebooks | `INFO` |
  | Report and eval scripts | `WARNING` |
  | `cli play` | Console `WARNING`, file `INFO` |
  | `reproduce.py` | `ERROR` (replaces `:268`) |

- **Env vars:**

  | Variable | Effect |
  |---|---|
  | `RT_LOG_LEVEL` | Level spec, below `--log-level` in precedence |
  | `RT_LOG_FORMAT=json` | JSON console lines |
  | `RT_LOG_FILES=0` | No log files (tests, ad-hoc use) |
  | `RT_LOG_EXPLAIN=1` | Prints `describe()` |
  | `RT_LOG_CONTEXT`, `RT_LOG_CAPTURED` | Set only by parent processes |

- **Plumbing for the env vars:**
  - Add `RT_LOG_LEVEL` and `RT_LOG_CONTEXT` to the fixed env list in
    `submit_vertex_job.sh:149-165` and to `seed_runs.vertex_submission`
    (`:1366-1377`).
  - Add `RT_LOG_LEVEL` and `RT_LOG_FORMAT` to `docker/tournament/docker-compose.yml`
    and `.env.example`.
- **Existing `--quiet` flags** keep their meaning: they gate prints, not logging.

Level policy:

| Level | Use for | Examples |
|---|---|---|
| `DEBUG` | Per-step and per-turn detail; LLM prompts and responses; UI and game-state breadcrumbs. Off by default. | env truncation detail; `llm_bot` model text |
| `INFO` | Lifecycle | stage start/end, checkpoint saved, game finished, `worker started`, GCS sync progress, `say()` narrative (file-only) |
| `WARNING` | Degraded but continuing | `Final GCS sync failed`, the rate-limited truncation warning, file logging disabled, an SDK logger set to DEBUG |
| `ERROR` | An operation failed and the run continues. Always with `exc_info` inside `except`. | a game error in the tournament runner; an uncaught exception in a thread |
| `CRITICAL` | The process is about to die. Only the `sys.excepthook` chain uses it. | — |

Config-time user mistakes stay on `warnings.warn`, which the hook records.

### 3.4 Context

Reserved keys, rendered in this order: `pid` (always), `run`, `seed`, `job`,
`stage`, `stage_index`, `attempt`, `rank`, `proc` (only outside the main process),
`thread` (only outside the main thread), `tournament`, `session`, `game`, `turn`,
`player`, `bot`.

`run` means the run directory's name, `Path(output_dir).name`, everywhere. Today
`train_bootstrap` uses a fresh timestamp (`:686`) even when `run_seeds` passed the
run dir, so parent and child would disagree. A child prefers `RT_LOG_CONTEXT["run"]`
when present.

Propagation:

| Boundary | How context crosses it |
|---|---|
| Threads | The process tier is automatic. The scoped tier is not: `ThreadPoolExecutor.submit` does not copy `contextvars` (checked on 3.11–3.13). Open the scope on the worker thread, as `_execute_game` does, or submit through `copy_context().run`. |
| Worker processes | The spec is snapshot when the pool is built. `stage` is correct because bootstrap rebuilds its vec envs per stage. `attempt` is excluded because workers outlive attempts. `rank` is added by the wrapper. Under `fork` the worker drops the scope it inherited from the forking thread. |
| Child interpreters | `RT_LOG_CONTEXT` via `child_env()` |

### 3.5 Processes and child interpreters

| Site | Start method | How config arrives |
|---|---|---|
| `SubprocVecEnv` at `masking.py:502`, `self_play.py:1769`, `train_feudal_rl.py:178` | forkserver (SB3 default) | `env_fns = logsetup.wrap_worker_fns(env_fns, kind="env", stage=…)`. A no-op with `DummyVecEnv`. |
| Eval pool, `evaluation.py:1633` | forkserver or spawn (`:1625`) | Wrap inside `_ProcessEvalPool.__init__`, next to the `Process` call, because tests build `_ProcessEvalPool` directly and would bypass a wrap in `EvalEnvPool` |
| `bot_ladder.py:905` `ProcessPoolExecutor` | Platform default: fork on Linux through 3.13, forkserver from 3.14 | `initializer=logsetup.worker_init, initargs=(logsetup.worker_spec(),)`. Works under either; `worker_init` drops inherited owned handlers after `fork`. |
| Tournament `ThreadPoolExecutor`, `runner.py:223-224` | threads | Process tier automatic; `_execute_game` opens `log_context(game=…)` on the pool thread |
| `run_seeds` children | new interpreter | Merge `child_env(captured=True, run=…, seed=…)` at the call site. `build_child_env` stays as is, because `tests/test_seed_runs.py:362-371` asserts its exact output. |
| Vertex child, `vertex_train.py:283` | new interpreter | Merge `child_env()` into the env built at `:255` |
| Vertex job container | `submit_vertex_job.sh` | `RT_LOG_LEVEL`, and `RT_LOG_CONTEXT` carrying `run` (the group's run-directory name), `seed` and `job`. Only `run` and `seed` feed the file-name tag (§3.2), so the group must travel as `run`, not as a `group` key. `JOB_NAME` itself never reaches the container env, and whether Vertex sets `CLOUD_ML_JOB_ID` is unverified. |

Worker death stays the parent's job. SB3 raises `EOFError` in the parent when a
worker dies. In step 2 the parent logs the dead worker's rank, pid and exit code,
and the eval pool gets the F5 `poll(timeout)`.

### 3.6 Warnings, uncaught exceptions and signals

- **Warnings.** The chaining `showwarning` hook writes a record, then forwards to
  the previous hook. The console therefore shows each warning once (via the
  previous hook), and filters (`-W`, `filterwarnings`) are respected. In the main
  process the record is file-only, handed straight to the owned file as `say()`'s
  is. In workers, which have no file, the record goes to the
  console with context and the chained plain-text print is suppressed.
- **Exceptions.** Inside `except`, use `logger.exception` or `exc_info=True`,
  never `str(e)` alone. The chained `sys.excepthook` writes one file-only
  `CRITICAL` record (`INFO` for `KeyboardInterrupt`), and `threading.excepthook`
  an `ERROR` record (none for `SystemExit`); the previous hook prints the traceback
  once. `faulthandler.enable()`
  writes to stderr from step 1; the file and `SIGUSR1` dump come in step 2.
- **Signals.** A handler only sets a flag; the main loop logs. Calling
  `logger.*` or `print` inside a signal handler can deadlock on the handler lock
  or a reentrant stdout. Two handlers do this today: `alphazero_trainer.py:494`
  (`logger.info`) and `train_feudal_rl.py:515` (`print`). Where a handler must say
  something immediately, it uses `signal_note()`.

### 3.7 `print()`, `say()` or a logger

| Kind of output | Channel | Examples |
|---|---|---|
| Product output: what the user asked the program to show | `print`, unchanged | CLI results and tables (`tests/test_public_training_cli.py:36-38` asserts them on stdout), tournament tables, notebook cells, a script's final summary |
| Library narrative that users read on the console | `logsetup.say()`: the same print, plus a file-only record, so it also lands in the run log | `rl/bootstrap.py`'s stage banners |
| Diagnostics | a logger | everything else |

### 3.8 Third-party loggers and secrets

**Third-party caps.** These loggers are capped at `WARNING`, but only if they are
still at `NOTSET`: `httpx`, `httpcore`, `urllib3`, `PIL`, `matplotlib`, `google`,
`google_genai`, `openai`, `anthropic`, `imageio` and `asyncio`. Root stays at
`WARNING`, so the caps only matter when a host lowers root, for example a notebook
`basicConfig(level=INFO)` or pytest's `--log-level`. An explicit setting, including
the SDKs' own `OPENAI_LOG`/`ANTHROPIC_LOG` env vars, is respected, but `logsetup`
logs one `WARNING` when `httpx`, `httpcore`, `openai`, `anthropic` or
`google_genai` is at `DEBUG`: through the SPEC, a direct `setLevel` made before
`configure_logging`, or `OPENAI_LOG`/`ANTHROPIC_LOG=debug` (the SDKs read those when
imported, which `llm_bot` does lazily, after configure). Adding a noisy dependency
means adding its name to the list, with a one-line reason.

**stable-baselines3.** SB3's `Logger` is not standard logging; it prints to stdout.
That output is persisted by the `run_seeds` redirect and, on Vertex, by the F2 tee.
Bridging its key-value metrics into records is a follow-up (§8).

**Secrets.**
- Owned handlers redact values registered with `register_secret` (every
  `*_API_KEY` env var, at configure time and again in each worker, plus keys
  resolved by `llm_bot` and the UI menu). A registered value belongs to its
  process. Fork workers inherit it; spawn and forkserver workers redact only
  `*_API_KEY` env values and key-shaped tokens, so a worker that resolves or
  receives a key calls `register_secret` itself. Secrets are never pickled into
  the worker spec.
- They also redact key-shaped tokens: `sk-…`/`sk-ant-…`/`sk-proj-…` with a left
  boundary and a minimum length, `AIza…`, and `Bearer <token>`. The left boundary
  matters: without it, names like `no-mask-ablation_…` and `risk-adjusted_…` get
  mangled.
- Model prompts and responses are logged at `DEBUG` only.
- Clipboard and map-editor content is never logged.
- Redaction applies only to owned handlers. A foreign handler's output is not
  redacted, whether our console steps aside for it or `force_console=True` adds
  ours beside it. `describe()` reports `console_redacted: false` in both cases,
  and `docs/logging.md` will say so.

### 3.9 Notebooks, tests and the pygame app

**Notebooks.**
- `logsetup.notebook("INFO")` goes in the first code cell *after* the setup cell.
  Several notebooks clone or `pip install` the repo in their first cell, so
  importing the package there fails on a fresh Colab or Kaggle runtime.
  `kaggle_environments_smoke_test.ipynb` never imports the package and is exempt.
- The two `basicConfig` calls go.
- `llm_bot_tournament`'s `setLevel` cells become a SPEC, for example
  `notebook("INFO,reinforcetactics.game.llm_bot=DEBUG")`.
- `export_env` defaults to `False`. Tests exec notebook cells inside the pytest
  process, so exporting `RT_LOG_LEVEL` would leak into the rest of the session.

**Tests.**
- An autouse fixture in `tests/conftest.py` snapshots and restores every
  `RT_LOG_*` variable and the SDKs' `OPENAI_LOG`/`ANTHROPIC_LOG`, sets
  `RT_LOG_FILES=0` (inherited by subprocess tests), and
  calls `logsetup.reset()` after each test. It then fails that test if an owned
  hook or handler, context, a registered secret, a `log_once` key or an open scope
  survived, so a leak is reported where it happens.
- Under pytest, root holds pytest's capture handler, so the console steps aside and
  `caplog` sees every logger record. `say()` narrative, warnings and crash records
  are file-only and never reach it; use `capsys` or the file for those.
- `test_search_clone_core.py:21` moves into a fixture.

**The pygame app.**
- Console `WARNING`, file `INFO` under the data directory, so a player has a log to
  attach to a bug report. There is no in-game log viewer.
- An on-screen crash message is a follow-up (§8).

### 3.10 Logs are not the event bus

The JSONL and JSON artifacts stay the system of record:
- `eval_results.jsonl`;
- self-play `eval/outcomes.jsonl`;
- tournament results and replays;
- the prior review's F3 `sessions.jsonl` and crash records.

Log records carry the same context keys, so a log line can be joined to the
artifact rows from the same run, seed, stage or game. JSON log lines exist only as
a transport. They are not versioned, and nothing should compute metrics from them.

---

## 4. Extending it to a new area

A new application entry point (a script, CLI subcommand, docker job or benchmark)
follows these steps:

```python
log = logsetup.script_logger(__file__)  # in the package: logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(...)
    logsetup.add_log_level_argument(parser)  # per subparser for subcommand CLIs
    args = parser.parse_args()
    logsetup.configure_logging(args.log_level, default="INFO")  # or "WARNING" for reports
    ...  # validate, --check-only, take locks
    path = logsetup.add_log_file(run_dir / "logs", "<name>")
    logsetup.set_context(run=run_dir.name, seed=args.seed)
```

Then, depending on what the entry point does:
- **Process pools:** `env_fns = logsetup.wrap_worker_fns(env_fns, kind="<kind>")`, or
  `initializer=logsetup.worker_init, initargs=(logsetup.worker_spec(),)`.
- **Child interpreters:** `env.update(logsetup.child_env(captured=<stdout goes to a
  file?>, **fields))`. On Vertex, also add any new `RT_*` variable to
  `submit_vertex_job.sh`.
- **No configure call:** if the entry point genuinely can't call
  `configure_logging` (for example an asset script that never imports the package),
  add it to the AST test's allowlist with a reason.

A new library area or loop follows these rules:
- Use `logging.getLogger(__name__)`, `%`-style arguments, and `exc_info` in
  `except` blocks.
- For per-item context, wrap the loop body in `log_context(...)`, or decorate the
  loop's owner with `@logsetup.context_scope` and call `update_context(...)`. Never
  call `set_context` from library code.
- A new context key goes into the reserved-key list (§3.4) and `docs/logging.md`.
- Narrative the user reads goes through `say()`; repeating warnings go through
  `log_once` or `throttled`.

---

## 5. Enforcement

Lint (the repo pins ruff 0.17.7, where all four rule families are stable):

| Rule | Policy | Today |
|---|---|---|
| `LOG` (flake8-logging) | Enable | 2 `LOG014` hits (`rl/bootstrap.py`, `rl/callbacks.py`): fix or `noqa` |
| `G` (logging-format) | Enable | 72 `G004` (f-string), 4 `G201`, 2 `G003`. Fix the `G201`, the `G003` and the 5 `G004` in `core/game_state` now. The other 67 `G004` are tournament code: 3 go with the `G201` rewrites and 64 go on a shrink-only list. |
| `T20` (print) | Enable for `reinforcetactics/**`; ignore `scripts/`, `examples/`, `benchmarks/`, `docker/`, `tests/`, notebooks and the root `main.py` (written `./main.py`: a bare `main.py` would also match `cli/main.py`) | 208 prints in 22 library files go on a shrink-only list with per-file counts |
| `TID251` (banned API) | Ban `logging.basicConfig`, `logging.captureWarnings`, `logging.config.dictConfig`, `logging.config.fileConfig`, `logging.NullHandler` and `logging.FileHandler` everywhere except `logsetup.py` | Flags all 7 `basicConfig` sites, notebook cells included. Each carries a line-level `noqa` until PR 1b, and so do the two deliberate `captureWarnings` calls in `tests/test_logsetup.py`. Rule 8 counts the banned uses themselves, so nothing else banned can slip into those files short of dynamic access. |

The counts above were reproduced with ruff before PR 1a (`fe4d17d`). After it, `G004` is 64 and `G201` and `G003` are 0.

`tests/test_logging_conventions.py` (AST, and ruff for rule 8). As built in PR 1b,
rules 1 and 3 to 6 are stricter than listed here; see §12.
1. Every `__main__`-guarded file under `scripts/`, `examples/`, `docker/`,
   `benchmarks/`, plus `main.py` and `reinforcetactics/cli/`, calls
   `logsetup.configure_logging` in `main()`, or is allowlisted with a reason.
   `tests/` is excluded. The initial allowlist covers `generate_map_previews.py`,
   `generate_unit_gifs.py` and `split_spritesheet.py` (they never import the
   package) and `main.py` (it delegates to `cli/main.py`).
2. Script logger stems are unique, however `script_logger` is imported (star
   imports are rejected, rule 8).
3. Every `SubprocVecEnv(…)`, eval-pool `Process` and `ProcessPoolExecutor(…)` gets
   wrapped env fns or `initializer=worker_init`.
4. No `addHandler`, `removeHandler`, `setLevel` or `logging.disable` in
   `reinforcetactics/` or `scripts/` outside `logsetup.py`.
5. Every notebook that imports the package calls `logsetup.notebook` in the first
   code cell after its setup cell.
6. `set_context` and `add_log_file` appear only in entry points and in
   `experiments/run_context.py` (step 3), however they are imported.
7. No `logger.*` or `print` inside a function registered with `signal.signal`.
   The two handlers named in §3.6 are grandfathered in a shrink-only set until
   step 2 makes them set flags only.
8. The grandfathered debt only shrinks. Per-file counts of library prints
   (`T201`, `T203`), f-string log calls (`G004`) and uses of a banned API (`TID251`)
   are exact: a file may lose violations (and must then lower its count) but never
   gain any, and no other file may have any. The counts come from ruff itself, run
   with `--isolated --ignore-noqa` and the test's own list of banned APIs over every
   file git tracks or would add. So no `noqa` (line or file level), per-file-ignore,
   exclude, `.gitignore` entry or nested config can hide a new one. Star imports of
   `logging`, `logging.config` and `logsetup` are rejected, since ruff sees no banned
   name behind them and rules 2 and 6 resolve only names imported one by one. Two
   gaps are left: ruff flags `from logging import FileHandler` once, at the import,
   so more calls through that name are not counted (a new banned name still needs a
   new import); and no lint sees dynamic access such as `getattr(logging, …)`.
   `ruff check .` must keep reporting every logging rule as well. The test asks
   ruff itself, with the project's configuration, what it would report for a probe
   holding one violation of every `LOG`, `G`, `T20` code and each banned API, placed
   at the path of every file. It must report all of them except where policy or the
   debt lists allow, and `ruff check . --show-files` must list every file. A
   select, ignore, remapped code, per-file-ignore, `include`, exclude, ignore file
   or nested config that drops a rule therefore fails, whatever its spelling, and
   so does a grandfathered ignore left behind once its file is fixed. These tests
   need the pinned ruff: without it they skip locally and fail under CI.

Review checklist for logging changes:
- `%`-style arguments;
- `exc_info` inside `except`;
- `print` vs `say()` vs a logger;
- new context keys documented;
- new pools wrapped;
- new child interpreters given `child_env()`;
- noisy new dependencies added to the cap list.

---

## 6. Process notes per area

| Area | What changes for it |
|---|---|
| RL trainers and `run_seeds` | PR 1b: configure plus `--log-level` (per subparser), `add_log_file` after the lock, `set_context(run, seed)`, and `child_env(captured=True)` at the launch site. Later: prints to `say()` or a logger. |
| RL library and workers | PR 1b: wrap the 5 process sites; `@context_scope` on `run_curriculum` with `update_context` at the stage loop and attempt bump. Step 2: F5 and worker-death logging. |
| Vertex | PR 1b: configure (env-driven, no argparse), rename the `vertex_train` logger to `reinforcetactics.scripts.vertex_train` and update `tests/test_vertex_train_sync.py:93`, and add `child_env` and the submit-list entries. Step 2: the F2 tee, exit-code ordering and Cloud Logging verification. |
| Tournaments and bots | PR 1b: configure plus `add_log_file`, a per-game `log_context`, and turn/player updates. Area step: §7.3. |
| LLM bots | Register keys as secrets where they are resolved, keep model text at `DEBUG`, and verify what the SDK and HTTP loggers emit at `DEBUG` before documenting it |
| Eval scripts | Configure (default `WARNING`), plus the initializer at `bot_ladder.py:905` |
| GUI app and CLI | PR 1b: two-phase configure in `cli/main.py` and a play log file. Area step: triage the 111 prints in `app/` and `cli/commands`. |
| Utils | `file_io` and `settings` prints become logger calls with `exc_info` |
| Benchmarks | `--log-level` per subparser, with default `ERROR` replacing `:268` |
| Notebooks | §3.9 |
| Examples | Wire `llm_bot_demo.py`, `train_with_action_masking.py` and `train_with_bc_warmstart.py`. The last one fixes BC-trainer `INFO` being dropped. |

---

## 7. Migration plan

### 7.1 Step 1: two PRs, both message-neutral

Neither PR changes the text of any log line or print.

**PR 1a: foundation (S).** No entry point changes behaviour.
- `reinforcetactics/logsetup.py`, with the critique's fixes from §9 built in.
- `tests/test_logsetup.py`:
  - unit tests;
  - plain-interpreter subprocess checks: a warning both inside and before a
    recorder, filters respected, forkserver worker context, the fork initializer,
    a crash printing exactly one traceback and writing a `CRITICAL` record;
  - an unopenable log dir not raising into `logger.info`;
  - a foreign root handler seeing each `say()` line and warning exactly once;
  - a pre-file warning reaching the run log;
  - the redaction negative cases.
- `tests/conftest.py`: the autouse fixture; move `test_search_clone_core.py:21`
  into a fixture.
- `pyproject.toml`: `LOG`, `G`, `T20` and `TID251` with their shrink-only lists.
  The 7 existing `basicConfig` sites carry a line-level `noqa` until PR 1b. Fix
  the 4 `G201`, the 2 `G003` and the 5 `G004` in `core/game_state` (three of the
  `G201` rewrites also remove a tournament `G004`, leaving 64).
- `tests/test_logging_conventions.py` with rules 2, 4, the library half of 6, 7
  (the two existing handlers grandfathered until step 2) and 8.

**PR 1b: wiring (M).**
1. Every `main()` calls `configure_logging` with `--log-level`:
   - **RL trainers:** `train_bootstrap`, `run_seeds` (per subparser),
     `train_feudal_rl`, `train_self_play`, `train_alphazero`.
   - **Cloud:** `vertex_train` (env-driven).
   - **Tournaments:** `scripts/tournament`, docker `run_tournament`.
   - **Eval scripts:** `bot_ladder`, `difficulty_report`, `evaluate_checkpoint`,
     `round_robin_report`, `summarize_seeds`, `eval_agent`.
   - **Other scripts:** `build_bc_warmstart`, `ab_feudal_ar`.
   - **Benchmarks:** `reproduce` (per subparser, default `ERROR`).
   - **CLI:** `cli/main` (two-phase).
   - **Examples:** the three examples.

   The 7 `basicConfig` calls, `reproduce.py:268` and the notebook `setLevel` cells
   go.
2. Worker wraps at the 5 process sites.
3. `add_log_file` at each entry point's directory (§3.2).
4. Context points: `run_curriculum`, the tournament runner, `set_context` in entry
   points.
5. `child_env` plumbing: the `run_seeds` launch site, `vertex_train`, the Vertex
   submission env and `submit_vertex_job.sh`, plus `docker-compose.yml` and
   `.env.example`.
6. Rename the `vertex_train` logger and update its test.
7. `logsetup.notebook()` in 7 notebooks.
8. `faulthandler` on stderr through the configure hooks (F4, part 1).
9. `docs/logging.md`: knobs, file locations, context keys, grep and `jq` recipes,
   and the extension recipe.
10. Enable the full AST test.

Risk: medium. Library `INFO` that was silently dropped in `train_bootstrap`,
`run_seeds` and `train_feudal_rl` now reaches the console, and its volume is
unmeasured. If it is too noisy, use a per-logger SPEC in that entry point's
default; a user's `--log-level` or `RT_LOG_LEVEL` replaces that SPEC (§3.3). Worker console lines change format, and the notebook diffs are noisy.

### 7.2 Step 2: operator PR (M)

These items change behaviour and need one Vertex smoke run:
- F2: tee the Vertex child's console to `<run>/logs/console.<UTC>.log`, and set
  `child_env(captured=True)` on the Vertex child.
- F4, part 2: the `faulthandler` file, `SIGUSR1` dumps, `PYTHONFAULTHANDLER` in
  child envs, and a last-activity column in `run_seeds status`.
- F5: the eval-pool `poll(timeout)`, pulled forward from the prior review's step 4.
- Move `vertex_train.py:330` (exit code) above `:324` (final sync).
- Signal handlers set flags only.
- The prior review's `exc_info` fixes (boot-6, infra-11) and the
  `unreadable_run_status` regression fix.
- The parent logs worker death with rank, pid and exit code.
- Run `gcloud logging read` on the smoke job to see how Cloud Logging assigns
  severity to stderr lines and whether it parses JSON lines. Check whether
  `CLOUD_ML_JOB_ID` is set. Only then consider JSON as the Vertex default.

### 7.3 Later steps

| Step | Contents |
|---|---|
| Step 3: `RunContext` (the prior review's step 2) | F3 `sessions.jsonl`, crash records and F6 end-of-run records. Lives in `reinforcetactics/experiments/run_context.py` and calls `add_log_file`, `set_context` and `current_log_file`; the AST test allowlists it. |
| Steps 4–8 | The prior review's steps 3–7, unchanged except that they use the `logsetup` context keys and F5 is already done |
| Tournament and bots | Convert the 64 grandfathered `G004` sites. Add a per-tournament `session` id and a stable game key (round, matchup index, seat): today `game_id` starts at 0 at schedule time (`schedule.py:172`), is renumbered on resume, and is absent from replay `game_info`. Write both into the log context and the replays. Move `TournamentRunner` construction inside `try`, and upload `logs/` in `finally`. LLM request ids and latency go into records. |
| App, GUI and CLI print triage (M–L) | Product output stays `print`; diagnostics go to a logger; narrative goes to `say()`. Shrink the `T20` list. Tests assert CLI stdout, so this needs care. |
| Library print ratchet (the prior review's step 8, revised) | `rl/bootstrap` 29, `rl/imitation` 9, `rl/viz` 9, `rl/callbacks` 6, `rl/saved_policy` 1, and `utils/file_io` 18, `settings` 7, … become `say()` or logger calls. Each PR removes its files from the `T20` list. |

### 7.4 How this changes the RL observability review

| Prior item | Now |
|---|---|
| F1 `configure_logging(run_dir, *, name, level)` | Replaced and generalized. Configuring and attaching a file are now two calls, so the file can attach after validation and locking. It lives in `reinforcetactics/logsetup.py`, not `experiments/`. The format adds pid, UTC milliseconds and context. File names gain `.p<pid>` (the glob still matches). `captureWarnings` is replaced by the chaining hook. `configure_worker_logging()` becomes `wrap_worker_fns`/`worker_init` with a picklable spec. The run/seed/stage filter becomes the two-tier context. |
| F2 Vertex console tee | Unchanged; step 2 |
| F3, F6 session and end-of-run records | Unchanged; step 3, built on `logsetup` |
| F4 hang diagnosis | Split: `faulthandler` on stderr in step 1, the rest in step 2 |
| F5 eval-pool timeout | Pulled forward to step 2 |
| Prior step 1 (F1, F2, F4, `exc_info`, `unreadable_run_status`) | New step 1 (F1 for every area, as PR 1a and PR 1b) plus step 2 |
| Prior step 8 (convert prints, then enable `T20`) | `T20` is enabled in PR 1a with a shrink-only list; the conversion happens per area |

---

## 8. Known gaps, tracked as follow-ups

These are real needs that the design leaves out of steps 1–2 on purpose.

- **RL:**
  - Map the verbosity level onto SB3's `verbose` and progress-bar settings.
  - Add a periodic heartbeat line for non-TTY and cloud stdout.
  - Bridge SB3's key-value metrics into records or JSONL with the same context.
  - Give AlphaZero a per-run directory.
  - Make the run-analysis readers report malformed or missing files instead of
    skipping them.
  - Check whether torch loggers with `propagate=False` bypass the handlers.
- **Notebooks:** training runs started inside a kernel get no log file until
  `RunContext` (step 3) attaches one.
- **Tournament:**
  - Dedupe the three failure-reporting sites (runner, `run_tournament`'s `except`,
    upload).
  - Write a per-game JSONL with LLM token and cost fields.
  - Log why a bot or model was skipped during discovery.
  - Handle `SIGTERM` in the PID-1 tournament container so partial results and logs
    flush.
  - Stop Ctrl+C from wasting in-flight rounds.
  - Log iteration-cap draws distinctly.
- **Bots:**
  - `ModelBot` swallows errors without logging.
  - AlphaZero MCTS game clones pollute `DEBUG` output and game context.
- **App:**
  - Show a crash message on screen.
  - Add `DEBUG` breadcrumbs for UI and game-state transitions.
  - Define a stderr and exit-code contract for `cli/` (the unconditional `Done` at
    `cli/main.py:114`).
  - Rotate or cap the play logs.
- **Docs:** `docs/vertex_training.md` and `docs/ROADMAP.md` describe today's logging
  behaviour and need updating when PR 1b lands.

---

## 9. What the critique changed

The final critic found the merged design sound but its first PR not mergeable as
written. Every item below is already folded into §§3–7.

| Severity | Problem | Fix applied |
|---|---|---|
| Blocker | `add_log_file` opened the file lazily (`delay=True`). If the file can't be opened, Python 3.11 and 3.12 raise the error **into whatever code made the logging call**; 3.13 prints a logging error per record instead. The training image is 3.12 (`Dockerfile:1-3`). Confirmed by hand on 3.11.18, 3.12.3 and 3.13.18. | Open eagerly inside `try`; on failure, warn once and return `None`. Add a test. |
| Major | Under a foreign root handler, `say()` lines, warning records and crash records were emitted twice, because the file-only marker was honoured only by the owned console | File-only records are handed straight to the owned file handler, bypassing the logger hierarchy |
| Major | Calling `notebook()` in cell 1 breaks fresh Colab/Kaggle runs, where cell 1 installs the repo. Exporting `RT_LOG_LEVEL` leaked into the pytest session. | First cell after setup; Kaggle smoke test exempt; `export_env=False`; conftest restores `RT_LOG_*` |
| Major | 10 entry points were neither wired nor allowlisted, so PR 1b would fail its own AST rule; test files with `__main__` guards were not excluded | Wire the 9 that import the package; allowlist the 3 asset scripts that don't (a hand check found `generate_map_previews.py` doesn't import it either); scope the rule away from `tests/` |
| Major | `vertex_train` runs as PID 1 in every seed's container, and every seed in a group syncs `./logs` to one GCS prefix, so `<name>.<UTC>.p1.log` files could overwrite each other and carry no seed. The `JOB_NAME` fallback can't work, because `JOB_NAME` never reaches the container. | Run and seed go into the file name via `RT_LOG_CONTEXT`, which is added to the submit env; `CLOUD_ML_JOB_ID` is best-effort until verified |
| Major | Config-validation warnings fire before the run file is attached (`train_bootstrap.py:651` vs `:697-699`), so the run log missed them | A bounded in-memory buffer is flushed into the file on attach |
| Minor | Workers marked warnings file-only but have no file; worker format ignored `RT_LOG_FORMAT` | Workers send warning records to the console with context; the spec carries format and console level |
| Minor | The `sk-` redaction pattern had no left boundary | Boundary plus minimum length, with negative tests |
| Minor | Tournament logs could not be joined to results: no stable game key, and the design cited a resume glob as a writer | `session` id and a stable game key (§7.3) |
| Minor | `run=` differed between `run_seeds` and the child | `run` is the run dir's name everywhere |
| Minor | Extending `build_child_env` breaks an exact-equality test | Merge `child_env()` at the call site |
| Minor | The rules contradicted each other (RunContext vs "library never sets context"; notebook `setLevel`; the eval-pool wrap site) | Rules 4–6 rescoped; wrap inside `_ProcessEvalPool.__init__` |
| Minor | `update_context` raised outside a scope; two-phase configure kept stale per-logger levels; `reset()` undid `caplog` levels and kept the `log_once` cache; the context dict was mutated in place across threads; SPEC allowed `root=` | No-op plus `log_once`; reset applied levels on reconfigure; `reset()` restores only its own levels and clears the cache; copy-on-write; `root=` rejected |
| Minor | Logging and printing inside signal handlers was not addressed | Flag-only handlers, `signal_note()`, and AST rule 7 |
| Minor | Wrong citations: the alias logger is `core/serialization.py:41` and is deliberate; the stage loop is at `bootstrap.py:1981` | Corrected; the alias is a documented exception |

### 9.1 What the PR 1a review changed

PR 1a's code was reviewed through four lenses (module correctness, conformance to
this document, tests and tooling, and the message-neutral edits). An adversarial
verifier re-ran every reproduction. All 28 findings held, some with a corrected
severity; none was refuted. All are fixed in PR 1a, each change of behaviour
with a test, and the sections above describe the result.

| Severity | Problem | Fix |
|---|---|---|
| Major | A malformed log call (`%d` given `None`, an argument whose `__str__` raises) raised into the caller while the early buffer was attached, and so did a context value that cannot be formatted. Processes that never open a file kept the buffer for their whole run. | The buffer reports a bad log call the way `logging` does; a context value that cannot be formatted is written as `<unprintable>`. `configure_logging(log_file=False)` skips the buffer; `notebook()` uses it. |
| Major | The ratchet could be bypassed: a glob or another spelling of a rule code (`T201`, `TID`, `ALL`) in the per-file-ignores, `extend-ignore`, or a known entry left behind after its file was fixed. It was also per file, so new prints in a grandfathered file passed. | Exact per-file counts taken from the code; the ruff config itself is checked (§5, rule 8). |
| Minor | `add_log_file` raised "deque mutated during iteration" and lost buffered records when another thread logged while the buffer drained. | Drain under the buffer's lock, then put the file in the buffer's slot on root. A concurrent record lands once, after the buffered ones. |
| Minor | A fork made while another thread held the module lock deadlocked the worker in `worker_init`. | The lock is re-created in the child (`os.register_at_fork`). |
| Minor | A fork worker kept the forking thread's `log_context`; a spawn or forkserver worker redacted no `*_API_KEY` values; `worker_spec` kept a stale `attempt`. | `worker_init` clears the scoped context and registers env secrets; `worker_spec` drops `attempt` unless named. |
| Minor | `threading.excepthook` wrote a false `ERROR` traceback for `sys.exit()` in a thread. | `SystemExit` is passed straight to the previous hook. |
| Minor | `throttled()` broke a message with a literal `%` and no args, or mapping args, once it appended the suppressed count. | The suffix is added after formatting, lazily. |
| Minor | An invalid `console_level` raised after levels and handlers had already changed. | Every argument is checked first. |
| Minor | Only four named `*_API_KEY` variables were registered; the SDK-at-`DEBUG` warning missed levels set directly or by `OPENAI_LOG`/`ANTHROPIC_LOG`; `describe()` did not say that a foreign console is unredacted. | Every `*_API_KEY`; the warning covers all three sources, once; `describe()["console_redacted"]`. |
| Minor | `TID251` was waived for all of `tests/**`; `"main.py"` also matched `cli/main.py`; rule 4 skipped `scripts/`; rule 6 missed `from … import set_context`. | Line-level `noqa` on the deliberate calls; `./main.py`; both rules widened. |
| Minor | The hook-restore test passed whenever an earlier test had leaked the hook, and ten promised behaviours had no test that failed when they regressed (console idempotence, `hooks=False`, `faulthandler`, UTC, ANSI, JSON `exc`, worker format, a swapped `sys.stderr`, the thread and `KeyboardInterrupt` hooks). | Absolute hook checks in the test and in the conftest teardown; a test for each. |
| Minor | Scoping `test_search_clone_core`'s level exposed `test_save_roundtrip_core` asserting on records from before its `caplog` block under `--log-level=DEBUG`. | That test clears `caplog` first. |
| Minor | A test assumed the forkserver started inside it; in a full run SB3's `SubprocVecEnv` starts it first, and its children write to that earlier stderr. | The scenario runs in a fresh interpreter. |
| Doc | The SPEC replacement rule, the file-name tag, `add_log_file`'s `ValueError`, the file-only mechanism, the thread hook's level, `group` vs `run` in the Vertex context, worker step-aside, short secrets and the bad-`RT_LOG_LEVEL` fallback were wrong or missing here. | Corrected in §§2–7. |

### 9.2 What the second review pass changed

A second adversarial pass checked the fixes through four lenses: whether the 28
findings were closed, regressions, whether the tests fail when a fix is
reverted, and whether this document matches the code. 24 of the 28 were fully
closed and 4 partly. The pass raised 28 findings, most about the ratchet, the
tests and this document. A verifier reproduced every one (seven with a
correction to the finding or its fix) and refuted none. All are fixed in PR 1a.

| Severity | Problem | Fix |
|---|---|---|
| Minor | The ratchet counted forms narrower than ruff's: not `pprint`, `builtins.print`, `logger.log(level, f"…")`, `msg=f"…"` or receivers such as `log_`, and no notebooks for `G004`. For `TID251` it counted `noqa` comments, not uses, so a file-level `noqa`, a second call on a `noqa`'d line, an `exclude`, `extend`, `.gitignore` entry, nested `pyproject.toml` or new top-level directory let new debt in. | The counts come from ruff with `--isolated --ignore-noqa` over every file git tracks or would add (§5, rule 8). |
| Minor | The config check missed per-file-ignores of `LOG` codes and of `G` codes other than `G004`, two of the six banned APIs, and `exclude`, `extend` or a nested `pyproject.toml`. Rule 2 missed `from … import script_logger`. | All checked. |
| Minor | `add_log_file` swapped the file into root's handler list without `logging`'s lock. A handler removed on another thread at that moment made it raise `IndexError`, overwrite a foreign handler, or (3.13) leave the file off root. | The swap runs under `logging`'s lock on a fresh copy of the list. |
| Minor | With JSON output, a context value that cannot be formatted (or a dict with non-string keys, or a cycle) dropped every record while it stayed in context. | JSON falls back to the text rendering of each context value. |
| Minor | `describe()["console_redacted"]` was true under `force_console=True` while the foreign handler beside ours printed secrets in clear. | True only when our console is on root and no foreign handler is. The notebook notice says what `force_console=True` does. |
| Minor | Fixes no test guarded: the drain race (caught only by chance on 3.11 and 3.12), the worker's `log_once` cache and scope reset, `reset()` closing an abandoned scope or clearing secrets, the `None`-stderr guards, `ANTHROPIC_LOG`, short secrets, worker step-aside. | A deterministic test for each. The conftest teardown also checks secrets, the `log_once` cache and open scopes. |
| Doc | Secrets registered in the parent read as if they reached every worker; `caplog` "saw every record"; `notebook()` "installed no hooks"; the SDK warning named no loggers; `describe()`'s keys, the `G004` and print counts, the rules §7.1 lists, a cross-reference and "nine" behaviours were wrong. | Corrected. |

A third, smaller pass (code, ratchet, doc) checked these fixes and raised 14
findings. A verifier confirmed 13 and found the last (a directory symlink that
makes script code importable as library code) to be deliberate circumvention, on
a par with `out = print`, so nothing changes for it. The 13 are fixed:

| Severity | Problem | Fix |
|---|---|---|
| Major | The nested-config check passed bare file names to `git ls-files`, which match only at the root, so it never found a nested config. | Replaced by asking ruff what `ruff check .` reports in every file (§5, rule 8). |
| Minor | The config check missed remapped codes (`PGH002` for `G010`, `I25` for `TID25`), the `T` alias, a `select` narrowed to one code per family, `include`, `.ignore` files and tracked files listed in `.gitignore`. Narrowing a `T20` ignore to `T201` failed it. | The same ruff-resolved check, and `ruff check . --show-files` against every file. |
| Minor | Star imports of `logging` or `logsetup` hid banned calls from ruff and from rules 2 and 6. | Rejected. |
| Minor | A file ruff cannot parse crashed the count tests with `KeyError`; `CI=false` counted as CI. | A clear failure naming the file; `CI` is read as a flag. |
| Minor | `console_redacted` stayed true when a host emptied root, where `logging.lastResort` prints in clear. | Computed from root's handlers. |
| Minor | A mapping whose `items()` raises still dropped JSON records. | The JSON fallback catches any error. |
| Minor | Tests depended on `OPENAI_LOG`/`ANTHROPIC_LOG` in the developer's shell. | The conftest fixture and the subprocess helper clear them. |

---

## 10. How the design was chosen

Three designs were drafted independently:
- **A, minimal standard library:** smallest consistent design, imperative setup,
  no new dependencies.
- **B, structured/observability-first:** JSON-lines output and an event schema.
- **C, config-first:** per-area profiles, `dictConfig`, `RichHandler` for
  terminals.

| Design | Correctness judge | Operator judge | Maintainer judge | Mean |
|---|---|---|---|---|
| A, minimal standard library | 8 | 6.5 | 8 | **7.5** |
| B, structured | 6.5 | 7.5 | 6 | 6.7 |
| C, config-first | 4.5 | 6 | 4 | 4.8 |

- **A** became the base. It was the cheapest to adopt and the hardest to get
  wrong.
- **B** had the best troubleshooting story, and the operator judge preferred it.
  Its useful parts were grafted on: the chaining warnings hook, the origin-pid
  worker check, chained excepthooks, `say()` and secret registration.
- **C** was vetoed by the correctness judge. Its `captureWarnings` toggle steals
  warnings from active recorders and breaks two existing tests. Its `dictConfig`
  path also disables loggers created before it runs. Grafted from C: `child_env`
  and `RT_LOG_CONTEXT`, `describe()`/`RT_LOG_EXPLAIN`, and `current_log_file()`.
- **Rejected from B:** forcing root to `WARNING`, a shared `O_APPEND` file, an
  automatic JSON switch on GCP, and a path-based script logger name (it breaks for
  the copied `/app/run_tournament.py`).
- **Rejected from C:** the third-party gate filter (it dropped the user's own
  `INFO`), a `dictConfig` file, a local-time console, and a
  `PYTEST_CURRENT_TEST` detector (it leaks into subprocess tests).

---

## 11. Open questions (unverified)

- How Cloud Logging assigns severity to Vertex stderr lines, and whether it parses
  JSON lines from a custom job (step 2 checks this).
- Whether Vertex sets `CLOUD_ML_JOB_ID` in custom-job containers.
- Whether Colab or Kaggle install a root handler. If so, `notebook()` steps aside
  there and console lines lack context and redaction; the file is still written.
- The exact data directory for `cli play` logs, and how many to keep.
- How much library `INFO` becomes visible in the main trainers after PR 1b.
- Whether `run_seeds` should also write its own launcher log in the sweep
  directory.

---

## 12. PR 1b implementation notes

Where the code PR 1b landed differs from the plan above. Each bullet names the
file and line that hold the truth.

**RL and Vertex**
- `run_curriculum` (`rl/bootstrap.py:1765-1766`) only opens the scope; its loop
  is in `_run_curriculum_body` (`:1851`). The stage update (`:1988`) also clears
  `attempt`, which is set again once the stage's attempt is known (`:2130`) and
  on each stall retry (`:2443`).
- Wrapped workers are named `env-<rank>[:<stage>]` or `eval-<rank>[:<stage>]`,
  without the stage part when the context has none (`logsetup.py:939`). The
  stage comes from the context, not from a `stage=` argument at the wrap sites
  (`rl/masking.py:503`, `rl/self_play.py:1770`, `rl/evaluation.py:1634`,
  `scripts/train/train_feudal_rl.py:188`).
- `bot_ladder.py`'s pool workers get no rank, so they keep multiprocessing's
  process name (`scripts/eval/bot_ladder.py:907`).
- The trainers keep a launcher's `run` and `seed` through
  `logsetup.inherited_context()` (`train_bootstrap.py:709`,
  `train_self_play.py:301`, `train_feudal_rl.py:145`, `train_alphazero.py:328`).
  `current_context()` also holds an earlier `set_context()`, so a second
  `main()` in one interpreter kept the first run's values.
- `train_alphazero.py` sets only `seed` (`:328-329`) and logs to the shared
  `<checkpoint_dir>/logs/` (`:340`). Its logged configuration skips `log_level`
  (`:333`).
- `train_self_play.py`, `train_feudal_rl.py` and `train_alphazero.py` raise
  `IgnoredConfigFieldWarning` inside `parse_args` (`:911`, `:990`, `:258`),
  before `configure_logging` (`:946`, `:1016`, `:327`). It prints on stderr but
  is not in the run log. `train_bootstrap.py` configures first (`:582`, check at
  `:657`), so its buffer keeps the warning.
- `run_seeds.py` writes no launcher log (`scripts/train/run_seeds.py:917`,
  `log_file=False`). This answers the §11 question for now.
- `vertex_submission` puts `job=JOB_NAME` into `RT_LOG_CONTEXT`, and `run` is
  the per-seed run directory's name (`<group>_s<seed>`), not the group
  (`experiments/seed_runs.py:1371`, `:1384`). Local launches pass `run` and
  `seed` the same way (`:1241`).
- `vertex_train.py`'s exit-code line still follows the final sync
  (`scripts/cloud/vertex_train.py:337`, then `:341`), so the uploaded wrapper log
  lacks it until step 2 moves it.

**Tournaments**
- The per-game scope is in `_execute_game` (`tournament/runner.py:305`, scope at
  `:316`), which now wraps `_play_game` (`:319`); the per-turn update is at
  `:417`. The scheduling thread's lines about a game (`Game k/N`, `Result:`,
  `[k/N] A vs B`, `Error in game`) run in their own `log_context(game=...)`
  (`:202`, `:233`), so a `game=` grep finds them.
- `tournament=` is the output directory's name (`scripts/tournament.py:159`,
  `docker/tournament/run_tournament.py:363`), so `results` in Docker.
- Both scripts open the run log only when `TournamentConfig.validate()` finds no
  error (`scripts/tournament.py:158`, `run_tournament.py:362`). An invalid
  config still fails in `TournamentRunner.run()`, with its own message.
- `docker/tournament/run_tournament.py` has argparse, so it takes `--log-level`
  (`:290`, `:295`). Its log, under `results_dir/logs/`, is uploaded with the
  results only on success, inside `try` (`:387`). The `finally` upload is still
  an area step (§7.3).

**CLI, examples and notebooks**
- The CLI's defaults are `LOG_DEFAULTS` (`cli/main.py:31`). It configures before
  the settings load (`:38`) and again after `parse_args()` (`:110`). The play
  log goes to `settings.get_path("logs")` (`:125`): `./logs` under the working
  directory unless `settings.json` sets `paths.logs` (`utils/settings.py:156`).
  This answers the §11 data-directory question; how many to keep stays open
  (§8).
- `examples/llm_bot_demo.py` has no argparse, so it reads `RT_LOG_LEVEL` only
  (`:29`).
- `notebooks/balance_analysis.ipynb` calls `notebook("WARNING")` (code cell at
  index 5), to keep the runner's per-game `INFO` lines out of runs of hundreds
  of games.
- `notebooks/llm_bot_tournament.ipynb` calls
  `notebook("INFO,reinforcetactics.game.llm_bot=DEBUG")` in the cell at index
  10, after the API-key cell (index 8). The advanced tournament's
  `setLevel(logging.CRITICAL)` (cell 34) is dropped, not turned into a SPEC.
- `game/llm_bot.py:1585` logs `Bot reasoning` (model text) at `INFO`, against
  §3.3's level policy. Moving it to `DEBUG` changes output, so it is a follow-up.
- Nothing calls `register_secret()` yet (LLM key resolution, the UI API-keys
  menu), and the GUI game session opens no `log_context`, though §3.1 names
  both.

**`logsetup` and tests**
- Rule 1 maps `main.py` to its module through `ENTRY_POINT_SHIMS`, and accepts a
  configure call in a delegate named in `ENTRY_POINT_DELEGATES`
  (`tests/test_logging_conventions.py:132`, `:134`).
- `logsetup.py` changes made in PR 1b:
  - `context_scope` keeps the wrapped function's signature with `ParamSpec`
    (`:64-65`, `:849`).
  - The bad-`RT_LOG_LEVEL` warning goes through `log_once`, so the CLI's two
    configure calls warn once (`:555`).
  - The `--log-level` help ends in `%(default).0s`, so
    `ArgumentDefaultsHelpFormatter` appends no `(default: None)` (`:1019-1021`).
  - `inherited_context()` returns only what `RT_LOG_CONTEXT` and
    `CLOUD_ML_JOB_ID` supplied (`:874`).
  - `configure_logging(log_file=True)` starts a new run: it closes a file an
    earlier `add_log_file()` opened, drops what `set_context()` added (what the
    parent passed stays) and buffers until the next one (`:532-541`).
    `log_file=False` leaves an open file and the context alone, and the CLI's
    phase-1 buffer survives, since no file exists between its two calls.
- `--log-level` made some argparse abbreviations ambiguous: `--l`, `--lo` and
  `--log` for `--log-dir` (`--l` already was) and for `--log-conversations`;
  `--l` for `--lr` and `--learning-rate`. `docs/logging.md` says to spell them
  in full.
- `tests/test_logging_conventions.py` is stricter than §5 lists; its docstring
  states each rule as built:
  - Rule 1: the configure call is unconditional (a statement of the entry
    function, or of a `try` or `with` at its top) and only argument parsing
    comes before it. Same-file helpers that may run first are in
    `ARGUMENT_HELPERS` (`:139`).
  - Rule 3 also covers `multiprocessing` `Pool(...)` (`:95`), and follows wrapped
    fns through `list()`, a walrus, loops and a same-file helper that returns
    them.
  - Rule 4 scans `examples/`, `benchmarks/`, `docker/`, `main.py` and every
    notebook code cell besides `reinforcetactics/` and `scripts/` (`:89`), and
    also rejects changing a logger's `handlers`, `propagate` or `disabled` in
    place.
  - Rule 5 places the call after the last cell that sets API keys, wherever it
    is, and after a clone or install that comes before the package's first
    import; at the end of that cell is fine too. Every code cell must parse once
    its IPython syntax is set aside.
  - Rule 6's application half allows the setup calls only on the path a
    `__main__` guard runs; `ENTRY_POINT_CALLBACKS` (`:142`) lists any function
    main() hands on instead of calling.
- `config.json` of `train_self_play.py` and `train_feudal_rl.py`, and
  `ab_feudal_ar.py --output`, gain a `log_level` key; no reader breaks on it.

---

## Appendix A — What was checked by hand

- **Standard-library behaviour** on Python 3.11.18, 3.12.3 and 3.13.18:
  - a lazily opened `FileHandler` with an unopenable path raises into the caller on
    3.11 and 3.12 but not on 3.13;
  - `captureWarnings(True)` inside `catch_warnings` is undone on exit, and a later
    call is a no-op;
  - `ThreadPoolExecutor` workers do not see the submitter's `contextvars`.
- **Lint counts** with ruff on this commit: `T20` 208 hits in 22 library files;
  `G004` 72, `G201` 4, `G003` 2; `LOG014` 2.
- **Repository facts:**
  - the notebooks' first cells and which notebooks call `basicConfig`/`setLevel`;
  - that the three asset scripts don't import the package;
  - the `run_seeds` exact-equality test;
  - the Vertex submission env list and group output prefix;
  - `Dockerfile` base image and `ENTRYPOINT`;
  - `run_id` derivation in `train_bootstrap`;
  - the signal handlers in `alphazero_trainer.py` and `train_feudal_rl.py`;
  - the `schedule.py` game id;
  - about 35 other `file:line` references cited above.

## Appendix B — Method

One workflow of 16 agents, with no errors:
- 4 area inventories, each with an adversarial verifier;
- 3 designers;
- 3 judges;
- 1 synthesizer;
- 1 critic.

| Area | Inventory items confirmed | Corrected | Refuted | Unverifiable | Missed items added by verifier | Needs recorded |
|---|---|---|---|---|---|---|
| RL training | 51 | 26 | 1 | 1 | 22 | 16 |
| Tournaments and bots | 46 | 26 | 0 | 4 | 19 | 14 |
| App, CLI, core, utils | 60 | 20 | 0 | 4 | 16 | 12 |
| Cross-cutting (tests, notebooks, CI, lint, deps) | 54 | 18 | 0 | 2 | 17 | 12 |

Where a verifier corrected an inventory item, the designers and judges used the
correction. Judges ran snippets on Python 3.11–3.13 and read the installed source
of SB3 2.9.2, gymnasium, rich and tqdm rather than relying on memory. The
synthesizer built a throwaway prototype of the module (about 440 lines, standard
library only) and tested it on all three versions. That prototype is not committed:
PR 1a would port it, with the §9 fixes applied.
