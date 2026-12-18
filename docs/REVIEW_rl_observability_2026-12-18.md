# RL pipeline review: logging, diagnostics and reporting — 2026-12-18

Scope: `reinforcetactics/rl/`, `reinforcetactics/experiments/`, `reinforcetactics/cloud/`,
`scripts/train/`, `scripts/eval/`, `scripts/cloud/`, `scripts/build_bc_warmstart.py`,
`scripts/ab_feudal_ar.py`, `scripts/eval_agent.py`, `reinforcetactics/tournament/results.py`
and the notebooks that import them, at `77e0a54`.

The question this review answers: **when a run fails, crashes, hangs, slows down or
produces a surprising number, can you find out why from what it left behind?** Runs
are often unattended on Vertex AI or a remote box, so output that is not persisted
next to the run is effectively lost. "Logging" here covers Python `logging`,
`print()`, `warnings`, TensorBoard, and the structured artifacts written into the
run directory. It also asks which reporting code is duplicated and can be merged.

> **Update:** the repo-wide logging design in
> [`REVIEW_logging_design_2026-12-18.md`](REVIEW_logging_design_2026-12-18.md)
> replaces F1 (§2.2) with a module for every area, `reinforcetactics/logsetup.py`.
> It also revises step 1 of the sequencing (§6). Its §7.4 maps each F-item and step
> to its new place.

Reward design, hyperparameters and algorithm choices are out of scope. They are
covered by [`REVIEW_rl_pipeline_2026-07-24.md`](REVIEW_rl_pipeline_2026-07-24.md) and
[`REVIEW_full_2026-09-26.md`](REVIEW_full_2026-09-26.md).

How it was done: six reviewers each covered one subsystem. A second reviewer then
checked every finding against the code and tried to refute it. Of 82 findings, 41
were confirmed as stated, 40 were confirmed with corrections (lines, scope or
severity), and 1 was refuted. The verifiers added 17 gaps the first pass missed.
The 23 consolidation clusters were checked the same way. Where two helpers were
claimed to disagree, both were run on identical inputs to reproduce the
difference. Every `file:line` below is the verified location. Appendix A lists
what was refuted or downgraded.

---

## TL;DR

### Can the logging be expanded to help future troubleshooting? Yes. The biggest gaps are in the plumbing, not in missing log lines.

1. **The main trainer never configures logging.** `scripts/train/train_bootstrap.py`
   has zero references to `logging`. The same is true of `train_feudal_rl.py`,
   `build_bc_warmstart.py`, `run_seeds.py`, the eval CLIs and `cli/main.py`. Python's
   fallback handler then drops every library `logger.info`. Every `WARNING` prints
   as a bare message with no timestamp, level, logger name or process. Nothing in the
   repo installs a `FileHandler`, calls `captureWarnings` or uses `faulthandler`.
2. **Console output reaches the run dir only on local `run_seeds` launches.** On
   Vertex, `vertex_train.py:283` starts the trainer with
   `subprocess.Popen(command, env=child_env)` and no redirection. Tracebacks and
   every `print()` decision therefore exist only in Cloud Logging, which keeps them
   for 30 days. Manual, Docker and notebook runs keep them nowhere. `run_seeds fetch`
   brings back no traceback.
3. **A crash leaves no record of how the session ended.** `run_curriculum` is
   `try/finally` with no `except` (`bootstrap.py:1830-1846`). `run_status.json` is
   written only on completion or stall, by design. In the run dir, a code bug, an
   OOM kill and a preemption therefore look identical. `train_self_play.py` installs
   no SIGTERM handler at all, so a preempted self-play run is killed outright. The
   feudal and AlphaZero trainers write their "final" artifacts from a `finally`
   block, so after a crash the run looks complete.
4. **A hang is invisible.** No `faulthandler` exists anywhere. The eval process pool
   blocks in `recv()` with no timeout (`evaluation.py:1646`). `run_seeds status` shows
   a deadlocked trainer as `running` forever: it has no last-activity age, and its
   steps/h column is blank for slow runs.
5. **Several fallbacks are silent or uncounted.** Examples:
   - Engine action exceptions are logged at DEBUG only (`gym_env.py:1679-1681`).
   - Feudal self-play silently plays RandomBot when a snapshot fails to load.
   - GCS upload failures are not counted, and the job still exits 0.
   - Saved-policy evaluation silently falls back to `max_steps=200`.
   - Reporting readers silently skip torn artifacts.
   - BC demonstrations dropped from the dataset are never counted.

The first PR in §6 (about S–M effort) closes most of items 1–4 for every trainer at
once.

### Can the reporting code be consolidated? Yes. Some of the copies already give different answers.

The reviewers inventoried 300 reporting helpers and grouped the duplicates into 23
clusters. The ones that matter most:

- **Two run-outcome classifiers disagree on the same run dir.** One is
  `seed_runs.classify_run`, which drives `run_seeds status`. The other is
  `run_summary._run_status_kind`, which drives `report.md` and the analysis
  notebook. On top of those, the notebook remaps the outcome, and `train_bootstrap`
  has its own inline copy. Five disagreements were reproduced (CL-01).
- **The two stage-outcome classifiers inside `run_summary.py` disagree for the same
  stage.** For one run, `report.md` says `[cleared, cleared, not_reached]` while the
  notebook CSV says `[stalled, stalled, not_started]` (CL-12).
- **There are three artifact-reader copies with three different error policies.**
  Only the trainer's copy warns. Reports drop malformed rows and treat a torn
  `run_status.json` as "interrupted" without saying so. Commit `fb77d20` removed the
  notebook's `unreadable_run_status` label, which used to flag this (CL-03).
- **The two `train_metrics.csv` parsers handle NaN differently.** A NaN-loss
  divergence shows in the plots but disappears from `report.md`, where
  `value_loss_last` reports the last *finite* value (CL-06).
- **The training-run scaffolding is re-implemented in five trainers.** That covers
  the run dir, metadata, logging setup and end status. Only bootstrap writes
  `run_status.json` or records git, library and hardware versions (CL-02). Merging
  this code is also the fix for TL;DR items 1–3.

---

## 1. What is already in good shape

This review builds on solid ground. The following should be kept and copied
elsewhere, not replaced:

- **Eval rows record everything that drove the gate.** Each row in
  `eval_results.jsonl` is appended before the gate decision is committed. It carries
  the gate statistic, criterion, value and pass flag, plus confirmation, screening,
  seeds, attempt, per-seat win rates, policy health and timings
  (`callbacks.py:706-714, 783-797`).
- **Best-effort writes are not silent in bootstrap.** `_MetadataFailures`
  (`bootstrap.py:605-640`) logs each failure with its traceback, counts it, carries
  the count across resumes and reports it in `run_status.json`.
- **Stall reporting is precise.** `stall_verdict` words the failure in the gate's
  own terms. A stall exits with code 3, distinct from 1 (failure) and 143 (SIGTERM).
- **Each stage `config.json` carries provenance:** git commit and dirty flag (with an
  `RT_GIT_COMMIT` fallback in the image), library versions, hardware,
  engine-constant hashes and the map sha256 (`utils/run_config.py:238-286`).
- **Resume-critical files are written atomically,** and resume refuses to mix runs
  that have materially different configs.
- **Local `run_seeds` launches persist the child's output.** It goes to
  `<run>/logs/train.<UTC>.log`, including worker processes, and each session is
  recorded in `seed_group.json` (`seed_runs.py:1102-1118, 1258-1268`).
- **Eval pool workers ship their traceback to the parent** instead of hanging
  (`evaluation.py:1600-1602`). bot_ladder isolates per-game crashes and exits 1.
- **The env and eval data are rich:** engine-derived end reasons, detailed
  `episode_stats`, policy-health diagnostics from the same forward pass, and
  reproducible seeded evaluation.
- **`checkpoint_eval.evaluate_checkpoint` is the model report to copy.** It records
  checkpoint and config sha256, git, seed-overlap guards and per-seat Wilson
  intervals, and `run_summary` can read it.
- **`run_summary` records where each number came from** (`rows_source`,
  `ci_method`, `steps_exact`). It also has `collect_flags`, which lists what to
  look at.
- **AlphaZero logs a clear per-phase INFO line** each iteration. It seeds every game
  deterministically and writes checkpoints atomically.

---

## 2. The foundation: logging setup, persisted console, session records

These items are not specific to one subsystem. Fix them first: every other
recommendation in §3 assumes its log lines actually land somewhere.

### 2.1 How each entry point configures logging today

| Entry point | Logging config | Library INFO | WARNING format | Where output persists |
|---|---|---|---|---|
| `scripts/train/train_bootstrap.py` | none | dropped | bare (lastResort) | local `run_seeds`: `<run>/logs/train.*.log`; Vertex: Cloud Logging only; direct or notebook: nowhere |
| `scripts/train/train_feudal_rl.py` | none (35 `print()`) | dropped | bare | console / Cloud Logging |
| `scripts/train/train_self_play.py:74` | `basicConfig(INFO)` **at import time** | emitted | formatted | console only |
| `scripts/train/train_alphazero.py:39` | `basicConfig(INFO)` at import time | emitted | formatted | console only |
| `scripts/cloud/vertex_train.py:229` | `basicConfig` in `main()`, with a hard-coded `[vertex_train]` label | wrapper process only; the training child is a separate, unconfigured interpreter | formatted | Cloud Logging only |
| `scripts/train/run_seeds.py`, `scripts/eval/*.py`, `eval_agent.py`, `build_bc_warmstart.py`, `ab_feudal_ar.py`, `cli/main.py` | none | dropped | bare | console |
| `benchmarks/ppo_advanced_bridge/reproduce.py:268` | sets the `reinforcetactics` logger to ERROR | dropped | **also dropped** | none |
| SubprocVecEnv and eval-pool workers | never run the parent's `main()` | dropped | bare, no rank or pid | inherited stderr |

Three formats are in use, and none of them carries run, seed or stage context.

Two subtleties for whoever implements the fix:

- **`train_self_play.py` currently relies on its import-time `basicConfig`.**
  SubprocVecEnv's default forkserver start method preloads `__main__`, so that
  import-time call is the only thing that configures logging in the self-play
  workers. Moving it into `main()` without adding a worker hook would silence the
  workers.
- **A logging `FileHandler` alone does not capture enough.** It catches neither the
  ~35 `print()` calls in `bootstrap.py`/`callbacks.py` nor uncaught tracebacks. The
  console must also be persisted at the file-descriptor level.

### 2.2 Recommended fixes

| # | Fix | Closes |
|---|---|---|
| F1 | **`configure_logging(run_dir=None, *, name, level=None)`**, called from every entry point's `main()` and never at import. It sets the level from `--log-level`, else `RT_LOG_LEVEL`, else INFO. It uses the format `%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s`, plus a run/seed/stage filter. It adds a `FileHandler` at `<run>/logs/<name>.<UTC>.log`, calls `logging.captureWarnings(True)`, and is idempotent. An idempotent `configure_worker_logging()` is also called from each env factory and from `_pool_worker`. | boot-2, infra-1, infra-12, sp-1, az-1, eval-11 |
| F2 | **Persist the console on Vertex.** `vertex_train.py` starts the child with `stdout=PIPE, stderr=STDOUT`. A pump thread writes each line to stdout and to `<run>/logs/console.<UTC>.<CLOUD_ML_JOB_ID>.log`. This works at the fd level, so worker processes are captured too, and the existing syncs plus `run_seeds fetch` then carry the file. | infra-2 |
| F3 | **Session records.** Append `session_start` and `session_end` entries to `<run>/sessions.jsonl`. Reuse the run_seeds session schema (`seed_runs.py:1258-1267`) rather than inventing a second one, and add `argv`, the requested vs actual device (`str(model.device)`), torch threads, CPU affinity, `CUDA_VISIBLE_DEVICES` and `CLOUD_ML_JOB_ID`. In `train_bootstrap._main`, put an `except BaseException` before the `finally` that records `exit_code`, `exception_type`, the message, the last ~40 traceback lines, `stage`, `attempt` and `num_timesteps`. It then flushes the metadata failures, saves `latest.zip` best-effort and re-raises. `run_status.json` keeps its semantics, so `run_summary` and `classify_run` can now report `crashed` as distinct from `interrupted`. | boot-1, infra-3, infra-4 |
| F4 | **Hang diagnosis.** Call `faulthandler.enable(file=<run>/logs/faulthandler.<UTC>.log)` and `faulthandler.register(SIGUSR1, all_threads=True)` in every trainer, so `kill -USR1 <pid>` dumps every thread's stack into the run dir. Set `PYTHONFAULTHANDLER=1` in `build_child_env` and in vertex_train's `child_env`. Add a **last-activity** column to `run_seeds status`: now minus the later of the manifest's `updated_at` and the newest eval row's `wall_time`. Flag a seed when that age exceeds ~3× the median eval interval. | infra-8, rep-14 |
| F5 | **Give the eval pool a timeout.** In `_ProcessEvalPool._call`, replace the bare `recv()` with a `poll(timeout)` loop. Every N seconds it logs a WARNING with the worker, pid, `is_alive`, `exitcode` and the in-flight `(index, seed, seat, step)`. If the worker has died, it raises at once with the worker id and exit code. | eval-3, eval-7 |
| F6 | **The same end-of-run records for every trainer.** Self-play gets a SIGTERM handler (mirroring feudal's `_request_stop`) and a `run_status.json`. Feudal writes `config.json` at start, atomically and via `build_run_config`. Feudal and AlphaZero record `status` (`completed`, `stopped_by_signal` or `error`) in their final payloads, and must not overwrite `final_model.pt` after a non-finite update. | sp-5, sp-8, sp-15, az-7, sp-9 |

F1–F3 are naturally one helper: a `RunContext` (§5.3) that every trainer enters.
That gives each trainer the same `logs/`, `sessions.jsonl`, `run_status.json` and
`config.json`, while each keeps its own layout for everything else.

---

## 3. Logging and diagnostic gaps by subsystem

Priorities after verification: **P1** means fix with or right after §2. **P2** is
worth doing when you touch the code. IDs are stable, so you can cite them in commits.

### 3.1 Bootstrap curriculum (`rl/bootstrap.py`, `rl/callbacks.py`, `train_bootstrap.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| boot-4 | P1 | The final sanity eval of `final_model.zip` is `print()`-only, and its result list is discarded. The "below the stage threshold" warning never reaches the run dir, and its seed (`cfg.seed+9999`) is never checked against the gate seeds. | `train_bootstrap.py:461-465`; `bootstrap.py:3114-3185` | Build it on `checkpoint_eval.score_checkpoint` and write `<run>/evals/sanity_eval.json`, which `run_summary` already ingests (CL-13). Log a WARNING below the threshold. |
| boot-5 | P1 | `--build-bc` persists no BC hyperparameters and no BC sanity eval. `--skip-plots` also skips the BC JSON diagnostics, and the JSON's `bc_config` is `{}`. | `train_bootstrap.py:365-383, 728-739` | Pass `charts_dir` and `bc_config` (epochs, lr, batch, seed, scenarios, requested and resolved `end_turn_weight`, `n_end`/`n_non_end`). Always write the JSON half and gate only the PNGs. Copy `bc_config` into `warm_start_info`. |
| boot-6 | P2 | Each post-run step (plots, sanity eval, videos, game stats) prints only `str(exc)`, so a `KeyError` prints just `'gate_win_rate'`. All the charts share one `try`, so the first failure hides the rest. `_snapshot_stage_checkpoints` is unguarded: ENOSPC exits 1 after `run_status.json` already says completed, and Vertex then marks the job FAILED. | `train_bootstrap.py:765-785`; `bootstrap.py:2972-2979, 3021-3025` | `logger.exception` per step, one `try` per chart, and a `postprocess_status.json` mapping each step to `ok`, `skipped:<why>` or `error`. |
| boot-3 | P2 | Resume deletes the eval rows and `train_metrics.csv` rows written after the restored checkpoint, and records neither the rollback nor the restored checkpoint. With the shipped config this is bounded by `checkpoint_freq` (≤3 train rows, ≤1 eval row). | `bootstrap.py:1475-1491, 2102-2103, 2133-2134`; `callbacks.py:208-235` | Append the dropped rows to `*.discarded.*`, have `truncate_after` return the count, and record the resume plan in the F3 session entry. |
| boot-7 | P2 | `train_metrics.csv` has no training-side outcomes (win rate, end reasons, invalid actions). When `eval_opponent != opponent`, training-opponent results are invisible. | `callbacks.py:182-190, 239-260` | Add an `agent_won` flag to terminal `info`, then use `Monitor(..., info_keywords=("end_reason", "agent_won"))` at `masking.py:404` so the values land in `ep_info_buffer` with no per-step cost. |
| boot-12 | P2 | `train_metrics.csv` has no wall clock and no rollout/update timing, so throughput and hangs must be inferred from sparse eval rows. | `callbacks.py:182-190` | Add `wall_time`, `rollout_seconds` (minus in-rollout eval time) and `update_seconds`. |
| boot-15 | P2 | **Prerequisite for boot-7 and boot-12:** the CSV header is rewritten only on a mid-stage resume. Adding a column and resuming between stages appends wider rows under the old header, and `viz.load_train_metrics_csv` then raises `TypeError`. | `callbacks.py:182-190, 208-235, 282-293` | On the first append of a session, compare the header and rewrite if it differs. Always append new columns at the end. |
| boot-16 | P2 | A failed `resolved_config.yaml` write is one `print`, and the run then trains for hours but cannot be resumed. `save_config` is not atomic. | `train_bootstrap.py:242-257, 713`; `config.py:1764-1776` | Write it atomically and fail before training starts if it cannot be written. |
| boot-9 | P2 | The handoff checkpoint (`best_model.zip` vs `stage_final.zip`) and the stall verdict text are not stored as fields. | `bootstrap.py:2415-2425, 2647-2653` | Add `stage_summary["handoff"] = {checkpoint, timesteps}` and `verdict` to the `curriculum_stalled` run_status (CL-05). |
| boot-10 | P2 | `LEGACY_RECORD_OVERRIDES` are applied with no trace. The ignored-config-fields list is raised as a warning before the run dir exists, so it is never persisted. | `bootstrap.py:1119-1131`; `config.py:2121-2143` | Store both lists in the session entry or `resolved_config`. |
| boot-11 | P2 | `metadata_write_failure_log` keeps only a description, with no error, time or session, so ENOSPC, gcsfuse EIO and a permission error look the same. | `bootstrap.py:626-630` | Record `{what, error: "Type: msg", at, session}`. `record()` already runs inside the `except`. |

### 3.2 Env and evaluation (`rl/gym_env.py`, `rl/evaluation.py`, `rl/saved_policy.py`, `rl/masking.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| eval-5 | P1 | **Bug:** stall-trace files are named by the in-call episode index, and the screen and rest blocks of a progressive eval share one `trace_dir`. The rest block overwrites the screen block's traces, and the merged row lists the surviving path twice. This hits only configs with `screen_episodes > 0` (`bootstrap_phase_b.yaml`). | `evaluation.py:613-614`; `callbacks.py:668, 692`; `evaluation.py:1220` | Add a block tag or index offset to the name, open with mode `"x"`, and add `block` to the trace `_header`. |
| eval-2 | P1 | Action-execution `ValueError`/`KeyError`/`IndexError` are logged at DEBUG, which no entry point enables, and become ordinary invalid actions. One counter lumps together flat-index misses, engine refusals and exceptions, and index `-1` disappears from `action_counts`. For the canonical flat_discrete config, any nonzero count is a bug. | `gym_env.py:1679-1687, 2003`; `evaluation.py:262-265, 556-558` | Split `episode_stats` into `invalid_flat_index`, `invalid_engine_rejected`, `action_exceptions` and `invalid_by_type`. Log exceptions at rate-limited WARNING with `exc_info` and the action dict, and re-raise if `apply_action` already mutated the board. |
| eval-3 | P1 | Eval worker exceptions carry no episode seed, seat or index. An OOM-killed worker gives a bare `EOFError` with no worker id or exit code. The seat-restore `finally` then sends to the dead worker and **replaces the real error with `BrokenPipeError`**. This is the canonical path (`n_eval_envs: 8`, subprocess). | `evaluation.py:1600-1602, 1646-1648, 1884-1889` | Call `exc.add_note(...)` with every in-flight `(worker, index, seed, seat, step)`. Catch `EOFError`/`BrokenPipeError` in `_call` and report the worker id and `exitcode`. Restore seats best-effort, one `try` per worker. |
| eval-6 | P1 | The opponent that actually played each episode is never recorded. For the 9 `opponent: mixed` stages in `bootstrap.yaml`, an eval row cannot separate win rate against the easy bot from win rate against the hard bot. | `gym_env.py:1163-1261, 2371-2377`; `bot.py:1247-1248` | Add `episode_stats["opponent"]` and `opponent_variant` (MixedBot's inner bot), and a `by_opponent` breakdown in `_aggregate` built from `_outcome_summary`. |
| eval-8 | P1 | Saved-policy evaluation silently rewrites the env setup: it drops unknown keys, swaps in a scripted opponent, and with no recorded config falls back to `make_maskable_env` defaults (`max_steps=200` against 4700 in training). The result records none of this. | `saved_policy.py:193-196, 215-227, 280-298` | Return a `settings_report` with source, effective kwargs, dropped keys and substitutions. Log a WARNING when the source is missing or anything was dropped. |
| eval-17 | P1 | A crash inside `env.step` or an opponent's `take_turn` on a SubprocVecEnv worker carries no game context. The parent sees a bare `EOFError`, and the game history is lost. | `gym_env.py:1682-1684, 1810, 2404` | Wrap `step` and the reset opening turn: `add_note` with the map, seat, opponent, turn, step, action dict and stored reset seed, plus a best-effort replay dump. Then re-raise. |
| eval-1 | P2 | A self-play opponent-factory failure leaves an empty seat, and the warning has no traceback. Forced opponent `end_turn()` calls (the BaseBot contract guard) are never counted. | `gym_env.py:1811-1815, 2386-2390, 2405-2406` | Add `exc_info` and context, plus `forced_opponent_end_turns` and `opponent_missing` counters summed in `_aggregate`. |
| eval-4 | P2 | Eval results have no per-episode seeds or end reasons, and whether masks reached the policy is never returned. | `evaluation.py:645-658, 905-910, 1374, 1790` | Add `seeds` and `episode_end_reasons` lists and a `masks_used` field. Most other metadata is already on the callback row. |
| eval-9 | P2 | Turn ends forced by `max_actions_per_turn` (60 in the canonical config), and the time spent in the opponent's turn, are never counted. Both matter when debugging the "never end the turn" attractor and throughput drops. | `gym_env.py:1412-1424, 2061-2062, 1810` | Add `budget_forced_turn_ends`, `opponent_turns` and `opponent_turn_seconds`. |
| eval-18 | P2 | Stall traces under flat_discrete record only a per-step table index, so one unit oscillating cannot be told apart from the whole army shuffling. | `evaluation.py:562-586`; `gym_env.py:2269-2296` | Put the decoded `from_pos`/`to_pos` into `info` and copy them, plus the existing truncation fields, into trace records. |
| eval-19 | P2 | A failed trace write (full disk, flaky bucket mount) raises `OSError` and aborts training. The eval-row append right next to it is deliberately best-effort. | `evaluation.py:611-614` | Catch `OSError`, log a WARNING and count `trace_write_errors`. |
| eval-7 | P2 | `evaluation.py` declares a logger and never uses it. There is no per-episode timing. | `evaluation.py:54` | Add `wall_seconds` per record and `max_episode_seconds` (and F5). |
| eval-10 | P2 | `eval_agent.py` writes only to the console, `--compare` loses every result if one model fails, and its pre-check errors exit 0. | `eval_agent.py:28-30, 50-54, 109-116` | Add `--output` JSONL written per model, with `evaluate_checkpoint.py` as the model, and return nonzero on errors. |
| eval-13 | P2 | The `ActionMaskedEnv` mask statistics are dead code (`masked_actions_attempted` is never incremented). `validate_action_mask` checks `current_player` and **raises `IndexError` on flat_discrete**. Neither has callers outside the export. | `masking.py:39, 55-59, 136-145, 521-541` | Delete both. The real counters belong in the env (eval-2). |
| eval-12 | P2 | The observation clips in `observation.py` are unreachable. The real silent fallback is in `core/grid.py:70`: `tile_type_encoding.get(tile.type, 0)` encodes any tile type missing from the dict as grass. | `core/grid.py:65-70` | Derive the encoding from `TILE_TYPE_ORDER`, or warn once and raise in tests. |

### 3.3 Self-play (`rl/self_play.py`, `train_self_play.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| sp-15 | P1 | **There is no SIGTERM handler.** vertex_train forwards SIGTERM on preemption, and Python's default action kills the trainer: no `finally`, no `final_model.zip`, no record. Feudal, AlphaZero and bootstrap all handle this signal. | `train_self_play.py:459-490`; `vertex_train.py:283-300` | Set a flag that a small callback checks (`return False`), save an interrupted checkpoint and write `run_status.json`. |
| sp-5 | P1 | There is no `run_status.json`. `final_stats.json` is written only on success and non-atomically, and `total_timesteps` is the requested budget, not `model.num_timesteps`, which is wrong after a resume. `win_rate_history` holds bare floats with no timesteps. | `train_self_play.py:459-483`; `self_play.py:1355` | Record status in `try/except/finally`. Append each pool-gate decision to `self_play_events.jsonl`, and use `model.num_timesteps`. |
| sp-2 | P1 | Opponent fallbacks are not counted: a random action after a predict error, cut-offs after 5 consecutive invalid actions, and the latest snapshot standing in when a pool member fails to load. The predict-error warning fires once per action, unrate-limited, on worker stderr. | `self_play.py:725-731, 796-799, 841-843` | Add `opponent_predict_errors`, `opponent_random_actions`, `pool_load_failures` and `episodes_by_source` to `SelfPlayEnv.stats` (they flow through the existing `_collect_stats`), and rate-limit the warning. |
| sp-3 | P1 | Pool makeup, evictions (`deque(maxlen=...)`) and per-member sampling weights are never recorded. `opponent_pool/` grows past the live pool. | `self_play.py:165-166, 354-358, 1328-1337` | Append `{num_timesteps, members:[{timestep, win_rate, games, weight}], added, evicted}` to `opponent_pool/pool_state.jsonl` at each update. |
| sp-4 | P1 | `_collect_stats` sums only wins and total games, dropping draws and truncations, which are exactly what blocks the 0.55 pool gate. With no games, the TensorBoard win-rate curve and `final_win_rate` show a 0.5 placeholder. | `self_play.py:541, 1209, 1263` | Aggregate every stats key, record draw and truncation rates, and store `None`, not 0.5, when there are no games. |
| sp-6 | P1 | `--resume-from` always starts an empty opponent pool in a new log dir and does not say so. `load_from_disk` has no non-test caller. | `train_self_play.py:300-316` | Log a WARNING and record `resume: {from, restored_num_timesteps, opponent_pool: "fresh"}`. |
| sp-7 | P1 | `config.json` is `vars(args)` only, with no git, library, hardware or map metadata, and the ignored-config-fields list is discarded. Feudal has the same problem. | `train_self_play.py:203, 909-916`; `train_feudal_rl.py:99, 977-984` | Use `build_run_config` / `write_run_config` and add `ignored_config_fields` (CL-02). |
| sp-16 | P2 | In mixed mode, results from the scripted-bot workers are never counted, so training-side forgetting against the anchor bot is invisible. | `self_play.py:1157-1168, 1206-1209` | Add an outcome-counting wrapper on the bot workers and a `mixed/bot_win_rate` metric. |

### 3.4 Feudal (`rl/feudal_rl.py`, `train_feudal_rl.py`, `ab_feudal_ar.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| sp-8 | P1 | `config.json` is written only at the end, non-atomically. On any exception, the `finally` block still writes `final_model.pt` and `config.json`, so **a crashed run looks complete on disk**. The flat baseline has no SIGTERM handler. | `train_feudal_rl.py:259-272, 673-691` | Write config at start and `run_status.json` in `except/finally`, and add `stop_reason` to `training_state` (F6). |
| sp-9 | P1 | There is no non-finite guard in either head's update. If sampling later fails, the `finally` block saves `final_model.pt` with the corrupted weights, and `--resume` continues from them. | `feudal_rl.py:1806-1810, 1865-1872` | Check `isfinite(loss)` per minibatch (`.item()` already syncs), skip and count non-finite steps, and save `final_model.nonfinite.pt` instead of overwriting the final model. |
| sp-10 | P1 | The update reports no approx KL, clip fraction, explained variance or timing. | `feudal_rl.py:1880-1889`; `train_feudal_rl.py:528-604` | Add these per head, plus `time/rollout_s`, `time/update_s` and `time/fps`. |
| sp-11 | P1 | `train/end_reason_*` counts agent wins and losses together. There is no invalid-action rate and no goal-type mix, although the notebook computes one. | `feudal_rl.py:1548-1550`; `train_feudal_rl.py:599-603` | Count end reasons by winner, add an invalid-action counter, and compute goal-type fractions with `np.bincount(buf.m_goals[:, 2])`. |
| sp-12 | P1 | A snapshot load failure falls back to RandomBot **every episode**, with only a `print` and no counter. Eval against the default `eval_opponent='random'` then looks excellent. | `train_feudal_rl.py:404-419` | Count `random_fallback_episodes` (empty pool vs load error), use a rate-limited WARNING with `exc_info`, and log the pool contents on each `_add_snapshot`. |
| sp-13 | P1 | Eval counts draws as losses, returns no W/D/L, seats or end reasons, and picks `best_feudal.pt` on a raw win rate from 10 episodes. The eval RNG continues across blocks instead of reseeding each one. | `feudal_rl.py:1986-2036`; `train_feudal_rl.py:621-657` | Move the notebook's `FeudalPredictShim`/`_GoalResettingEnv` into `feudal_rl.py` and evaluate through `evaluate_model` (CL-21). |
| sp-17 | P2 | `config.json` records `eval_opponent: random` for non-self-play runs, which actually evaluate against `args.opponent`. | `train_feudal_rl.py:336, 442-453, 99` | Record the effective eval opponent, or apply `--eval-opponent` in every mode. |
| sp-14 | P2 | The A/B harness gives its verdict from \|ΔWR\| > 0.05 on 10 eval episodes with no interval, shows a training-rollout metric as an eval result, and writes JSON only after both arms finish. | `ab_feudal_ar.py:98-146, 185-189` | Append each eval row as it is produced, and base the verdict on Wilson intervals or paired seeds. |

### 3.5 AlphaZero and behaviour cloning (`rl/alphazero_trainer.py`, `rl/mcts.py`, `rl/imitation.py`, `build_bc_warmstart.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| az-2 | P1 | The per-iteration record exists only in console logs. `history` has no eval results or accept/reject decisions, LR changes are silent, and `training_history.json` is written only from `finally`, so a SIGKILL loses it. | `alphazero_trainer.py:429-437, 552-564, 581, 594, 705` | Append one line per iteration to `checkpoint_dir/iterations.jsonl` with phase times, games, examples, losses, LR, grad norm and eval `{W, D, L, wilson_lo, threshold, accepted}`. |
| az-3 | P1 | Action failures are swallowed. In self-play and eval they become `end_turn` (DEBUG at most, sometimes no trace at all). In MCTS they become a terminal loss for the actor, and a resolve failure silently substitutes a different action. | `alphazero_trainer.py:241-245, 811-814`; `mcts.py:843-846, 871-873, 945-946` | Add a `stats` Counter on failure paths only. Log one WARNING per iteration when it is nonzero, attaching the first exception. Factor the two duplicated execute-or-end_turn loops into one helper. |
| az-4 | P1 | A game truncated at `max_game_steps` gets value target 0.0, identical to a real draw, and replay-buffer composition is never reported. | `alphazero_trainer.py:211, 254, 265-266, 277` | Return `{steps, turns, end_reason}` per game, and report the truncation count and the fraction of +1/0/−1 targets per iteration. |
| az-6 | P1 | On `--resume`, most CLI flags (`--num-simulations`, `--lr`, `--eval-threshold`, …) are silently ignored, yet the startup log echoes them as the run's configuration. | `train_alphazero.py:286-297, 332-334`; `alphazero_trainer.py:912` | Log the trainer's effective attributes, write `config.json` per start, and WARN on every passed flag that is not applied. |
| az-15 | P1 | There is no progress output inside the self-play or eval phases (the per-game line is DEBUG), so a stalled iteration is silent for hours. | `alphazero_trainer.py:636-638, 736-755` | Log one INFO line per finished game with seed, steps, outcome and elapsed time. |
| az-8 | P1 | Dropped BC demonstrations are never counted. That covers engine-refused actions (the docstring cites 18–53%), actions **absent from a truncated flat table**, which silently skews the dataset on larger maps, and mask-illegal actions. The zero-demo error names no scenario. | `imitation.py:439-446, 500-505, 579-580, 1029-1033` | Add per-action-type counters for recorded, refused, flat_absent(_truncated) and mask_illegal, stored in `ScenarioStats` and `scenario_stats.json`, with a WARNING above a 10% drop rate. |
| az-10 | P1 | Dataset composition (action-type histogram, seat split, weights) and the resolved `end_turn_weight` are only logged, and that log line is dropped (F1). | `imitation.py:1321-1340, 1561-1566, 2052-2070` | Persist a dataset block in `bc_training_stats.json`, and have `build_bc_warmstart_for_config` build `bc_config` itself. |
| az-11 | P1 | BC metrics cannot reveal the documented never-end-turn attractor. There is no per-class recall, accuracy is measured on the batch just trained, and there is no held-out split or non-finite guard. | `imitation.py:63-71, 1459-1466, 1599-1627` | Add a confusion matrix via `torch.bincount` inside the existing `no_grad` block, end_turn recall per epoch, and a seeded 5% validation split. |
| az-14 | P1 | On the CLI path, the BC sanity eval is console-only and has no seat split, action counts or traces, although `evaluate_model` supports all of them. | `imitation.py:1909-1921, 2127-2140, 2173`; `train_bootstrap.py:383` | See boot-5. Also pass `seats=(1, 2)`, `track_breakdown=True`, `track_policy_health=True` and `trace_dir`. |
| az-1 | P1 | `build_bc_warmstart.py` saves only the zip, non-atomically, under `benchmarks/bc/<ts>/`, which the GCS sync does not cover. | `build_bc_warmstart.py:106-231`; `cloud/storage.py:28` | Call F1, call `save_bc_diagnostics`, use `save_model_atomically`, and default the output to a synced directory. |
| az-5 | P2 | There is no non-finite guard, and the grad norm is discarded. NaN priors make MCTS visit nothing, and the resulting all-zero policy targets enter the replay buffer. The eval gate reverts the weights, but not the contaminated buffer rows. | `alphazero_trainer.py:685-695`; `mcts.py:668-674` | Check `isfinite` per batch, record the grad norm, and count zero-visit roots. |
| az-7 | P2 | A crashed or signalled run writes an `alphazero_final.pt` that looks the same as a completed one. | `alphazero_trainer.py:586-594, 829` | Record a status field (F6). |
| az-17 | P2 | A game exception carries no iteration, game index or seed. With `--seed None`, the game cannot be replayed. | `alphazero_trainer.py:205-251, 598-638, 776-823` | `add_note` per game, and draw and log a base seed when none is given. |
| az-18 | P2 | Skipped training iterations (buffer too small) are stored as 0.0 losses, which plot as a fake minimum after a resume. | `alphazero_trainer.py:570-573, 643-646` | Store `num_batches`, and `None` for the losses. |
| az-12 | P2 | Contract fields that do not change tensor shapes (roster, gold/turn scales, engine overrides) and the BC provenance are not saved beside the warm-start zip. | `imitation.py:1718-1753, 2019`; `build_bc_warmstart.py:151-166, 226` | Write a `bc_warmstart.meta.json` sidecar. Bootstrap compares it with `cfg.env` and WARNs on each difference. |
| az-16 | P2 | flat_discrete BC without descriptors reports exact flat-index accuracy under the name `action_type_acc`. | `imitation.py:1620-1621` | Report `None` ("n/a, no descriptors"), or look the type up in the table. |
| az-9, az-13 | P2 | Bot exceptions during demo collection carry no scenario or seed. `imitation.py` still mixes 9 `print()` calls with `logger.info`. | `imitation.py:846-851, 994, 1284`; `imitation.py:1975-2167` | Use `add_note` with scenario, episode and seed, and convert the prints after F1. |

### 3.6 Orchestration and cloud (`experiments/seed_runs.py`, `run_seeds.py`, `cloud/storage.py`, `vertex_train.py`, image build)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| infra-5 | P1 | GCS upload failures are swallowed per file and not counted, so the job exits 0 while GCS never receives `run_status.json`. "No files uploaded" prints the same message for all-failed, nothing-to-do and library-missing. The next `run_seeds` launch may then resubmit a finished seed. | `storage.py:142-151, 155-189`; `vertex_train.py:204, 328, 334`; `train_bootstrap.py:517` | Return `SyncResult(uploaded, failed, first_error)`, log one ERROR summary per pass, append to `logs/gcs_sync.jsonl`, and exit nonzero when the final sync fails. |
| infra-6 | P1 | `gcloud describe` failures (expired auth, wrong project) discard stderr and are reported as "in an unknown state; not resubmitting", with exit 0. `gcs_run_state` treats a 403 or a network error as not-finished. | `seed_runs.py:1409-1414, 1452-1455, 1463-1464`; `run_seeds.py:762` | Surface the return code and the stderr tail. Catch only `NotFound`; any other error is an explicit "unknown" that blocks resubmission. |
| infra-15 | P1 | The `run_seeds status` steps/h column is blank (`—`) for any run below ~100k steps/h, because every eval gap is over the hard 3600 s cut. Those are exactly the runs under investigation. It is also a median over every session, so a slowdown after a resume is hidden. | `seed_runs.py:997-1017, 1044` | Use a relative gap rule (CL-07), and report the latest-session rate next to the run median. |
| infra-4 | P2 | The environment is captured only per stage, at stage end, so a run that dies in stage 1 has none. There is no record of argv, the actual device, torch threads or affinity. `_git_meta` runs git in the cwd. | `run_config.py:33-54, 207-235` | F3 `session_start`, plus `cwd=REPO_ROOT` for git. |
| infra-7 | P2 | The Vertex job outcome, exit status and preemption count are printed but not stored in `seed_group.json`. For Vertex, the `last exit` status column shows the *submit script's* exit code. | `run_seeds.py:777-790, 814, 860-879` | Update the session with `{job_state, job_exit_status, job_error}`, and split the column into `submit exit` and `job exit`. |
| infra-9 | P2 | Image provenance: `TAG` defaults to `latest`, the uploaded build context includes uncommitted edits, dependencies are unpinned, and the manifest stores the tag, not the digest. | `build_image.sh:25, 58-61`; `Dockerfile:26, 30`; `run_seeds.py:738` | Bake a `BUILD_INFO.json` (commit, dirty flag, diff sha) and `pip freeze` into the image, and record the image digest. |
| infra-11 | P2 | Best-effort handlers keep only `str(exc)`, with no type or traceback. | `train_bootstrap.py:256-257, 769-785`; `vertex_train.py:223, 272-275, 328` | `logger.warning(..., exc_info=True)`, collected into `session_end.postprocess_failures`. |
| infra-12 | P2 | Import-time `basicConfig` reconfigures the root logger for about 10 test modules. `[vertex_train]` mislabels `storage` records. `reproduce.py:268` hides every library WARNING, including run_status write failures. | as listed | Use F1 everywhere, and lower only the noisy loggers in `reproduce.py`. |
| infra-13 | P2 | Launcher warnings are console-only, including "CPU pinning needs Linux … children run unpinned". Session logs have no exit footer. `_unfinished_groups` silently skips unreadable manifests. | `run_seeds.py:336-339, 455-456, 526-570`; `seed_runs.py:1213-1226` | Add a history event per launch, write a `# <utc> exit <code> (<state>)` footer, and warn on unreadable manifests. |
| infra-17 | P2 | A missing `GCS_CREDENTIALS` file silently falls back to default credentials, logged at INFO, which is dropped. A malformed `GCS_SYNC_INTERVAL` silently becomes 300. | `storage.py:130-135`; `vertex_train.py:234-237` | WARN once per process. |
| infra-14 | P2 | In the legacy GCE path, `set -euo pipefail` skips `shutdown` when the run fails, so the VM keeps billing. `monitor_training.sh` hard-codes the project ID. | `gcp_launch.sh:77, 80-91`; `monitor_training.sh:4` | Fix it, or mark it deprecated in favour of `run_seeds --backend vertex`. |

### 3.7 Reporting (`experiments/run_summary.py`, `summarize_seeds.py`, `rl/viz.py`, `bot_ladder.py`, `tournament/results.py`)

| ID | Pri | Gap | Where | Fix |
|---|---|---|---|---|
| rep-1 | P1 | Readers swallow unreadable or torn artifacts and leave no note. A torn `run_status.json` is reported as `interrupted` by both `report.md` and `run_seeds status`. Malformed JSONL lines anywhere in a file are dropped uncounted, which shifts the patience-window win rate. This is partly a regression: `fb77d20` removed the notebook's `unreadable_run_status` termination. | `run_summary.py:233-255, 305-312, 328-331, 469-501`; `seed_runs.py:366-369, 962-994` | Use the shared reader with an explicit error policy (CL-03). Feed issues into `RunRecord.notes`, which already renders, and add an `unreadable_artifact` flag. |
| rep-2 | P1 | Seeds listed in the group manifest whose run dirs are missing (not started, or the fetch failed) are printed to stdout only. `report.md` then reads as a clean N-seed replicate. The missing seeds may well be the stalled ones, which biases the report toward survivors. | `summarize_seeds.py:117-118, 153-163`; `run_summary.py:2511` | Pass `missing_runs` into `build_summary`, render "runs: 3 of 5 expected (missing: …)", add a `missing_run` flag, and exit nonzero without `--allow-missing`. |
| rep-15 | P2 | The trainer's `metadata_write_failure_log` (which writes failed) is never surfaced. `summarize_run_dirs` drops `metadata_write_failures` entirely, so in the 100+ run archive a run with failed stage records looks normal. | `run_summary.py:1382, 1829-1836, 2041, 3148-3221` | Surface the log in flags and notes, and add both columns to `summary_row`. |
| rep-4 | P2 | One unparseable `resolved_config.yaml` aborts the whole archive analysis, and the error names neither the run nor the file (`in "<unicode string>"`). | `run_summary.py:258-265, 437, 2945-2948` | Use a per-run `try` that emits an error row, and parse from a file handle so the error names the path. |
| rep-10 | P2 | Progressive-screen early exits are recorded per row but never surfaced. The window win rate silently mixes 20-episode screens with full evals. | `run_summary.py:1026-1032, 1056-1062` | Add `final_screened_out` and `n_screened_out_evals`, and mark screened-out evals in `plot_eval_curves`. |
| rep-11 | P2 | End reasons outside the known tuple are dropped from the counts, so rates do not sum to 1 after an engine change. `run_summary`'s copy of the tuple lacks `resign`. | `evaluation.py:690-692, 779-782`; `run_summary.py:42` | Add an `other` bucket and an `unclassified_end_reason` flag, and share the tuple (CL-04). |
| rep-12 | P2 | `report.md` says every interval is a two-sided Wilson interval, while rows may use paired-seat Bonferroni intervals. `summary.json`'s DEFINITIONS contradict each other on this. | `run_summary.py:58, 120, 1036-1055, 1999-2003` | Render the `ci_method`s actually used. |
| rep-8 | P2 | `viz.py` reports saved and skipped charts with `print()`. Skip messages do not name the stage, because `plot_stage_diagnostics` passes `title_suffix` to only one plotter. Rows dropped for lacking a breakdown are not counted. | `viz.py:119-125, 331-350, 1381-1418` | Add a module logger and `title_suffix` everywhere, and write a `charts_manifest.json`. |
| rep-3 | P2 | bot_ladder scores unfinished and unknown-end games as draws in W/D/L and ratings, and exits 0. The downstream reports refuse the same data. | `bot_ladder.py:514-519, 566-572, 592-593, 1619-1621` | Exclude these games or tally them as `incomplete`, and exit `EXIT_ERRORS`. |
| rep-6 | P2 | bot_ladder keeps every game in memory until the end, so a worker OOM or Ctrl-C loses hours of games. | `bot_ladder.py:892-895, 904-910` | Append each completed job to `ladder_games.partial.jsonl`. |
| rep-7, rep-9 | P2 | Tournament results do not record forced end turns. Iteration-capped games become draws with no end reason. Standings are emitted only through `logger.info`, and the CSVs are unquoted and have no errors column. | `tournament/results.py:110-140, 356-358, 399-407, 614-709` | Add `forced_end_turns` and an `iteration_cap` end reason, persist the standings text, and use `csv.writer`. |
| rep-13 | P2 | `difficulty_report` errors name neither the file nor the exception type. | `difficulty_report.py:48-50, 136-137` | Wrap each file with its path. |

---

## 4. Bugs found along the way

These are not logging gaps, but each one either produces a wrong or misleading
number or destroys evidence. All were verified against the code.

1. **Progressive-eval stall traces overwrite each other** (eval-5).
2. **`report.md` hides a NaN divergence.** `_summarize_train_metrics` filters with
   `finite()` and then takes `vals[-1]`, so `value_loss_last` reports the last
   *finite* value while `n_rollouts` still counts the NaN rows
   (`run_summary.py:764-774`, CL-06).
3. **Regression in `fb77d20`:** the analysis notebook no longer distinguishes a torn
   `run_status.json` (`unreadable_run_status`) from a killed session (rep-1).
4. **`--resume-if-exists` prints a misleading stall message.** It prints the point
   win rate as "peak gate WR 62.0%, threshold 0.6", which reads as if the threshold
   was cleared. The actual verdict is "Wilson lower bound 48% did not reach 60%"
   (CL-05).
5. **Self-play `final_stats.json` records the requested budget, not the steps
   trained,** and `final_win_rate` is 0.5 when no games finished (sp-5, sp-4).
6. **Crashed feudal and AlphaZero runs look complete on disk,** and feudal may save
   NaN weights as `final_model.pt` (sp-8, sp-9, az-7).
7. **Feudal `config.json` records the wrong eval opponent** for non-self-play runs
   (sp-17).
8. **`masking.validate_action_mask` raises on flat_discrete,** and
   `masked_actions_attempted` is never incremented (eval-13).
9. **Saved-policy evaluation silently uses `max_steps=200`** when the run record is
   missing (eval-8).
10. **`balance_analysis.ipynb` counts errored tournament games as draws** (cells
    16/20). Its Bradley-Terry cell (22) counts them as half-wins.
    `add_game_result` appends to `game_results` before its error check
    (`results.py:328` vs `344`) (CL-16).
11. **A disk-full snapshot copy turns a completed run into a failed Vertex job**
    (boot-6).
12. **A failed `resolved_config.yaml` write makes the run unresumable,** with one
    `print` as the only trace (boot-16).
13. **Adding any `train_metrics.csv` column breaks resumed runs** until the header
    migration exists (boot-15).
14. **`core/grid.py:70` encodes an unknown tile type as grass** (eval-12).
15. **flat_discrete BC reports `action_type_acc` that is actually exact-match
    accuracy** (az-16).
16. **AlphaZero stores skipped iterations as 0.0 loss** (az-18).
17. **`train_bootstrap._copy_atomically` (line 391) has no callers.**

---

## 5. Reporting consolidation

### 5.1 Constraints (checked)

- **`reinforcetactics/experiments/*` must stay torch-free.**
  `bootstrap_run_analysis.ipynb` imports `run_summary` on Colab without torch.
  `rl/__init__.py` pulls in torch, so `experiments` must never import `rl`.
- **`rl` → `experiments` already exists and is fine.** `checkpoint_eval` imports
  `seed_runs` and `stats` at top level, and `bootstrap` imports `seed_runs` lazily.
- **Shared stdlib helpers must not live under `utils/`.** Importing
  `reinforcetactics.utils` loads numpy and pandas through `FileIO`. This is checked:
  importing `utils.run_config` pulls in both.
- **`viz.py` imports matplotlib at module top,** so the shared CSV reader must move
  out of it.
- **Keep every public name that notebooks or tests import as a re-export:**
  `viz.load_train_metrics_csv`, `evaluation.wilson_lower_bound` / `wilson_upper_bound`
  / `z_for_confidence`, `bootstrap.stall_verdict`, `callbacks.save_model_atomically`,
  `run_config.build_run_config` / `write_run_config` and `seed_runs.classify_run`.

### 5.2 Clusters worth consolidating now (P0/P1)

| ID | Cluster | Members | Verified drift | Home | Effort |
|---|---|---|---|---|---|
| CL-02 (P0) | Training-run scaffolding: run dir, metadata, logging, end status | `train_bootstrap.py:686`, `bootstrap.py:605, 751`, `train_self_play.py:74, 203, 474`, `train_feudal_rl.py:92, 155, 324`, `train_alphazero.py:39`, `build_bc_warmstart.py:106`, `vertex_train.py:229` | Three log formats; four entry points with no logging config; only bootstrap writes `run_status.json` or git/libs/hardware metadata; self-play and feudal write `vars(args)` non-atomically; run dirs named in local time while session logs use UTC. | `experiments/provenance.py` (`configure_logging`, `RunContext`); `run_state.py` (`write_run_status`, `MetadataFailures` moved from bootstrap) | L |
| CL-01 | Run-outcome classification | `seed_runs.classify_run:372`, `run_summary._run_status_kind:409`, `summarize_run_dirs` termination_map `:3142`, `train_bootstrap._resume_if_exists` inline copy `:309-339`, `saved_policy._final_stage_name:122` | Reproduced five disagreements. `completed_curriculum` without `final_model.zip` → `interrupted` vs `completed`. Only `resolved_config.yaml` → `interrupted` vs `aborted`. Only a manifest → `pending` vs `interrupted` (notebook: `aborted`). An unknown status → `pending` vs the raw string. A torn `run_status.json` → no trace anywhere. | `experiments/run_state.py`: `classify_run(run_dir) -> RunState(kind, reason, evidence, problems)`. Keep the notebook's legacy vocabulary as an output mapping. | M |
| CL-12 | Stage-level readers | `run_summary._stage_outcome:973` vs `summarize_run_dirs:3026-3039` + `_legacy_csv_stage_outcome:2906`; `seed_runs.stage_names_of:980` vs `read_run_dir:460-469`; two copies of the gate-win-rate accessor | The same run gives `[cleared, cleared, not_reached]` in the report and `[stalled, stalled, not_started]` in the notebook CSV. One `runs_per_stage.csv` row can say `stalled` and still carry a `steps_to_promotion`. | `run_state.stage_outcome(evidence) -> (kind, rule)`, with the rule emitted as `outcome_source` | M |
| CL-03 | JSON / JSONL / YAML readers | `bootstrap.py:1050/1058/1067`, `run_summary.py:233/240/258`, `seed_runs.py:365/964/980`, `checkpoint_eval.py:178`, `saved_policy.py:125/134`, `ppo_training.ipynb` cell 17 | Mixed JSONL: bootstrap returns non-dict rows (which would crash `r.get` at `bootstrap.py:1464`) with two warnings and no line numbers; the others drop rows silently. Torn JSON: raises without a path / warns / returns `None` silently. Directory path: raises vs `[]`. | `experiments/artifacts.py`: `read_json` / `read_jsonl` / `read_yaml` with an **explicit per-call** `on_error` policy and `ReadIssue(path, line_no, kind, message)` | M |
| CL-06 | `train_metrics.csv` parsers | writer `callbacks.py:182, 280`; `truncate_after:208`; `viz.load_train_metrics_csv:1170`; `run_summary._read_train_metrics_csv:305` | NaN/inf: viz keeps them, run_summary drops them (§4.2). A row with empty timesteps: dropped vs kept (and sorted as 0). `'1e5'` → int vs float. `csv.Error`: raises vs `[]` silently. | `artifacts.read_train_metrics_csv`, sharing `TRAIN_METRICS_COLUMNS` with the writer | S |
| CL-05 | Gate labels and stall verdicts | `bootstrap.gate_label:170`, `stall_verdict:193`, banner `:2728`, promote print `callbacks.py:1379`, resume message `train_bootstrap.py:318` | The resume message contradicts `stall_verdict` (§4.4). The promote line says "Wilson LB" even for a `win_plus_half_draw` gate. | Persist `verdict` in `run_status.json`; the resume message prints it. Add a short form of `gate_label`. | S |
| CL-10 | Atomic writers, and writes that are not atomic | 13 copies of the `.partial` + `os.replace` pattern (`bootstrap.py:787, 1622, 2680, 3032`, `callbacks.py:63, 226`, `run_config.py:289`, `seed_runs.py:870`, `alphazero_trainer.py:832, 887`, `feudal_rl.py:1925`, `train_self_play.py:264`); non-atomic writes in `imitation.py:2054-2190`, `run_summary.write_outputs`, feudal and self-play `config.json`/`final_stats.json`, and tournament results | The copies differ in details: `copyfile` vs `copy2`, whether the parent is created, `default=str` vs `float`. `truncate_after` leaves a `.partial` file behind on failure. Torn non-atomic files are then silently read as missing (CL-03). | `artifacts.atomic_path()` context manager, `write_json_atomic`, `copy_atomic`; keep the old names as wrappers | M |
| CL-11 | Provenance: git, libs, hardware, timestamps | `run_config._git_meta:33` (cwd, env fallback), `seed_runs.git_info:773` (REPO_ROOT, no fallback), `bot_ladder.git_state:1331` (different keys), `checkpoint_eval.py:232` | In the Vertex image, the stage `config.json` records the commit, while `checkpoint_eval`'s `evaluation_git` and `seed_group.json`'s git record `None`. From a notebook in another checkout, the two functions record different commits. | `experiments/provenance.git_info(repo_root, env_fallback=...)`; keep the old keys in ladder.json | S |
| CL-13 | Post-hoc checkpoint evaluators | `bootstrap.run_final_sanity_eval:3114`, `checkpoint_eval.evaluate_checkpoint:143`, `imitation.run_bc_sanity_eval:2108`, `saved_policy.evaluate_saved_policy:262`, `eval_agent.py` | Only `checkpoint_eval` records the checkpoint sha, seed-overlap checks and CIs, and only it has a reader (`run_summary`). The others print or write a different shape. | Build the sanity and BC sanity evals on the `checkpoint_eval` record schema | M |

### 5.3 Clusters for later (P2)

| ID | Cluster | What to do |
|---|---|---|
| CL-04 | Schema constants: `END_REASONS` (run_summary's copy lacks `resign`), reward components, unit letters (three copies), `ACTION_TYPE_NAMES` (`masking.py:526` says `create`), `PARTIAL_SUFFIX` (two copies) | Move them to one stdlib module. bot_ladder needs its own engine-level set, because `max_steps_truncate` cannot occur there. |
| CL-07 | Throughput: the same consecutive-row pairing is written three times with a hard 3600 s cut, while `_active_hours` uses a 3×-median cap. Slow configs therefore get `—` throughput but real active hours. | One `session_pairs()` in `stats.py`. Keep the two metrics, which are documented as different, and label `steps/h` as "incl. eval". |
| CL-08 | Wilson / z: `stats.py:64-84`, `evaluation.py:140-177`, `bot_ladder.py:693-704`, `balance_analysis.ipynb` cell 15. Results differ for n=0 and out-of-range inputs (bot_ladder raises a math domain error). `z_for_confidence` is one-sided and `z_two_sided` is two-sided, so passing the wrong one silently gives a 90% bound. | Keep one formula in `stats.py`, re-export it from `rl.evaluation`, and delete the copy-parity test (`test_run_summary.py:513-518`). Gate arithmetic must stay bit-identical. |
| CL-09 | Paired-seat Bonferroni Wilson, three implementations whose docstrings each claim to match the others | One `paired_seat_interval()` with an explicit successes definition and a method label. No wrong number is produced today. |
| CL-14 | Formatters: 5,500 steps prints `6k` in status but `5.5k` in report.md; the −1.0 sentinel prints `-100%` vs `n/a`; 999,999 prints `1000k` in both; tournament CSVs are unquoted | Promote run_summary's helpers to `experiments/formatting.py` once `run_seeds status` is touched. |
| CL-15 | Five console eval-line printers | Low value: the eval line duplicates `eval_results.jsonl`. Route only the sanity-eval line through the logger. |
| CL-16 | W/D/L empty-denominator conventions (0.0, NaN, 0.5, None) | A `WDL` dataclass in `stats.py`. AlphaZero keeps 0.5 explicitly. Fix the notebook's errored-game draws (§4.10). |
| CL-17 | Bradley-Terry: `bot_ladder.py:732` and `tournament/results.py:24` are the same fit; the notebook's version differs (prior, anchor, errored games) | One `bradley_terry()` in `stats.py`. The notebook calls `get_bradley_terry_ratings()`. |
| CL-18 | `merge_eval_results` hand-mirrors `_aggregate` through a dict literal (parity holds today). A key later added to `_aggregate` would silently drop out of screened rows, which are the ones that decide the gate. | Add a recursive key-parity test. |
| CL-19 | `ScenarioStats` views: the progress log and the plot omit timeouts ("W/L/D 6/2/0 (WR=60.0%)" does not add up) | `ScenarioStats.to_dict()` and `wldt_str()`. |
| CL-20 | Self-play `final_stats` built differently in the script and the notebook | `SelfPlayCallback.summary(model, pool)`. |
| CL-21 | Feudal eval: the script uses the thin `evaluate()`, the notebook uses the shim plus `evaluate_model` | `feudal_eval_adapter()` in `feudal_rl.py` (sp-13). |
| CL-22 | Per-episode divisor: for legacy rows, viz divides by 1 while TensorBoard divides by `n_eval_episodes` | `episodes_of(row, default)` accessor. |
| CL-23 | `_diff_paths` exists in both `bootstrap.py:1084` and `run_summary.py:1399`, identical apart from `dict` vs `Mapping` | `artifacts.diff_paths`. |

### 5.4 Target layout

The original proposal had six new modules. The verifier argued for fewer, and that
argument holds. Add three stdlib-only modules and extend one existing module:

```
reinforcetactics/experiments/
  artifacts.py   read_json / read_jsonl / read_yaml (explicit error policy, ReadIssue),
                 atomic_path / write_json_atomic / copy_atomic, read_train_metrics_csv,
                 diff_paths, row accessors (gate_win_rate, episodes_of), schema constants
  run_state.py   classify_run -> RunState, stage_names, stage_outcome -> (kind, rule),
                 write_run_status, MetadataFailures (moved from rl/bootstrap, re-exported)
  provenance.py  configure_logging, configure_worker_logging, RunContext (sessions.jsonl
                 in the run_seeds session schema), git_info, lib_versions, hardware_meta
  stats.py       (existing) + z_one_sided / z_two_sided, wilson_bounds, paired_seat_interval,
                 session_pairs, WDL, bradley_terry (numpy imported lazily)
```

Formatting helpers stay inside `run_summary.py` until `run_seeds status` is
reworked; at that point they become `experiments/formatting.py`. Add an import-guard
test that imports each new module in a subprocess and asserts that `torch`, `numpy`,
`pandas` and `matplotlib` are not in `sys.modules`.

### 5.5 Keep separate

These pairs look like duplicates but are not:

- **`evaluation._aggregate` vs `run_summary.stage_metrics`:** different aggregation
  levels. They should share only schema constants.
- **`bootstrap._curriculum_hash`, `seed_runs.config_digest` and checkpoint sha256:**
  each hashes a different thing on purpose.
- **`difficulty_report.paired_interval`:** a Chernoff/KL bound for a different
  sampling unit, not a Wilson duplicate.
- **viz plotters vs report renderers:** share their inputs, not their renderers.
- **`run_summary.summarize_run_dirs` vs `build_summary`:** they serve different
  consumers, so keep both output shapes and share only the classifiers. Do **not**
  rename the notebook's legacy CSV values (`aborted`, `not_started`).
  `tests/test_bootstrap_run_analysis.py` and `read_runs_per_stage` depend on them.
- **The incremental Elo in `TournamentResults` vs Bradley-Terry:** order-dependent
  vs batch estimators. Label them clearly instead of merging.
- **Stage banner, stage table and `_stage_settings`:** better served by persisting one
  resolved-stage dict in `run_manifest.json` at stage start, which all three then read.

---

## 6. Suggested sequencing

Each step is one reviewable PR. Logging must be configured **before** any `print()`
is converted, otherwise the conversion silently loses output that is visible today.

1. **Logging foundation (S–M).** F1 in every `main()` and worker factory, F2
   (Vertex console tee), F4 (`faulthandler` plus `PYTHONFAULTHANDLER`), `exc_info` on
   every best-effort handler (boot-6, infra-11) with one `try` per chart, and the
   `unreadable_run_status` regression fix. This is the highest return per line.
2. **Session and end-of-run records (M).** `RunContext` with F3 `sessions.jsonl` and
   crash records, bootstrap first, then self-play (including the SIGTERM handler),
   feudal (config at start, status, NaN-safe final save) and AlphaZero (status,
   `iterations.jsonl`). This lands CL-02 and CL-10 (atomic writers) on the way.
3. **Readers and classifiers (M).** `artifacts.py` and `run_state.py`: CL-01, CL-03,
   CL-06, CL-12, CL-05, then rep-1, rep-2, rep-15, rep-4 and the NaN `value_loss_last`
   bug. Update the classifier tests on purpose, as noted in each cluster's risk.
4. **Env and eval counters (M).** eval-2, eval-6, eval-1, eval-9 and eval-17. Fix
   eval-5 (trace overwrite), eval-3 and F5 (eval pool context and timeout), and
   eval-8 (saved-policy settings report). Persist the sanity and BC evals on the
   `checkpoint_eval` schema (boot-4, boot-5, az-14, CL-13).
5. **Alternative trainers (M–L).** Self-play counters, pool state, draws and resume
   record (sp-2, sp-3, sp-4, sp-6, sp-7). Feudal metrics, fallback counters and
   `evaluate_model` (sp-10 to sp-13). AlphaZero and MCTS failure counters,
   truncation tracking and progress (az-3, az-4, az-6, az-15). BC drop counters,
   dataset block, confusion matrix and sidecar (az-8, az-10, az-11, az-12).
6. **Orchestration (S–M).** infra-5, infra-6, infra-15, infra-7, infra-13 and
   infra-17; image provenance (infra-9).
7. **Stats and formatting cleanup (S).** CL-04, CL-07, CL-08, CL-09, CL-16, CL-17,
   CL-18 (key-parity test), CL-19, CL-22, CL-23 and CL-14.
8. **Convert the remaining library `print()` calls (S–M).** These are in
   `reinforcetactics/rl/` and the `experiments` modules (see §7). Then enable ruff's
   `T20` (no-print) rule for `reinforcetactics/rl/**` and
   `reinforcetactics/experiments/**`, with per-file ignores for `cli/`, `app/`, `ui/`
   and `scripts/`, so the problem cannot come back.

---

## 7. Status of the prior recommendation (REVIEW_full_2026-09-26 §6 #12)

> Replace ~160 `print()` calls in library code with logging; the CLI configures logging.

**Neither half has landed.** An AST count finds **208** real `print()` calls under
`reinforcetactics/`: app 77, rl 54, cli 35, utils 31, ui 11.

In `rl/`, the remaining calls are in `bootstrap.py` (29), `viz.py` (9),
`imitation.py` (9), `callbacks.py` (6) and `saved_policy.py` (1). The
`self_play.py`, `alphazero_trainer.py`, `mcts.py` and `alphazero_net.py` modules
have been converted. `feudal_rl.py` has no `print()` but also no logger, so it
reports only through two `warnings.warn` calls. `run_summary.py`, `seed_runs.py` and
`stats.py` have no logger at all, so their failures are silent rather than merely
unfiltered.

The "CLI configures logging" half is the more urgent one (§2). Several libraries
already use `logger.info`, and today those lines are simply dropped. `pyproject.toml`
selects ruff rules `E, F, W, C90, I, UP`, so nothing stops new `print()` calls from
being added.

---

## Appendix A — Refuted or downgraded claims

These are recorded so the same ground is not re-covered:

- **Turn-level discounting does not silently fall back to per-step GAE.** The
  env's observation space is always a `Dict`, and `info` always carries
  `is_turn_end` (`gym_env.py:1100, 2275`). Refuted.
- **Purchase exploration cannot silently no-op on the main pipeline:** it raises
  `TypeError` on flat_discrete, and no shipped config sets it. Dropped.
- **The observation clips are unreachable.** The real silent fallback is
  `core/grid.py:70` (eval-12).
- **"`run_seeds status` last gate WR can come from a non-primary row" is wrong.**
  There is exactly one row per eval; the other mode and the confirmation are nested
  in it.
- **"A 0.0 feudal manager loss can mean no manager batch ran" is wrong.**
  `train/manager_segments` already distinguishes the two cases.
- **Severity reductions:**
  - `run_seeds` already refuses to relaunch FAILED seeds without `--retry-failed`.
  - The resume rollback is bounded by `checkpoint_freq`.
  - Cloud Logging keeps logs for 30 days.
  - The `_resolve_device` CPU fallback is unreachable.
  - Most promotion, retry and regression-guard decisions are already persisted in
    eval rows and stage summaries, so converting their `print()` calls mainly adds
    timestamps and level filtering.
  - The CL-07 throughput metrics are intentionally different and documented.
  - CL-09 produces no wrong number today, because every seat gets the same `n`.
  - CL-18 parity holds today.

## Appendix B — Method

- **Finders.** Six read-only reviewers each covered one area: bootstrap/curriculum,
  env/eval, self-play/feudal, AlphaZero/imitation, orchestration plus
  logging infrastructure, and reporting. Each was asked for findings with a quoted
  `file:line`, a concrete troubleshooting scenario, a proposal that adds no cost to
  hot loops, and an inventory of reporting helpers.
- **Verifiers.** One adversarial verifier per finder re-read every cited location and
  tried to refute each finding: was the information already recorded elsewhere,
  were the lines wrong, was the failure harmless, would the fix be too expensive?
  The verifiers added 17 missed gaps.
- **Consolidation.** One analyst grouped the 300-helper inventory into clusters and
  reproduced drift by running both helpers on identical synthetic inputs (with
  `python -B`; torch-dependent helpers were extracted by AST). A second verifier
  re-ran those reproductions and critiqued the module plan.
- **Spot checks.** The headline claims (§TL;DR, eval-5, eval-3, CL-06, the
  `fb77d20` regression) were re-checked by hand before writing.
