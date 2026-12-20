# Full repository review - 2026-12-19

Scope: the whole repository, top to bottom: the game engine and rules, game setup, saves, replays and the GUI, the Gymnasium env, the configuration system, every training entry point, evaluation, run records and reporting, the multi-seed launcher, Vertex/GCS, Docker and CI, and the legacy code in both the game and the RL halves. The previous whole-repo review was [REVIEW_full_2026-09-26.md](REVIEW_full_2026-09-26.md); the most recent review, of logging, diagnostics and reporting in the RL pipeline, is [REVIEW_rl_observability_2026-12-18.md](REVIEW_rl_observability_2026-12-18.md).

Method: a review in twelve areas, each finding reproduced and then independently re-checked before it was acted on. The re-check corrected line references, counts, scope or severity on 88 findings and added 42 findings the first pass had missed. None was refuted. The base is `main` at `8d9b90e`.

| Area | high | medium | low | total | confirmed | confirmed with corrections | found in re-check |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cfg` configuration | 0 | 10 | 7 | 17 | 6 | 8 | 3 |
| `env` Gymnasium env and action spaces | 1 | 7 | 8 | 16 | 4 | 7 | 5 |
| `boot` bootstrap curriculum | 0 | 4 | 10 | 14 | 3 | 8 | 3 |
| `eval` evaluation and model bots | 0 | 9 | 8 | 17 | 8 | 6 | 3 |
| `rep` run records and reporting | 0 | 12 | 5 | 17 | 7 | 7 | 3 |
| `arch` cross-trainer structure (incl. `missed-1`..`5`) | 2 | 16 | 1 | 19 | 8 | 6 | 5 |
| `game` engine, setup, saves, replays | 0 | 9 | 5 | 14 | 3 | 8 | 3 |
| `spf` self-play and feudal trainers | 3 | 10 | 2 | 15 | 4 | 9 | 2 |
| `azbc` AlphaZero and behaviour cloning | 1 | 10 | 7 | 18 | 9 | 5 | 4 |
| `infra` launcher, cloud, Docker, CI | 2 | 3 | 12 | 17 | 7 | 6 | 4 |
| `legrl` legacy RL code | 0 | 5 | 12 | 17 | 5 | 8 | 4 |
| `legapp` legacy game/app code and docs | 0 | 4 | 17 | 21 | 8 | 10 | 3 |
| **Total** | **9** | **99** | **94** | **202** | **72** | **88** | **42** |

By category: 77 bugs, 30 centralization, 22 config drift, 21 architecture, 17 legacy removal, 13 validation, 12 test gaps, 10 dead code.

What the accompanying PR, [kuds/reinforce-tactics#456](https://github.com/kuds/reinforce-tactics/pull/456) (merged as `441617f`), does: 38 commits on `8d9b90e` up to `0fbd904`, then `285edd6`, which adds this document, and three more: fixes for what CI found on the PR (`b46aaaa`), the library version raised from 0.3.3 to 0.3.4 (`71ebf6e`), and cloud-storage tests that no longer depend on how fine file timestamps are (`9f6e764`). The first 26 are the first round: 24 carry its 25 work packages (E1 and E2 share one), one adds the retired-key table and one adds test type annotations. The other 12 came after it: a SIGTERM-handler fix, the second-review fixes, the LLM removal, the third-review fixes, a docs commit and the fixes from the final check. Up to `0fbd904`, 378 files changed, +55,151 / -85,150 lines. Of the deletions, 49,229 lines are the archived sweep configs and 13,591 the eight deleted LLM files. Library and script code (`reinforcetactics/`, `scripts/`) is +13,046 / -12,395 over 110 files; tests are +34,375 / -5,346 over 145 files, with 41 new `tests/test_*.py` files. Outcome over the 202 findings, as the first round left them:

| Outcome | Count |
|---|---:|
| Done | 150 |
| Partly done (remainder listed under [Deferred findings](#deferred-findings)) | 22 |
| Deferred | 27 (6 medium, 21 low) |
| No change needed (keep lists) | 3 |
| Refuted | 0 |

All nine high findings were acted on; three of them (`env-2`, `arch-1`, `spfv-1`) only partly in the first round. The packages that came later finished the remainders of `env-2` and `spfv-1` (FY1, FY2) and `legapp-14` (FY2), most of `legapp-16` (`8123097`, `abf0586`, `0fbd904`) and most of the deferred `cfg-7` (FX1, R3A); they shortened the remainders of `infra-23` (FX2; the reports still do not show `resume_rollbacks`), `boot-9` and `game-3` (FX2, FY2), and the LLM removal made the remainder of `legapp-10` moot. The table above keeps the first round's counts; the appendix and the remainder table note each later change. The branch was then reviewed a second and a third time as a whole, and the third review's fixes were checked once more; see [Second review of the branch](#second-review-of-the-branch) and [Third review of the branch](#third-review-of-the-branch).

The work was split into packages. Package ids are used throughout this document. A1 to Z3 and the retired-key table are the first round. FX1, FX2, FY1 and FZ fixed the second review's findings, and FX1, FX2, FY1 and FY2 the known-open items of that time; FB and FG fixed the second review's behaviour-cloning and game findings; LLM is the removal of the LLM integration; R3A, R3B, R3C1, R3C2 and R3D fixed the third review's findings and were committed together as R3.

| Package | Commit | Subject |
|---|---|---|
| (retired keys) | `1537486` | config: a retired-key table so old run records load after a field is removed |
| B1 | `3040ebb` | Remove legacy save/replay formats and the legacy end-rules override |
| B2 | `7a41bc4` | Delete the constants facade and dead game/app code |
| C1 | `30dd55f` | Fix run-report bugs in run_summary and summarize_seeds |
| C2 | `9bec528` | Add experiments.artifacts and experiments.run_state; rewire the reporting tools |
| A1 | `510917b` | Remove the sweep-config archive, legacy GCE scripts and dead RL helpers |
| A2a | `348340e` | Feudal RL: the autoregressive worker is the only worker |
| Z1 | `adb1e5e` | AlphaZero: keep only the 18-plane observation layout |
| D0a | `a38aebf` | One env factory path and one model/runtime helper module |
| D0b | `76ebe89` | Add rl.cli_config and experiments.run_context; adopt both in train_self_play |
| A2b | `263a005` | train_feudal_rl.py is feudal-only; the flat baseline is a one-stage curriculum |
| E0 | `ff703d5` | Remove the purchase-exploration feature and land the config-side removals |
| E1, E2 | `6e1d710` | Fix bootstrap resume/gate/check-only bugs and evaluation failure paths |
| V1 | `65a0498` | Gym env: seeded generated maps, shaping/discount pairing check, real render frames, contract tests |
| S1 | `8b41095` | Self-play: additive resume budget, opponent pool restored on resume, opponent failures stop the run |
| Z2 | `4200ca0` | AlphaZero: bootstrappable gate, real resume, seeded runs, clean interrupts |
| I1 | `d1fa45f` | Cloud and launcher: GCS failures are reported, launcher races and crashes fixed |
| I2 | `3591ed5` | Remove the legacy CLI trainer; image and Vertex defaults run the starter curriculum |
| P1 | `b1dd838` | Bootstrap path uses the shared artifact, env-mapping and runtime helpers (also carries part of Z3) |
| S2 | `2c37fa5` | Feudal trainer: shared CLI/run helpers, non-collapsing defaults, clean stop and resume |
| V2 | `8c39dbb` | Model bots: turn errors surface, seeded sampling, one action executor |
| Z3 | `502575d` | Behaviour cloning: record demonstrations for the env the curriculum trains in |
| G1 | `6e04b29` | Engine: a vacated half-seized structure heals for every driver |
| G2 | `4862d25` | One GameSetup/new_game factory for every game construction site; setup validation |
| G3 | `67dff18` | One replay game_info writer, one model-bot router, atomic save and replay writers |
| - | `a3e7520` | Tests: type annotations for mypy |
| - | `15998e2` | train_bootstrap: give an in-process caller its SIGTERM handler back |
| FX1 | `7ea6a9a` | Config records: compare and digest what a run reads, across versions |
| FY1 | `12ea292` | Trainers: bounded forced exit, resume follows what the checkpoint recorded |
| FX2 | `6f58735` | Bootstrap resume rolls back to the checkpoint on disk; deterministic tests |
| FY2 | `8a88030` | Evaluation and model bots: second-review fixes |
| FZ | `5cfee30` | MCTS: restore the base temperature-0 rule |
| LLM | `8123097` | Remove the LLM bot integration (owner request, 2026-12-19) |
| FB | `6e23f09` | Behaviour cloning: preflight, honest metrics and records |
| FG | `ec726ce` | Game: drop a dead notebook fallback; test a counter-killed seizer |
| R3 (R3A, R3B, R3C1, R3C2, R3D) | `848fd1e` | Final review fixes: records, usage errors, BC checks, resume, trainers, ladder (the third review's fixes) |
| - | `abf0586` | Docs: complete the docs index, rewrite the tournament output page |
| - | `0fbd904` | Final check fixes: BC compare keys, fetch, launcher cwd, ladder labels |
| - | `285edd6` | Add the full review document |
| - | `b46aaaa` | Fix CI: mypy 2.5 types in two tests, signal order in the forced-exit tests |
| - | `71ebf6e` | Bump the library version to 0.3.4 (owner request) |
| - | `9f6e764` | Give the cloud-storage checkpoint tests their own file times |

The commits are grouped by file, not strictly by package: each changed file was committed once per round, in the commit of the last package that changed it, so a commit can hold earlier packages' edits to its files. For example C1's `run_summary.py` and `summarize_seeds.py` fixes are in `9bec528` (`30dd55f` holds only `experiments/stats.py` and a test), D0b's `train_self_play.py` changes are in `8b41095` with S1's, `3040ebb` deletes A2a's `scripts/ab_feudal_ar.py`, and `65a0498` deletes Z3's `examples/train_with_bc_warmstart.py`. The later rounds were committed the same way, so a file shared between packages went in with the last package that touched it: FX1's `rl/bootstrap.py` changes are in `6f58735` (FX2) and its `train_bootstrap.py` changes in `6e23f09` (FB), and FX2's `docker.yml` filters are in `8123097`. Intermediate commits are therefore not each a tested state. The PR was merged with a merge commit, so they are in main's history: bisect across it with `git bisect start --first-parent`, which steps from `8d9b90e` to `441617f` in one.

---

## The pipeline top to bottom

### 1. Game engine and rules

**Before.** `GameState` and `GameMechanics` implement the rules. When a unit walks off a structure it has half-seized, the structure should return to full HP. The reset was keyed on per-unit move bookkeeping that `end_unit_turn` clears and haste bypasses. The GUI and every rule bot call `end_unit_turn` after each action, so they never got the reset; the RL env and MCTS, which never call it, did, except after haste and, as the second review found, when the seizer died to a counter-attack in the same turn (`game-verify-1`). The same position therefore played a different rule depending on who drove the engine.

**What was wrong.**
- `game-1`: 5 of 84 captured replays diverge, 3 of 40 games are affected, and the damage lasts up to 7 player-turns, making later captures cheaper than the rules say.
- `game-2`: replay and invariant tests never compared structures (owner, HP, regenerating), which is why `game-1` was invisible.
- `game-10`: structure heal amounts existed as engine literals plus a copy in the bot base class.
- `legapp-1`: the `legacy_end_rules` engine override existed only for pre-September-2026 multi-seat replays; no committed artifact used it.
- `legapp-4`, `legapp-6`, `legapp-7`, `legapp-12`, `legapp-15`: a `reinforcetactics/constants.py` facade with no production importer, a 221-line LLM dynamic-prompt generator used only by tests, 53 unused translation keys, six unused `FileIO` methods and about 230 further lines of dead code.

**What the branch changed.**
- G1: `GameState.end_turn` calls `GameMechanics.reset_vacated_structures(grid, units)` before `regenerate_structures`. Every capturable, damaged, non-regenerating, unoccupied tile is restored, whatever the driver. Heal amounts are one table, `rules.STRUCTURE_HEAL_AMOUNTS`. New `tests/helpers/structures.py` snapshots structures in the invariants and replay-determinism tests.
- G1 refreshed `tests/data/bootstrap_ladder.json`: 26,250 games replayed, 63 outcomes changed (11 winner flips, 28 decisive to draw, 24 draw to decisive), 0 errors. All 19 stage-transition verdicts are unchanged, the largest Elo shift is 5 points, and on the starter board two bots tied at Elo 9 swap places. Three win-draw-loss records in `docs/ppo_ladder_update.md` were updated (Corner Points Medium vs Simple 28-13-9 to 29-12-9, and the Corner Points row of the seeds 80000-80024 table 22-16-12 / 39-0-11 to 22-15-13 / 40-0-10); every other number reproduced.
- B1 removed `legacy_end_rules`; B2 removed the facade and the dead code, with the shrink-only counts in `tests/test_logging_conventions.py` lowered to match (`legapp-verify-m1`). The LLM prompt module that `legapp-6` trimmed was later deleted with the whole LLM integration (`8123097`; see [LLM bot integration](#llm-bot-integration)).
- FG (after the second review) added tests for a seizer that walks off a half-seized structure and dies to a counter-attack in the same turn, through the engine and through `StrategyGameEnv` (`game-verify-1`): the structure is restored at the end of the turn, where on `main` it stayed damaged.

Open: the unit-code lists of `game-10` and the wider schema constants of `env-9` (deferred).

### 2. Game setup, saves, replays, GUI

**Before.** Seven call sites built a `GameState`, each loading the map and passing options its own way. Saves had two formats, replays three schemas, and replay `game_info` had two writers.

**What was wrong.**
- `game-3`, `game-4`: invalid `enabled_units`, missing or ragged map files and seat counts that do not fit the map were accepted; failures surfaced late or as `map_data must be a 2D grid of tile codes, got shape ()`.
- `game-5`, `legapp-13`: tournament replays showed "0 turns / Random Map" in Watch Replay, and draws showed as "PNone".
- `game-6`, `legapp-3`: the 8 bundled scenario saves were format v1 with id-less units; replays of games continued from them silently omitted the starting armies.
- `legapp-2`: replay schema v1/v2 playback served only two committed v1 replays, which already diverged (23 and 91 refused actions).
- `game-7`, `legapp-14`: four name-to-bot factories accepted different names; the GUI silently substituted SimpleBot for an unknown name, and checkpoint routing (`.zip`, feudal `.pt`, AlphaZero `.pt`) was written out three times.
- `game-8`: 7 of the 20 maps in `maps/1v1` have no buildings, so New Game and directory tournaments on them produced dead 0-unit games.
- `game-9`: the purchase menu read global `UNIT_DATA`, not the game's `engine_overrides`.
- `game-11`: save and replay writers were non-atomic and reported failure by printing and returning `None`.
- `game-v1`, `legapp-9`: the Docker tournament runner silently dropped a bot with an unknown type.
- `legapp-8`, `legapp-verify-m3`, `infra-28`: from an empty directory, `reinforce-tactics --help` wrote `settings.json` and five directories into the working directory.

**What the branch changed.**
- G2: new pygame-free `reinforcetactics/core/setup.py` (`GameSetup`, `new_game`, `resolve_map_path`, `validate_map`, `is_startable_map`). The GUI, the model picker, the gym env, the tournament runner, the bot ladder, behaviour cloning and AlphaZero all start games through `new_game`. Over 84 captured initial states, all 84 are equal once `map_file` is ignored and 59 are byte-identical; 24 env trajectory cases of 300 steps are identical.
- G3: `serialization.build_replay_game_info` is the one `game_info` writer; replays gain `final_structure_checksum`, and games continued from a log-less save carry `initial_state`, which playback and video export restore. `bot_registry.build_model_bot` is the one model-file router for the GUI, the tournament and the model picker. Save and replay writers are atomic and raise `OSError`.
- B1: save format v1 and replay schemas v1/v2 are removed. The 8 scenario saves were regenerated in format v2; legal-action counts (426/224/184/256/294/508/126/360), units, tiles, gold and grid are identical before and after. Their size grew from 56 KB to 144 KB because they now carry their own terrain.
- B2: `Settings.load()` no longer writes a file, and the CLI parses arguments before loading settings.

Open: `TournamentConfig` has no `fog_of_war` / `engine_overrides`; `legapp-17` (map preview script) is deferred. Done later: the `train_alphazero.py` resume map check builds its game with `new_game` and `bot_ladder.py` builds its model bots through `build_model_bot` (both FY2); `examples/llm_bot_demo.py` was deleted with the LLM integration.

### 3. Gymnasium env and action spaces

**Before.** `StrategyGameEnv` offers `multi_discrete` (six factored heads with per-dimension masks) and `flat_discrete` (an exact table of legal actions). Env keyword arguments were forwarded by hand through about 19 parameter lists across factories and trainers.

**What was wrong.**
- `env-2` (high): with `map_file: null`, train workers and the eval env each got a different generated map, and `--seed` did not control them.
- `env-6`: `multi_discrete` was still the default and the "recommended" config. Early in training 55.6% of MaskablePPO steps (1,708 of 3,072) were invalid on `multi_discrete`, against 0% on `flat_discrete`. In the September runs, 58 flat runs reached up to 20 stages and 14 multi runs cleared none ([REVIEW_full_2026-09-26.md](REVIEW_full_2026-09-26.md) section 0).
- `env-1`, `cfg-3`, `arch-10`: the hand-written env-kwargs lists had drifted; `map_seed` did not reach the vec and self-play factories.
- `env-3`: `env.per_turn_potential` and `ppo.turn_discounting` are only correct together, and nothing checked the pairing.
- `env-4`: `render()` in `rgb_array` mode returned a stale blank frame; human mode never flipped the display.
- `env-8`: `validate_action_mask` raised `IndexError` on every env the factories return and never checked `create_unit`.
- `env-10`, `env-verify-5`: a dead `hierarchical` action space; unknown action types were free valid no-ops; a catch-all in `execute_game_action` turned engine exceptions into ordinary -10 invalid actions.
- `env-verify-2`: a self-play opponent factory that raised was swallowed and the episode ran with no opponent.
- `env-7`: `check_env` was never run and nothing fuzzed mask soundness or reward accounting.

**What the branch changed.**
- D0a: `EnvConfig.to_env_kwargs` is the one config-to-env mapping, guarded by a test that fails when an env parameter or config field is added without a decision. `rl/masking.py` has one construction path (`build_env`, `make_env_fn`, `build_vec_env`, `check_env_kwargs`); unknown keywords are rejected by name in the caller's process. `validate_action_mask` is an exact checker for both action spaces.
- V1: workers of a pool share one map seeded from the pool seed when there is no map file, and the seed is stored in `policy_env_settings`. `TrainingConfig.validate` enforces the shaping/discount pairing. `rgb_array` returns a drawn board frame. The `hierarchical` space is gone; wrong-shaped actions raise; engine exceptions propagate. New `tests/test_env_contract.py` (43 tests, plus 120 slow-marked tests over all 20 maps).
- S1: a raising self-play opponent factory now fails `reset`.
- A2b, S1: `configs/ppo/maskable_ppo.yaml`, the last shipped PPO config on `multi_discrete` apart from `skirmish_bc_selfplay.yaml`, is now a `flat_discrete` curriculum, and the self-play CLI defaults to `flat_discrete`. V1 rewrote the masking docstrings that showed the `multi_discrete` default without comment, and I2 deleted `examples/train_with_action_masking.py`.

Evidence that pinned-map training did not move: 24 cases (first and last stage of `bootstrap.yaml` and `bootstrap_phase_b.yaml`, both action spaces, two seeds, seat and fog variants), 300 steps each, hashing observations, masks, rewards and done flags, are bit-identical before and after. 14,400 random steps over 6 maps raised no engine exception.

Open: the library default is still `multi_discrete` (`EnvConfig.action_space_type` in `reinforcetactics/rl/config.py:102`, and `StrategyGameEnv`), as the re-check advised. The rest of `env-2` was done later: without a map file every env of a self-play or feudal run, the eval env included, plays the run's one generated map (FY1; a resume keeps the checkpoint's map, for feudal since R3C1), and `rl/saved_policy.py` keeps a recorded map seed (FY2).

### 4. Configuration

**Before.** `TrainingConfig` dataclasses loaded from YAML with `extends`. Each trainer had its own argparse block mapped onto the dataclasses, and `--strict` reported config fields a trainer does not read.

**What was wrong.**
- `cfg-1`, `spf-8`: argparse defaults disagreed with the dataclass defaults, so adding `--config` with an empty file silently changed 12 settings in the self-play trainer, and several in feudal.
- `cfg-2`: every trainer re-implemented the argv-to-validated-config block.
- `cfg-9`, `cfg-10`, `cfgv-2`: explicit flags the selected mode never reads were accepted silently; AlphaZero `--resume` ignored hyperparameter flags and reset the iteration budget to argparse defaults.
- `cfg-6`: `train_bootstrap.py --check-only` printed "Config OK" for configs that crash at run start.
- `cfg-13`: `run_seeds` always passed `--device`, overriding the config's `ppo.device`.
- `cfg-7`: three different definitions of which fields matter: `--strict` uses `CONSUMED_CONFIG_FIELDS`, while the resume check and the seed-group digest compare the whole default-expanded `to_dict()`.
- `legrl-1`: `configs/ppo/bootstrap_sweep/` held 59 YAMLs (49,229 lines) that no longer reproduce what ran.
- `legrl-3`, `legrl-9`, `legrl-v1`, `legrl-2`: config fields with no effect or a harmful one (`ppo.purchase_explore_eps`, `logging.tensorboard`, `ppo.use_action_masking`, `feudal.autoregressive_worker`).
- `legrl-v2`: recorded configs reject unknown keys, so every field removal needed one mechanism to keep old run directories loadable.

**What the branch changed.**
- `1537486`: `reinforcetactics/experiments/retired_config.py` (`RETIRED_CONFIG_KEYS`). Each removed field has an inert value or `ANY_VALUE`; old records with it still load and anything else fails with a hint. Entries: `ppo.purchase_explore_eps`, stage `purchase_explore_eps`, `ppo.use_action_masking`, `feudal.autoregressive_worker`, `logging.tensorboard`.
- D0b: `reinforcetactics/rl/cli_config.py` (`resolve_cli_config`, `parse_set_items`). Option defaults come from the dataclasses plus a `BASE_DEFAULTS` table that each trainer script declares; the ignored-field check runs on the file-only config. Adopted by self-play (D0b), feudal (S2) and AlphaZero (Z2). `train_bootstrap.py` uses only `parse_set_items`.
- E1: `bootstrap.preflight_config` makes `--check-only` fail for a bad device, policy class, extractor, oversized seed or zero stages, and creates nothing on disk.
- A1, A2a, A2b, E0: the sweep archive, `ppo_baseline.yaml` and the four dead fields are removed. `configs/ppo/maskable_ppo.yaml` is now a one-stage curriculum that extends `bootstrap.yaml`.
- C1, P1: the launcher passes no `--device` unless asked, and `ppo.device` is recorded as given.

Open: the rest of `cfg-7` (next step 1). Its main part was the root of the three high findings of the second review: defaults changed in config sections the curriculum runner never reads (`feudal`, `self_play`, `alphazero`), and the resume check, the seed-group digest and the replicate check counted them as a config difference. FX1 and R3A fixed that part; see [Second review of the branch](#second-review-of-the-branch). `cfg-14` (shared MDP base YAML) is deferred.

### 5. Training entry points

Five trainers exist: the bootstrap curriculum (`scripts/train/train_bootstrap.py` over `reinforcetactics/rl/bootstrap.py`), self-play (`train_self_play.py`), feudal (`train_feudal_rl.py`), AlphaZero (`train_alphazero.py`) and the behaviour-cloning warm-start builder (`scripts/build_bc_warmstart.py`). Line counts, `main` to `0fbd904`: `bootstrap.py` 3,192 to 3,449; `train_bootstrap.py` 816 to 1,107; `train_self_play.py` 966 to 1,248; `train_feudal_rl.py` 1,039 to 1,144; `train_alphazero.py` 354 to 542.

**Shared run contract (`arch-1` to `arch-4`, `arch-9` to `arch-11`).** Only bootstrap had a run lock, provenance, an end status and meaningful exit codes. Feudal and AlphaZero exited 0 with "Training complete" after SIGTERM; self-play died with nothing saved. Self-play and feudal named run directories by the second with `exist_ok=True`, and AlphaZero had no per-run directory. Two runs with the same `--seed` ended with final weights differing by up to 0.905 (flat MaskablePPO baseline) and 0.669 (AlphaZero). Device resolution had four copies and only bootstrap could limit torch threads, so the other trainers used 2-3x the CPU for the same wall time (feudal, 1,024 steps: 32.3 s of CPU time at the default thread count against 10.6 s at one thread, about 10 s of wall time either way).
- D0a: `reinforcetactics/rl/runtime.py` (`resolve_device`, `limit_torch_threads`, `seed_everything`, `resolve_policy_kwargs`, `ppo_class`, `build_ppo`).
- D0b: `reinforcetactics/experiments/run_context.py` (`RunContext`, `new_run_dir`): unique UTC run directory, lock, run log, `config.json` with provenance written at start, SIGTERM/SIGINT as a stop flag, `run_status.json` at the end, exit code 0 / 1 / 128+signal. Adopted by self-play, feudal and AlphaZero. Bootstrap keeps its own equivalent.

**Bootstrap curriculum.**
- Wrong: `boot-1` a forced resume silently kept the checkpoint's hyperparameters while the record claimed the new ones; `boot-3` `resolved_config.yaml`, which resume depends on, was written three different ways; `boot-5`, `boot-v1`, `boot-v2` a stalled resume passed `--check-only`, a fresh start over an existing run trained over it, and a missing warm-start file broke resume although resume never reads it; `boot-7`, `boot-8`, `rep-10` gate and run-record miscounts.
- Changed: E1 fixed all of these (forced resume re-applies `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `clip_range`, `vf_coef`, `max_grad_norm` and the seed; a different `ppo.policy` is refused). P1 moved the production path onto the shared helpers and deleted the private copies. E0 removed purchase exploration. I2 made the matplotlib import lazy (`infra-v2`).
- Evidence: P1's two-stage proof run differs from main in 32 places, all of them 8 trailing newlines and 24 key-order changes; model weights, eval rows, CSVs and `resolved_config.yaml` are identical, and resume works across versions in both directions. E1: a run started on the old tree, SIGKILLed mid-stage and resumed with the new code completed with the same eval steps as an uninterrupted run.

**Self-play.**
- Wrong: `spf-4` resume restarted the opponent pool and mis-recorded steps; `spf-5` SIGTERM killed the run with nothing saved; `spf-8` defaults flipped with `--config`; `missed-1` the resume budget meant something different in every trainer.
- Changed: D0b adopted `resolve_cli_config` and `RunContext`. S1 kept `--total-timesteps` with `--resume-from` additive (an absolute target was tried in D0b and reverted, because it broke the documented bootstrap-to-self-play hand-off) and documented it; restored the opponent pool from the checkpoint's run directory; changed the pool gate default from 0.55 to 0.0 and the `--action-space` default to `flat_discrete`; opponent load or predict failures now stop the run.
- Evidence: initial weights, two rollouts and final weights are byte-identical to main for seed 7 (flat, pool) and seed 11 (mixed, `multi_discrete`).

**Feudal.**
- Wrong: `spf-1` (high) the default `reward_scale=1.0` collapsed worker entropy from 1.129 to 0.051 within two updates; `spf-2` (high) the self-play opponent made 0 valid actions out of 159 and played under different env settings; `spfv-1` (high) deterministic evaluation of the 6-head worker repeated one illegal action until `max_steps` (600 of 600 eval steps invalid; the shipped config's eval line was exactly max_steps x the invalid penalty), and fresh `multi_discrete` MaskablePPO did the same on 2 of 3 seeds; `spf-3`, `legrl-v1` the default `--mode flat` was an unmasked flat-PPO baseline; `legrl-2` the legacy 6-head worker was still the default.
- Changed: A2a made the autoregressive worker the only one; A2b made the script feudal-only; S2 rewrote it onto `resolve_cli_config`, `RunContext` and `build_env`, set `reward_scale` 0.001 and `intrinsic_reward_scale` 0.1, replaced the opponent factory with a `SnapshotPool` of sampling `ModelBot`s under the learner's env settings, and stops at the next env step on a signal.
- Evidence: a default run has a 0.0 invalid-action rate on every update, worker entropy 1.67-2.05 and value loss about 1 (19,863 at the old scales); a stop takes 1.95 s; at the old scales the final weights are bit-identical to those of the script before S2's rewrite.

**AlphaZero.**
- Wrong: `azbc-1` (high) untrained self-play is all truncated draws, an all-draw arena scores 0.5 < 0.55 and reverts the network to its initial weights, so training cannot start; `azbc-3`, `missed-3` resume dropped the replay buffer and reset run-length settings; `azbc-9` `--seed` did not reproduce a run; `azbcv-m3` a signal was only honoured at the end of an iteration; `legrl-5` net and MCTS defaulted to the legacy 10-plane layout.
- Changed: Z1 kept only the 18-plane layout. Z2 added `gate_mode` (default `promote`), `eval_games: 0`, opt-in `truncation_value: material`, a saved and restored `replay_buffer.npz`, derived seeds for every random stream, `should_stop` polled per action and batch, and per-run directories. Z2 also made greedy MCTS selection take the most-visited edge (`azbc-7`); FZ restored `main`'s rule after the second review measured the new one as weaker (`envbots-1`), so greedy play is unchanged from `main`.
- Evidence: a stop takes 0.2 s and exits 143; a stopped and resumed run ends with weights identical to an uninterrupted same-seed run; two same-seed runs give identical weights and a byte-identical buffer file. No run has shown that AlphaZero learns.

**Behaviour cloning.**
- Wrong: `azbc-2` demonstrations were seat-1 only while the curriculum trains `agent_seat: random` (accuracy 0.826 on seat 1 against 0.658 on seat 2); `azbcv-m1` on the documented `bootstrap.yaml` path 18% of flat labels indexed a different action, because the scenario roster was not the curriculum's; `azbcv-m4` 110 episodes gave 4 unique games; `cfg-8`, `arch-12`, `azbc-6`, `legrl-v3` `scripts/build_bc_warmstart.py` was a drifted copy of the library builder that could build a mismatched checkpoint.
- Changed: A1 made the script a thin CLI over `imitation.build_bc_warmstart_for_config`. Z3 records demonstrations with the config's roster and seats, refuses a roster, fog or grid mismatch before any episode, keeps episode/seat/scenario per row with a 10% held-out split, and reports a real action-type accuracy for flat builds.
- Evidence (scaled-down builds, scored on fresh demonstrations labelled for the training env): on `bootstrap.yaml` exact accuracy 0.190 to 0.308, action-type accuracy 0.474 to 0.580, end_turn recall 0.468 to 0.999.

Open: `arch-7`, `spf-11`, `spf-12` (training loops still live in scripts and notebooks), `boot-4`, `boot-6`, `boot-10`, `boot-v3`, `arch-13`; AlphaZero `truncation_value` still defaults to `zero`.

### 6. Evaluation

**Before.** The curriculum gate, screening, confirmation and sanity evals run through `rl/evaluation.py` and an eval worker pool; post-hoc evaluation runs through `scripts/eval/evaluate_checkpoint.py`, `scripts/eval_agent.py` and `rl/saved_policy.py`; bot-vs-bot numbers come from `scripts/eval/bot_ladder.py` and the tournament runner through `ModelBot` and `AlphaZeroBot`.

**What was wrong.**
- `eval-r01`: `ModelBot` and `AlphaZeroBot` swallowed every turn exception, so the ladder and tournaments recorded clean results for a crashing model.
- `eval-r02`: a worker exception or death surfaced as a bare `BrokenPipeError`, and a stuck worker hung training forever.
- `eval-r03`: saved-policy evaluation silently played a different game from the one the policy was trained and gated on.
- `eval-r04`, `eval-r05`, `eval-r07`: the confirmation eval left the seeded sampling path (its result depended on `n_eval_envs`); screening overwrote its own traces and replays; value MAE compared a discounted V(s0) with the undiscounted return.
- `eval-r06`, `eval-v01`, `eval-v02`, `eval-v03`: stochastic `ModelBot` sampled from the unseeded global stream; it played a checkpoint on a board with a different roster and turn clock without a warning; `ladder.json` did not record which checkpoint was played; an "unlimited" checkpoint was capped at 50 actions per turn.
- `eval-r09`, `eval-r10`, `eval-r11`: the 100-episode final sanity eval was printed and thrown away; three Wilson implementations; `ModelBot` carried a 210-line copy of the env's action executor.

**What the branch changed.**
- E2: `EvalWorkerError` naming the worker with its traceback or exit code, and a 1,800 s per-command timeout; a bare policy copy uses the per-episode seeded path; screened file indices continue after the screen block; value MAE uses the discounted return and says so in `policy_health.value_target`; `<run>/sanity_eval.json`; one Wilson and paired-seat implementation in `experiments/stats.py` for the gate, checkpoint eval and reports (`bot_ladder.py` keeps its own `wilson` and `wilson_paired_seats`); `evaluate_saved_policy` reports and warns on setting drift.
- V2: turn errors are counted and turn a ladder or tournament game into an errored game; `ModelBot(seed=...)` samples from its own generator; `gym_env.execute_game_action` is shared by the env and `ModelBot`; board mismatches warn; `ladder.json` gains `meta.models` with path and sha256.
- Evidence: the Wilson change was compared on 247,005 cases with 0 mismatches. Old and new `ModelBot` chose identical greedy actions over 7,148 actions in 64 games; before the executor copy was deleted it was compared with `env.step` on 9,600 actions with zero validity or state mismatches.

Open: `eval-r08`, `eval-r12`, `eval-r14` deferred. Done later by FY2: `evaluation._predict_step` reads sb3_contrib's `distributions`, so stochastic `multi_discrete` MaskablePPO eval uses the per-episode generator, and a deterministic eval samples the step after an action the env rejected from the masked distribution (counted in `resampled_actions`), which ends the `multi_discrete` MaskablePPO deadlock (rest of `spfv-1`; a fresh policy that hit `max_steps` in every episode now ends them in about 12 steps).

### 7. Run records, reporting and analytics

**Before.** A bootstrap run directory holds `resolved_config.yaml`, `run_manifest.json`, `run_status.json`, per-stage `config.json`, `eval_results.jsonl` and `train_metrics.csv`. `experiments/run_summary.py` and `scripts/eval/summarize_seeds.py` build the seed-group report, `experiments/seed_runs.py` and `scripts/train/run_seeds.py status` show launcher state, and `notebooks/bootstrap_run_analysis.ipynb` builds its own tables.

**What was wrong.**
- `rep-1`, `rep-2`: six run-outcome classifiers disagreed on the same run directory, and `report.md` and the notebook CSV classified the same stage differently.
- `rep-3`, `rep-5`: three reader copies with three error policies; two `train_metrics.csv` parsers; a NaN/inf training divergence was hidden.
- `rep-4`: one NaN in an eval row crashed `summarize_seeds` after 5 of its 6 files were written.
- `rep-6`, `repv-1`: seeds in the group manifest without a run directory vanished from the report; `--glob '<root>/*'` added `_groups` as a phantom aborted seed.
- `rep-7`, `rep-8`, `repv-2`: mixed interval methods in one row; the legacy steps fallback undercounted by one eval interval, giving up to 2x `steps_ratio` artifacts; step counts rounded to 6 significant digits.
- `rep-14`: analytics tests read hand-mirrored fixtures that had drifted from what the trainer writes.

**What the branch changed.**
- C1 fixed `rep-4` to `rep-8`, `repv-1` and `repv-2`: non-finite values become `null` with a `nonfinite_value` flag, all six files are rendered before any is written, missing seeds are named (`--require-all-seeds` exits 1), and floats are written exactly or to 12 significant digits.
- C2: `reinforcetactics/experiments/artifacts.py` (`read_json` / `read_jsonl` / `read_yaml` with a required `on_error` policy, `ReadIssue`, `ArtifactError`, atomic writers, `TRAIN_METRICS_COLUMNS`, `END_REASONS`, `REWARD_COMPONENTS`) and `reinforcetactics/experiments/run_state.py` (`classify_run`, `stage_outcome`, `BC_PENDING_MARKER`). The report, the notebook, the launcher and `run_seeds.py status` give one answer per run and stage; a torn record is named instead of aborting the report.
- P1 moved `bootstrap.py`, `callbacks.py`, `evaluation.py`, `saved_policy.py`, `checkpoint_eval.py` and `train_bootstrap.py` onto the shared readers and writers, and added `policy_value_target` and a `value_target_mixed` flag for runs that mix old and new value-MAE rows.

Open: `rep-9`, `rep-11`, `rep-12`, `rep-13` deferred. Rest of `boot-9`: `cloud/storage.py`'s download, `utils/run_config.py`, the feudal checkpoint save, the self-play opponent-pool copy and self-play's `evaluations.npz` still hand-roll the `.partial` rename. `cloud/storage.py` imports the shared `PARTIAL_SUFFIX` since FY2, and `policy_summary.json` is written atomically since FX2.

### 8. Multi-seed launcher, Vertex/GCS, Docker, CI

**Before.** `scripts/train/run_seeds.py` launches a seed group locally or on Vertex through `scripts/cloud/submit_vertex_job.sh`; `scripts/cloud/vertex_train.py` wraps the training command in the container and syncs the run directory to GCS. The root `Dockerfile` builds the training image; `.github/workflows/python-package.yml` is the only code CI job.

**What was wrong.**
- `infra-21` (high): the Dockerfile upgraded Debian-installed pip and setuptools on Ubuntu 24.04, which very likely fails, and no CI job built either image.
- `infra-22` (high): GCS failures were silent end to end: a job could exit 0 with 0 objects stored, a failed restore started a fresh run, and `run_seeds fetch` exited 0 when nothing arrived.
- `infra-23`: a cut-short sync could leave the bucket's `run_manifest.json` ahead of `<stage>/latest.zip` (manifest at 6,400 steps against a 3,072-step zip), and resume accepted it.
- `infra-24`, `infra-25`, `infra-26`: two launchers on one group double-launched seeds; a child that could not start crashed the launcher and orphaned running seeds; unknown Vertex job states were reported with exit 0.
- `infra-27`: both training notebooks called `bot_ladder.py` with flags that do not exist.
- `infra-31`, `infra-v1`, `infra-v2`: the image shipped without `assets/`; the GCS mirror never deleted, so a stale `bc_warmstart.pending` blocked resume after preemption; the base install could not run the bootstrap trainer without matplotlib.
- `arch-8`, `game-v2`, `env-verify-3`, `cfg-11`: the image's default command and the README quick start were the legacy `main.py --mode train` trainer: unmasked, unseeded, shaping zeroed, no SIGTERM handling (DQN started at 98.8% invalid actions).
- `legrl-6`, `infra-29`: four legacy GCE and one-off shell scripts, one of which deleted VMs by name pattern.

**What the branch changed.**
- I1: `storage` returns a `SyncResult`; `vertex_train.py` exits 2 for an unusable destination before the command starts, 1 for a failed restore, and 74 when the command exited 0 but files stayed unstored after a retry. `run_manifest.json` is uploaded last and held back when its run directory is incomplete. A per-group launcher lock, a failed child start recorded as a failed seed, validated `--cpu-sets`, exit 1 for unknown job states. The Dockerfile installs into `/opt/venv`, `assets/` ship, and `.github/workflows/docker.yml` builds both images. `tests/test_documented_commands.py` parses 64 documented `python scripts/...` commands against each script's argparse (R3D later added the docs-site, `examples/`, `docker/` and `benchmarks/` sources and checks of `--config` paths and `--set` keys).
- I2: `--mode train` is removed. The Dockerfile `CMD`, `vertex_train.py`'s default and `submit_vertex_job.sh`'s default all run `python3 scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml`, kept equal by a test. The mirror deletes objects whose local file the run removed.
- A1 deleted the GCE scripts.

Open: shell and Dockerfile lint in CI (rest of `infra-32`), `infra-30`, `infra-33`, `arch-13`. The trainer side of `infra-23` was done later by FX2: `_plan_resume` reads the step `latest.zip` holds and, when the manifest is ahead of it, resumes from the checkpoint, measures the dropped evals again and records `resume_rollbacks`. `run_seeds.py status --jobs` still exits 0 for a job in `JOB_STATE_FAILED` (`infra-26` was done in its narrow scope). No real docker build, GCS, Vertex or gcloud call was made; see [Verification](#verification).

---

## Is there a better way to set up the game and the RL pipeline?

Yes. Before this branch every trainer built its own config from argv, its own env kwargs, its own model and device, its own run directory and records, and its own signal handling; every reader of those records had its own parser and classifier; and the game was constructed in seven ways. Most bugs in this review are two copies of the same thing that drifted. The target is one path through each layer:

```text
YAML (extends) -> TrainingConfig -> rl.cli_config.resolve_cli_config (flags, --set, --strict)
                                         |
        +--------------------------------+------------------------------+
        |                                |                              |
EnvConfig.to_env_kwargs          rl.runtime                     RunContext (run dir, lock,
  -> masking.build_env /           build_ppo, resolve_device,     provenance, signals,
     build_vec_env                 seed_everything,               run_status.json, exit codes)
  -> core.setup.new_game           limit_torch_threads                  |
        |                                |                              |
        +-------------> run_<trainer>(cfg, run_dir, ctx) <--------------+
                                         |
                  experiments.artifacts (atomic writes, lenient reads, schema constants)
                                         |
        experiments.run_state.classify_run -> run_summary / summarize_seeds / run_seeds status
```

Alongside it: one game-setup factory (`core.setup.new_game`) for every driver, one bot registry (`bot_registry`, with `build_model_bot` for checkpoints), one retired-keys table for every config field removal, one definition of the material config fields, and `flat_discrete` as the default action space. The case for the last is the `env-6` numbers above: 55.6% invalid early MaskablePPO steps on `multi_discrete` against 0% on `flat_discrete`, and 58 flat runs reaching up to 20 stages against 14 multi runs clearing none.

What the branch built:

| Layer | State at `0fbd904` |
|---|---|
| One config | `resolve_cli_config` with declared `BASE_DEFAULTS`, used by self-play, feudal and AlphaZero. `train_bootstrap.py` keeps its own parser and uses `parse_set_items`. Retired-keys table in place. For the curriculum runner, `CONSUMED_CONFIG_FIELDS` now drives `--strict`, the resume check and the group digest, and the replicate check's ignore lists are held to it by a test (`cfg-7`, FX1, R3A). |
| One env factory | `EnvConfig.to_env_kwargs` plus `masking.build_env` / `build_vec_env`, used by bootstrap (P1), self-play, feudal and BC (through the curriculum's own `make_stage_env`). |
| One runtime/model builder | `rl/runtime.py`, used by every trainer; bootstrap's `_default_model_factory` is `build_ppo`. The model cell of `notebooks/ppo_training.ipynb` still builds the model by hand (rest of `arch-9`). |
| One run contract | `RunContext`, used by self-play, feudal and AlphaZero. Bootstrap keeps its own lock, provenance, status and exit codes. |
| One artifact layer | `experiments/artifacts.py`, used by reporting and the bootstrap path; `cloud/storage.py` imports its `PARTIAL_SUFFIX`. Five writers still hand-roll the `.partial` rename (rest of `boot-9`, listed in section 7). |
| One reporting layer | `run_state.classify_run`, used by the report, the notebook, the launcher and `--resume-if-exists`. The launcher is still bootstrap-only (`seed_runs.TRAIN_SCRIPT`). |
| One game-setup factory | `core.setup.new_game` at every listed site, including the AlphaZero resume map check since FY2 (the LLM demo was deleted with the LLM integration). |
| One bot registry | `build_model_bot` (with `load_model_file`) for the GUI, the tournament, the model picker and, since FY2, `bot_ladder.py`. |
| `flat_discrete` default | Shipped curriculum configs and the self-play CLI. The library default is still `multi_discrete`; feudal requires `multi_discrete`; `skirmish_bc_selfplay.yaml` keeps it. |

Ranked next steps, from the deferred findings:

1. **One material-fields definition (`cfg-7`), the rest.**
   - Problem: `--strict` used the fields a trainer reads, while the resume check, the seed-group digest and the replicate check compared the whole default-expanded config. Any default change in a section the curriculum runner never reads made an unchanged run look different; that was the second review's three high findings.
   - Done after the second review (FX1, R3A): `bootstrap.consumed_config` selects `CONSUMED_CONFIG_FIELDS` from a config through the new `rl.config.select_config_fields`. The resume check compares it (`RESUME_NONMATERIAL_PATHS` is now only `ppo.device`) and `seed_group.json` digests it, versioned as `config_digest_scheme: 2`; a group recorded before the scheme is checked against a started seed's `resolved_config.yaml` and its digest re-recorded. The replicate check skips the unread sections and fields (`REPLICATE_UNREAD_SECTIONS`, `REPLICATE_IGNORED`), which `tests/test_cross_version_records.py` holds to `CONSUMED_CONFIG_FIELDS` field by field. `--strict` already used `CONSUMED_CONFIG_FIELDS`.
   - Left: the replicate check's lists are a second spelling kept equal by a test, because `experiments/run_summary.py` does not import `reinforcetactics.rl`; `--resume RUN --set <unread key> --strict` is not reported as an ignored field; self-play, feudal and AlphaZero have their own consumed-field functions but no resume check or group digest (they would come with item 2).
   - Effort: S for what is left.
2. **A launcher and run-state tooling for every trainer (`arch-13`).**
   - Problem: `seed_runs.TRAIN_SCRIPT` is `scripts/train/train_bootstrap.py`, `classify_run` knows only curriculum statuses, and the launcher depends on flags only bootstrap has.
   - Proposal: `run_seeds.py --trainer {bootstrap,self_play,feudal,alphazero}`; `classify_run` accepts the generic `RunContext` statuses; `--resume-if-exists` on the other trainers, with one stated meaning of the resume budget (today self-play is additive, feudal is a target total and AlphaZero `--iterations` is a total).
   - Effort: M.
   - Why not here: it depended on `arch-1` to `arch-3`, which this branch delivers; it is now unblocked.
3. **Training loops in the library (`arch-7`, `spf-11`, `spf-12`).**
   - Problem: the self-play and feudal loops live in scripts and are re-implemented in notebooks (`ppo_training.ipynb`; a 181-line loop in `feudal_rl_training.ipynb`).
   - Proposal: `run_<x>(cfg, run_dir, ctx)` in the library for every trainer, scripts and notebooks as thin callers; a `FeudalTrainer` class; self-play as a curriculum stage kind (`opponent: self`) so it inherits promotion gates, resume and paired-seat eval.
   - Effort: L.
   - Why not here: too large and risky alongside the bug fixes; stage resume would need to learn pool state, and dedicated tests drive the scripts' `main` and `parse_args`.
4. **Bootstrap structure and continuation (`boot-10`, `boot-6`, `boot-v3`).**
   - Problem: `bootstrap.py` is 3,449 lines; the manifest `current` schema is spelled out independently at its write and read sites; a stalled run can only be continued by hand-writing a config; a fixed-budget stage is reported as a stall (exit 3).
   - Proposal: split `bootstrap.py` by pure moves and type the manifest schema; `--continue-from RUN_DIR [--from-stage NAME]`; a per-stage `promotion: none`.
   - Effort: L, M, M.
   - Why not here: a move-only split conflicts with every other change to that file; continuation needs decisions on the handoff checkpoint and which counters restart.
5. **Make `flat_discrete` the library default (rest of `env-6`).**
   - Problem: `EnvConfig.action_space_type` and `StrategyGameEnv` still default to `multi_discrete`, so a bare env, a config that omits the field and every example get the space that measured 55.6% invalid early steps.
   - Proposal: flip both defaults; keep `multi_discrete` stated explicitly in the feudal and `skirmish_bc_selfplay.yaml` configs; check that recorded configs state the field.
   - Effort: S to M.
   - Why not here: the re-check advised keeping code defaults in this PR; it changes every bare constructor and the tests that rely on it.
6. **Reward scale A/B (`boot-4`).**
   - Problem: no reward normalisation with terminal rewards of +-50/80, `vf_coef` 0.5 and `max_grad_norm` 0.5; on a tiny model the value gradient dominated the shared trunk.
   - Proposal: a stateless `ppo.reward_scale` (default 1.0) applied to training envs only, then an A/B on `bootstrap_validation.yaml`.
   - Effort: M, plus training compute.
   - Why not here: it needs compute, and the wrapper must pass masks and `is_turn_end` infos through.
7. **One schema module (`env-9`).**
   - Problem: action types, unit letters and tile codes are defined in 4-10 places.
   - Proposal: a stdlib-only `reinforcetactics/schema.py`, old names re-exported. `END_REASONS` and `REWARD_COMPONENTS` already moved to `experiments/artifacts.py`.
   - Effort: M.
   - Why not here: it touches many files for a low-severity item.
8. **Shared MDP base YAML (`cfg-14`).**
   - Problem: `bootstrap_validation.yaml` and `self_play.yaml` hand-copy `bootstrap.yaml`'s env and PPO blocks.
   - Proposal: `extends` a shared base; assert `load_config(new).to_dict() == load_config(old).to_dict()`.
   - Effort: S.
   - Why not here: it changes seed-group digests for in-flight groups (see item 1), and the config copy in a run directory stops being self-contained.
9. **One eval aggregation and one bot-vs-bot loop (`eval-r08`, `eval-r12`).**
   - Problem: serial loop, vec loop and a 255-line `merge_eval_results`; the bot-vs-bot loop exists three times with different stall and error policies.
   - Proposal: aggregate concatenated records; `game/match.py` with `play_match`.
   - Effort: M each.
   - Why not here: aggregation was not identical (float diagnostics differ by up to about 4e-16 relative) and needs screening tests rewritten; `play_match` is a cross-module refactor for a low-severity item.
10. **Reporting statistics (`rep-9`, `rep-12`, `rep-13`, `rep-11`).**
    - Problem: tournament standings are ranked by order-dependent incremental Elo (the losing bot of a 12-8 match can rank first); the ladder scores unfinished games as draws; across-seed t-intervals leave [0, 1] and steps-to-promote ignores censored seeds.
    - Proposal: rank by Bradley-Terry with an errors column; a `GameRecord.counted` rule; label or drop t-intervals for bounded rates at small n and a censored median.
    - Effort: S to M each.
    - Why not here: they change published numbers and were outside the packages' scope.
11. **AlphaZero memory and policy head (`azbc-11`, `azbc-12`).**
    - Problem: about 98 KiB per replay example on 20x20 (9.4 GiB at the default capacity); 71% of states have several legal actions on one policy index.
    - Proposal: compact examples expanded per batch; a source-aware policy head.
    - Effort: M, L.
    - Why not here: checkpoint-format change and an A/B run, for a trainer not yet shown to learn.
12. **Entry points inside the package (`infra-33`).**
    - Problem: at the base commit, 12 non-test files prepended the repo root to `sys.path` and 22 test files loaded scripts by file path (this branch adds more of the latter), and `seed_runs` shells out to a repo-relative script.
    - Proposal: `reinforcetactics/entrypoints/*` with `main(argv) -> int`, `scripts/**` as shims.
    - Effort: L.
    - Why not here: it touches every trainer, the Dockerfile entrypoint and path-keyed test counts.
13. **Image provenance (`infra-30`).**
    - Problem: `TAG` defaults to `latest` and the build uploads a dirty tree.
    - Proposal: tag by commit, refuse a dirty tree unless allowed, pass `RT_GIT_COMMIT` as a build arg.
    - Effort: M.
    - Why not here: none of it can be exercised without Cloud Build.
14. **Smaller items.** `legrl-4`, the rest of `legrl-8`, `legrl-12` (after the validation run), `legapp-17`, `eval-r14`, and moving the superseded reviews out of `docs/` (the rest of `legapp-16`, kept for the owner to decide). See the table below.

---

## Breaking changes and removals

Every package's behaviour changes, merged. "Use instead" is given where there is a replacement.

### Removed files, scripts and configs

| Removed | Use instead |
|---|---|
| `configs/ppo/bootstrap_sweep/` (59 YAMLs, 49,229 lines) | `git show 8d9b90e:configs/ppo/bootstrap_sweep/<file>`. `train_bootstrap.py --config configs/ppo/bootstrap_sweep/...` no longer works. |
| `configs/ppo/ppo_baseline.yaml` (the feudal script's unmasked PPO baseline) | No replacement; for a flat MaskablePPO run use `train_bootstrap.py --config configs/ppo/maskable_ppo.yaml`. |
| `examples/train_with_action_masking.py` | `scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml`; `main.py --mode evaluate [--render]` to evaluate or watch. |
| `examples/train_with_bc_warmstart.py` | `scripts/build_bc_warmstart.py --curriculum-config <config> --scenarios <scenarios>`. |
| `reinforcetactics/constants.py` | `reinforcetactics.rules` for rule names, `reinforcetactics.ui.assets` for art. |
| `reinforcetactics/rl/purchase_exploration.py` | None; the feature is removed. |
| `scripts/ab_feudal_ar.py` | None; only one feudal worker remains. |
| `scripts/gcp_launch.sh`, `scripts/monitor_training.sh`, `scripts/stop_training.sh`, `scripts/experiment_a_setup.sh` | The Vertex path in `docs/vertex_training.md` (`run_seeds.py`, `scripts/cloud/`). |
| `scripts/run_tournament.sh` | `scripts/tournament.py`. |
| `tournament_results/0.1.1/replays/*.json` (two schema-v1 LLM-game replays) | None; schema v1 no longer plays back and the games cannot be re-recorded. The rest of the archive stays. |
| `tests/test_public_training_cli.py`, `tests/test_purchase_exploration.py` | Removed with the features they tested. |
| The LLM bot integration: `reinforcetactics/game/llm_bot.py`, `llm_prompts.py`, `reinforcetactics/ui/menus/settings/api_keys_menu.py`, `examples/llm_bot_demo.py`, `notebooks/llm_bot_tournament.ipynb` and three LLM test files | None; see [LLM bot integration](#llm-bot-integration). |

### Removed CLI flags and modes

- `main.py --mode train` and its flags `--algorithm`, `--timesteps`, `--model-name`, `--reward-income`, `--reward-units`, `--reward-structures` (argparse exit 2). Use `scripts/train/train_bootstrap.py`. `--mode evaluate`, `play` and `stats` remain; `reinforcetactics.cli.train_mode` is gone.
- `train_feudal_rl.py --mode` (including `--mode feudal`), `--use-action-masking` and `--autoregressive-worker`. The bare command trains the feudal agent.
- `scripts/build_bc_warmstart.py --map-file`, `--enabled-units`, `--max-turns`. The template env is the config's first stage. `--curriculum-config` and `--scenarios` are now required.
- `scripts/tournament.py --map`. Use `--maps <file>`.
- `scripts/tournament.py --log-conversations`, `--conversation-log-dir` and `--no-llm`, with the LLM bots (see [LLM bot integration](#llm-bot-integration)).

### Removed formats and keys

- Save format v1 (no `save_format_version`): refused with "save format v1 is no longer supported". A non-numeric `save_format_version` is an error.
- Replay schemas v1 and v2: `ReplayPlayer`, Watch Replay and `record_replay_to_video` refuse them. A schema-3 replay recorded before September 2026 that hastes a paralyzed unit now diverges.
- Engine override `legacy_end_rules`: rejected as an unknown key; old 3+ seat replays play under the current elimination rules.
- Feudal checkpoints of the 6-head worker (`autoregressive_worker=False` or `action_heads.*` weights): refused by `load_checkpoint`, `ModelBot`, `--resume` and tournament discovery. Autoregressive checkpoints saved before this PR load.
- AlphaZero checkpoints with the 10-plane layout or the dense `fc` head: refused by `AlphaZeroBot`, `AlphaZeroTrainer.load_checkpoint`, `--resume`, tournament discovery and the GUI model check. 18-plane checkpoints, including ones recording `num_action_types` / `policy_head_type`, load. A directly constructed `AlphaZeroNet()` and an `AlphaZeroBot` with no checkpoint now use the 18-plane layout.
- A `config.json` with `mode: flat` beside a checkpoint (the removed feudal flat baseline): `recorded_env_kwargs`, `evaluate_saved_policy` and `ModelBot` raise `ValueError`.
- Config keys: `ppo.purchase_explore_eps` (0 dropped) and stage `purchase_explore_eps` (0 or null dropped); any other value, including `ppo.purchase_explore_eps: null` and a schedule mapping, is a load error "this option was removed (purchase exploration)", also under `train_self_play.py` and `train_feudal_rl.py`. A run that actually trained with purchase exploration can only be resumed from the commit recorded in its run directory; checkpoints saved by the old code still load. `ppo.use_action_masking`, `feudal.autoregressive_worker`, `logging.tensorboard`: any value dropped. A feudal YAML that says `autoregressive_worker: false` now trains the autoregressive worker without a warning.
- `StrategyGameEnv(hierarchical=..., goal_space_size=...)`: `TypeError`; the Dict action space is gone.
- A recorded `resolved_config.yaml` of a run that trained with `env.per_turn_potential` and `ppo.turn_discounting` unpaired and non-zero potential weights no longer loads. No shipped config produces one.
- Python API removed without shims:
  - game and app: `FileIO.map_for_new_game`, `load_map_with_metadata`, `load_game`, `list_saves`, `list_replays`, `list_maps`, `get_map_info`, `ensure_directories`; `FileIO.load_map`'s `for_ui` / `border_size`; `app.game_loop.restore_saved_game`, `_map_data_for_save`; `app.execute_unit_action`, `handle_action_menu_result` (use `run_unit_action` / `resolve_action_menu_result`); `GameMechanics.reset_structure_if_vacated` (use `reset_vacated_structures(grid, units)`) and `get_hasteable_allies` / `get_defence_buffable_allies` / `get_attack_buffable_allies`; `BotUnitMixin.get_enabled_melee_units` / `get_enabled_support_units`, `MasterBot.MAX_PERMUTE_ATTACKERS`; `VisibilityMap.get_visible_mask` / `get_explored_mask`; `video.record_game_to_video`; `Renderer.set_unit_animation_state` / `set_viewing_player`; `TileType.from_code`; `Language.get_all_languages` / `get_language_display_name`; `Settings.get_path`, `set_path`, `ensure_directories`, `reset_to_defaults`; `llm_prompts.get_dynamic_prompt` and `llm_bot.SYSTEM_PROMPT` (both modules were later deleted, see [LLM bot integration](#llm-bot-integration)); the tournament's `EloRatingSystem.get_rankings` / `save_ratings` / `load_ratings` / `merge_from`, `schedule.calculate_total_games`, `TournamentRunner.set_progress_callback`, `TournamentConfig.add_maps_from_directory`, `BotDescriptor._bot_classes`; `BotUnitMixin._STRUCTURE_HEAL_AMOUNTS` (use `rules.STRUCTURE_HEAL_AMOUNTS`); the `players_with_buildings` map-preview key. `FileIO.load_map` takes only a path and never pads (use `FileIO.pad_for_display`); `bot_ladder.resolve_map_path` is now `core.setup.resolve_map_path`, with a longer error message.
  - RL: `ActionMaskedEnv(track_stats=...)`, `.stats`, `.get_masking_stats()`; positional env arguments of the four `make_*` factories (now keyword-only `**env_kwargs`); `ModelBot._compute_action_mask`, `NUM_ACTION_TYPES`, `ALL_UNIT_TYPES`, `_create_unit`, `_move_unit`, `_attack`, `_seize`, `_heal`, `_paralyze`, `_buff`; `OpponentPool._load_model_params`, `update_win_rate_by_timestep`, the `model_class` argument of `load_from_disk`; `SelfPlayEnv.update_opponent_from_current`; `FeudalRLAgent(autoregressive_worker=...)`, `WorkerNetwork`, `FeudalRolloutBuffer(store_masks=...)`, the `SpatialFeatureExtractor` re-export (use `reinforcetactics.rl.extractors`); `AlphaZeroNet` / `MCTS` / `AlphaZeroTrainer` `num_action_types` and `policy_head_type`, `MCTS.select_action` (use `select_action_with_info`), `MCTSNode.get_legal_flat_actions`, `mcts._obs_from_game_state`, `ReplayBuffer.sample` (use `iter_epoch_batches`); `bootstrap.copy_file_atomically` (use `experiments.artifacts.copy_atomic`), `bootstrap.resolve_policy_kwargs` (use `rl.runtime.resolve_policy_kwargs`), `callbacks._CSV_COLUMNS`; `imitation._load_map`, `_per_dim_sizes`, `EpisodeOutcome.is_draw`; `train_bootstrap._copy_atomically`, `_resolve_device`, `_apply_set_overrides`; `train_feudal_rl._env_kwargs_from_cfg` (use `build_env_kwargs(args)`); `train_self_play._detect_explicit_ppo_overrides`; `evaluation.CAPTURE_STRUCTURE_TYPES` (use `experiments.artifacts.CAPTURE_TYPES`); the private env builders of `masking.py` and `self_play.py`; the `end_turn_plane` attribute and the dict form of `MCTS._expand_node`'s `legal_entries`.
  - RL, changed signatures and stricter calls: `FeudalRLAgent.select_action` requires `structured_masks=` and `FeudalRolloutBuffer.add_worker_step` requires `masks=`; `collect_rollout`, `collect_rollout_vec` and `evaluate` raise `TypeError` on an env without `structured_action_masks()` instead of sampling unmasked; `FeudalRLAgent.update()` raises `ValueError` on a partial (stopped) rollout buffer. `make_self_play_env` / `make_self_play_vec_env` reject `opponent` and `opponent_kwargs`, and the vec factories reject `render_mode`. `validate_action_mask`'s `mask_summary` is keyed by `create_unit` (was `create`) and each entry gains `n_legal`. `OpponentPool.load_from_disk(source_dir=None, *, max_timestep=None)` reads only the newest `max_size` snapshots, returns that count and raises `RuntimeError` on an unreadable snapshot. `AlphaZeroTrainer.train()` installs no signal handlers (callers pass `should_stop`); `load_checkpoint(**kwargs)` overrides always win, including `None`, and it raises `ValueError` for a different network or grid size. `make_warm_started_model` without `enabled_units` / `demonstrator_player` follows the env (it used every unit and seat 1), raises `ValueError` for a dataset that does not fit the env's spaces, and gains `demonstrator_player`, `val_fraction`, `map_seed` and `ppo_config`. `build_observation` raises `ValueError` for a unit tensor without 8 channels (it left the status channels at zero). `train_self_play.build_parser()` takes no arguments and the new `run_self_play(args, *, argv=None)` returns the `RunContext`. The default `z` of `callbacks.gate_statistic` / `gate_upper_bound` comes from `z_for_confidence` (7e-16 from the old literal; only callers that omit `z`, all of them tests).
  - Reporting and cloud: `seed_runs.classify_run`, `stage_names_of`, `run_progress`, `describe_job_state`, `SeedStreams.n_seats`; `run_summary.read_train_metrics_csv`, `looks_like_run_dir`, `StageRecord.has_record` (readers now in `experiments.artifacts` and `experiments.run_state`). `seed_runs.describe_job` returns a `JobDescription`; `seed_runs.gcs_run_state` raises `GcsStateError` for read errors other than not-found; `seed_runs.read_group` and `run_summary.load_summary` raise `ArtifactError` (a `ValueError` naming the file) on a torn or non-object file; `storage.upload_directory` / `sync_directories` return a `SyncResult`; `storage.download_tree` raises `ValueError` / `GCSUnavailableError` instead of returning 0.

### LLM bot integration

At the owner's request (2026-12-19) the LLM bot integration was removed entirely, in `8123097`. The LLM bots had not been used since the December 2025 experiments, and the models they targeted have moved on.

Removed:
- Files (13,591 lines against `8d9b90e`): `reinforcetactics/game/llm_bot.py`, `reinforcetactics/game/llm_prompts.py`, `reinforcetactics/ui/menus/settings/api_keys_menu.py`, `examples/llm_bot_demo.py`, `notebooks/llm_bot_tournament.ipynb`, `tests/test_llm_bot.py`, `tests/test_llm_bot_reliability.py`, `tests/test_llm_prompts.py`.
- GUI: the "LLM API Keys" settings entry and its screen; the OpenAIBot, ClaudeBot and GeminiBot seats in player setup, with the API-key detection from the environment and the "(No API Key)" label; the in-game dialog for a failed LLM bot. `create_bot(game, player_num, bot_type, model_path=None)` and `create_bots_from_config(game, player_configs, notices=None)` lose their `settings` argument. Also gone: `Settings.get_api_key` / `set_api_key`, the translation keys `api_keys.title`, `api_keys.instructions`, `settings.api_keys` and `success`, `TextInput.draw(display_text=)`, and the theme constants `BTN_NEUTRAL`, `BTN_TEST_OK` and `BTN_TEST_FAIL`.
- Tournaments: `scripts/tournament.py --log-conversations`, `--conversation-log-dir` and `--no-llm` (argparse exit 2) and LLM bot discovery; `BotType.LLM`, `BotDescriptor.llm_bot` and the descriptor fields `model`, `provider`, `max_tokens` and `api_key`; `discover_llm_bots`, the API-key test helpers, `discover_all_bots(include_llm=, test_keys=)` and the conversation-log and reasoning arguments of `create_bot_instance`; the `TournamentConfig` fields `log_conversations`, `conversation_log_dir`, `should_reason` and `llm_api_delay`; `bot_registry.LLM_PROVIDERS`, `llm_provider()` and `resolve_llm()`; the LLM bot classes and prompt helpers that `reinforcetactics.game` exported. `serialization.build_player_config` no longer records `temperature` / `max_tokens`.
- Docker: the tournament image no longer installs the three LLM SDKs (it installs `.[cloud]`) or writes and uploads conversation logs; `docker-compose.yml` and `.env.example` lose the three API-key variables; `config.schema.json` loses type `llm` and its keys; the default `config.json` is a tournament of SimpleBot, MediumBot, AdvancedBot and MasterBot on the same four maps.
- Packaging and logging: the `[llm]` extra (also dropped from `[all]`) and the commented SDK block in `requirements.txt`; `logsetup` no longer caps the SDK loggers or reads their log-level variables.
- Docs: the LLM sections of `README.md`, `examples/README.md`, `docker/tournament/README.md`, `docs/logging.md` and the docs-site pages; `docs/ROADMAP.md` marks its LLM items as removed.

Old inputs:
- A `settings.json` that holds `llm_api_keys` loads; the key is dropped on load (`Settings.RETIRED_KEYS`) and left out at the next save. New settings files are no longer forced to mode 0600, which existed only for the keys.
- A tournament or Docker config whose bot has type `llm` or an LLM class name such as `ClaudeBot` is refused with `ValueError: Unknown bot type: <type> (accepted: ...)`, where `<type>` is `llm` or the class name. The Docker runner logs `Invalid bot in config: ...` and exits 1 before any game; it used to skip LLM bots that had no key. The removed `TournamentConfig` keys still load and are ignored.
- A save whose seat names an LLM bot loads with SimpleBot in that seat and the notice `Player N: ClaudeBot unavailable (...); using SimpleBot`. A replay with an `llm` seat still loads and plays back, and the replay picker still shows its model name.

Kept: the 0.1.0 and 0.1.1 tournament results in `tournament_results/` (0.1.1 also keeps `llm_logs/` and `token_usage.csv`) and the docs-site page that reports them, `docs-site/docs/tournaments.mdx`, under its note "LLM Bots (removed)": the games were played in December 2025 with the model versions of that time, they cannot be re-run with the current code, and the code was last present at `8d9b90e`. Rebuilding an LLM bot later would be one `Bot` module plus a bot-registry entry. The errored-game tournament tests that lived in the deleted reliability tests were ported to scripted bots (`TestErroredGames` in `tests/test_tournament_library.py`).

### Changed defaults

| Setting | Was | Now |
|---|---|---|
| Training image `CMD`, `vertex_train.py` with no arguments, `submit_vertex_job.sh` with no command | `main.py --mode train` | `python3 scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml` (one stage, at most 500k steps, 1M with its retry; output under `benchmarks/bootstrap/<timestamp>/`, synced to `<base>/<timestamp>/`). Exits 3 when the stage runs out of budget, so Vertex shows the job as Failed; checkpoints and exits 143 on SIGTERM. |
| `configs/ppo/maskable_ppo.yaml` | 10M-step `multi_discrete` run on random maps through `train_feudal_rl.py` | One-stage `flat_discrete` curriculum for `train_bootstrap.py` (SimpleBot, 6x6 starter map, Wilson gate). Passed to `train_feudal_rl.py` it warns about `curriculum.*` (an error with `--strict`); the `ppo_training.ipynb` hint to use it as a single-opponent config is gone. |
| `feudal.reward_scale` / `intrinsic_reward_scale` | 1.0 / 1.0 | 0.001 / 0.1 (also for a bare `collect_rollout()` / `collect_rollout_vec()`; `feudal_rl_training.ipynb` passes only `reward_scale`, so its goal reward is now scaled by 0.1 too) |
| Feudal trainer under a `--config` that omits them | `total_timesteps` 1M, `env.max_steps` 200, `self_play.pool_size` 10 | 10M, 500, 5 (same as the bare command) |
| `self_play.min_win_rate_for_pool` | 0.55 | 0.0 |
| `train_self_play.py --action-space` | `multi_discrete` | `flat_discrete`, with or without `--config` |
| `train_self_play.py` under a `--config` that omits them | `env.n_envs` 4, `total_timesteps` 1M, `eval_opponent` random | 8, 5M, bot (same as the bare command) |
| AlphaZero arena | below threshold reverts the network | `gate_mode: promote`; old behaviour `--set alphazero.gate_mode=revert`. `eval_games: 0` accepted (no arena). |
| `eval.best_eligible_after` unset | `eval_freq` | `max(eval_freq, stage.min_timesteps_before_promotion)`; for `advanced_bridge_pilot` `best_model.zip` can only come from its final eval |
| `scripts/eval_agent.py --seed` | unseeded | 0 |
| `scripts/build_bc_warmstart.py --epochs` / `--end-turn-weight` | 8 / auto | 60 / 30.0 (`--end-turn-weight auto` restores) |
| BC held-out share | none | 10% of every scenario's episodes (`--val-fraction 0` restores) |
| BC demonstrations | shipped scenario files pinned five units and seat 1; `make_warm_started_model` defaulted to every unit and seat 1 | the config's roster and trained seats (both for `agent_seat: random`); `bc_scenarios.yaml` sets `stochastic_tiebreak: true` |
| `run_seeds.py` local, no `--device` / `--gpus` | passes `--device auto` | passes nothing; the config's `ppo.device` decides (a `device: cpu` group that ran on a GPU through the launcher now runs on CPU). Vertex keeps `cuda` and says so in the plan. |
| `resolved_config.yaml` `ppo.device` | the resolved device | as given (`auto` stays `auto`) |
| `map_file: null` through the vec factories | a different map per worker | one map per pool, seeded from the pool seed |
| `ModelBot` cap for a checkpoint recorded as uncapped (`max_actions_per_turn: null`) or with no recorded cap at all | 50 actions per turn | 10 x `max_units_per_player` (500 by default), the env's own bound for an uncapped game, also for feudal self-play snapshot opponents (FY2 removed the 50 fallback) |
| Feudal self-play opponent | deterministic | samples its actions |
| matplotlib | `gui` extra | core dependency; `train_bootstrap.py --check-only` and `--skip-plots` run without it |
| `start_new_game` mode | `human_vs_computer` | `1v1` |

### Changed behaviour of existing commands

- `train_bootstrap.py`
  - A plain `--output-dir` that already holds a run is refused (exit 1).
  - `--check-only` fails for configs that would crash at run start, and for `--resume` of a stalled run; `--resume-if-exists --check-only` returns 3 for a stalled and 0 for a finished directory. Nothing is created on disk.
  - Resuming a directory without `resolved_config.yaml` needs `--config` and `--force`; a failed write of that file is fatal before training.
  - A forced resume applies edited `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `clip_range`, `vf_coef`, `max_grad_norm` and `seed`; a different `ppo.policy` or `ppo.policy_kwargs` is refused even with `--force`.
  - The resume check looks only at what the curriculum runner reads: the `feudal`, `self_play` and `alphazero` sections, `logging`, `total_timesteps`, `algorithm`, `env.map_file`, `env.opponent`, `env.opponent_kwargs` and `ppo.device` may differ. `--strict` on `--resume RUN` without `--config` no longer runs the ignored-field check on the run's own record (a full dump of the defaults of the code that wrote it). Runs written by `main` therefore resume with the documented command (`cfgrun-1`, `prod-1`, `prod-2`, `reportinfra-1`).
  - A resume whose `run_manifest.json` is ahead of `<stage>/latest.zip` continues from the zip's step: the later eval rows are dropped and measured again (the stage-entry eval included), the promotion streak is rebuilt from the kept rows, the regression guard counts afresh, a WARNING is logged and `run_manifest.json` gains `resume_rollbacks`. A `latest.zip` from before the current attempt began is refused.
  - Resume needs the warm-start file only if stage 1 starts over; a leftover `bc_warmstart.pending` is removed; `--resume-if-exists --build-bc` continues with the recorded warm start.
  - `--build-bc` on a `flat_discrete` config with a placeholder `warm_start_path` prints a note and ignores the path.
  - `--build-bc`, also under `--check-only`, refuses before anything is written: scenarios the first stage's env cannot use (roster, fog, seats, grid: exit 1), and a missing or unloadable scenario file or a bad scenario value (an unknown demonstrator or opponent, `n_episodes` / `max_turns` not a positive int: exit 2). `skirmish_bc_selfplay.yaml` with the default 6x6 scenarios is now refused up front. A `warm_start_path` is loaded into the first stage's freshly built model with an exact match before a fresh run or a resume with no checkpoint; a mismatch exits 1. `--build-bc --skip-plots` writes the BC JSON under `charts/bc` and skips only the PNGs.
  - Argument and config errors exit 2 with one `train_bootstrap.py: error: ...` line and no traceback (they exited 1, often with a traceback): a malformed `--set` (including `--set =x` and a value that is not YAML), `--seed` with `--set seed`, `--torch-threads` below 1, `--force` without `--resume`, misuse of `--resume-if-exists` or `--resume`, a `--config` / `--set` value or run record that does not load or validate (an unknown key, a bad value, an unpaired shaping override, a missing `warm_start_path` also under `--check-only`, `--strict` ignored fields), and a `preflight_config` failure (no stages, a seed that is too large, an unknown device, policy or extractor). Exit 1 is left for runtime failures; the launcher counts both as a failed seed.
  - `main()` gives an in-process caller its SIGTERM handler back on return.
  - A plotting run without matplotlib exits 1 before training, naming `--skip-plots`.
  - The stage table has a `gate_evals` column and `[warn]` lines; never an error.
  - The `--resume-if-exists` stalled message includes the recorded stall verdict; the promotion hand-off print names the attempt when the peak came from a retry. Unreadable-artifact messages are worded by the shared reader (`<path> is unreadable (it <reason>) and ...`).
- `scripts/build_bc_warmstart.py` and BC builds
  - `--output` must end in `.zip`; the checkpoint is written atomically, and scenario and per-epoch statistics plus the build arguments go to `<output dir>/charts/bc/`.
  - A scenario whose roster, fog setting or map grid does not fit the training env is a `ValueError` before any episode (it was a torch size-mismatch `RuntimeError` after collecting every demonstration). For `flat_discrete` the roster must equal the env's, for `multi_discrete` it may be a subset, so a scenario file that hard-codes a different `enabled_units` for a flat config stops working.
  - `train_bootstrap.py --build-bc` also holds out 10%. The same episode counts give fewer rows on `bootstrap.yaml` (9,607 against 14,449 at 94 episodes), because games with its eight-unit roster are shorter.
  - Scenario values are checked before any episode; `load_scenarios_from_yaml` raises `ValueError` for a bad value and for a file that is not a mapping (`build_bc_warmstart.py` still shows it as a traceback). BC metrics add end_turn precision and the predicted and label end_turn shares, overall and per seat. `make_warm_started_model` reads a `DummyVecEnv`'s first env and refuses a `VecEnv` whose envs live in other processes.
- `train_self_play.py`
  - `--total-timesteps` with `--resume-from` stays additive (as on main) and is now documented.
  - `--resume-from` with `--use-opponent-pool` restores the pool from the checkpoint's run (the newest `--pool-size` snapshots up to the checkpoint's step, copied into the new run); `config.json` `resume.opponent_pool` is `{restored_from, timesteps}`, or `"fresh"` with a WARNING. Restored members' win rates restart at 0.5. A pool for another architecture fails at start.
  - SIGTERM / SIGINT save `interrupted_model.zip` and `interrupted_stats.json` and exit 143 / 130. A second signal writes `run_status.json` (`forced: true`), ends the env workers and exits 128+signum; a process still unwinding 3 s later is ended (`cfgrun-3`). The stop message names the resume command with the steps left. A failed run saves no `final_model.zip`. The script exits with `main()`'s code.
  - A raising opponent factory, pool weights that do not load (was: a silent fallback to the latest snapshot) and an opponent `predict` failure (was: random legal moves) stop the run.
  - `--resume-from` takes the action space (and `max_flat_actions`) from the checkpoint, so a `multi_discrete` checkpoint (main's default) resumes as it is; a different `--action-space` / `--max-flat-actions`, or `env.*` value in `--config`, exits 2 before a run directory exists (`cfgrun-4`). With `--use-opponent-pool` a resume keeps the resumed run's `min_win_rate_for_pool` (0.55 for a run written by `main`) unless the flag is given.
  - Without a map file every env of the run, the eval env included, plays one map generated from the run seed, or the checkpoint's recorded map on resume.
  - Abbreviated PPO flags (for example `--learning-r`) count as explicit overrides on resume. Ignored-config-field warnings are attributed to `rl/cli_config.py`.
  - Warnings without `--map-file` or `--max-turns`; the torch thread count is logged. New `--torch-threads` (at least 1) and `--no-use-opponent-pool`.
- `train_feudal_rl.py`
  - Feudal only. `--opponent-snapshot-freq`, `--opponent-pool-size` or `--eval-opponent` without `--opponent self` exit 2; a missing `--resume` path exits 2; an action space other than `multi_discrete` exits 2 before a run directory exists. `env.max_flat_actions`, `flat_action_version`, `include_action_descriptors` and `per_turn_potential` are reported as ignored config fields (an error with `--strict`); a config with a non-feudal `algorithm` no longer selects a flat mode and is reported the same way.
  - SIGTERM / Ctrl-C stop at the next env step or minibatch, discard the partial rollout, save `interrupted_model.pt` and exit 143 / 130 (was exit 0 and "Training complete"). A raising run saves no model; non-finite weights raise `FloatingPointError`.
  - A missing or failing self-play snapshot, or an opponent turn error, fails the run instead of substituting `RandomBot` or training against a no-op.
  - `--resume` continues in a new run directory. New `--torch-threads` (at least 1); `main()` returns the exit code.
  - `--resume` keeps the checkpoint's `reward_scale`, `intrinsic_reward_scale` and `worker_reward_alpha` (from the checkpoint's `training_state.reward_settings`, or the `config.json` beside it) unless a flag names them, with a WARNING naming both values; a `--config` value gives way with a WARNING (`envbots-2`). A run written by `main` therefore resumes at 1.0 / 1.0.
  - Without a map file every env plays one map generated from the run seed. Checkpoints record its seed and a resume keeps the checkpoint's map, with a WARNING when the run seed would give another; a checkpoint written by `main` keeps the run seed's map with an INFO note.
  - A config with unpaired shaping settings is a warning and an ignored-field report, not a `ValueError` (it validates as `feudal`).
  - `FeudalRLAgent.evaluate()` keeps the rollout's goal and step counter, reports `episodes`, `mean_length` and `invalid_action_rate`, and computes `win_rate` over the episodes actually played. The EVAL line prints length and invalid rate.
- `train_alphazero.py`
  - `--checkpoint-dir` is a base directory; each run writes `<dir>/alphazero_<UTC>[_s<seed>]/`, so scripts that read `checkpoints/alphazero/alphazero_final.pt` must look in the run directory or pass `--output-dir`. New `--output-dir` (refused when the directory holds another run's `alphazero_*.pt`), `--set`, `--device auto`, `--torch-threads`. A negative `--eval-games` is refused.
  - `--resume` starts from the checkpoint's settings and replay buffer (flags, `--set` and `--config` given again replace them) and continues in the checkpoint's directory; `--iterations` is a total, so resuming a finished run without raising it is a usage error (it used to train the flag default of 100 iterations). `--checkpoint-dir` with `--resume`, a differing network or fog setting, a map of another grid size and a missing or non-AlphaZero checkpoint are usage errors.
  - `--seed` also fixes the initial weights, random maps and the replay shuffle.
  - SIGTERM / Ctrl-C stop at the next action or batch, save `alphazero_interrupted.pt` and exit 143 / 130. `alphazero_final.pt` is written only on completion; the last iteration is no longer also written as `alphazero_iter_NNNN.pt`.
  - The `--resume` map check builds its game with `new_game`, so repo-relative maps resolve and a missing map is a usage error. A config with unpaired shaping settings is a warning and an ignored-field report (it validates as `alphazero`).
- All three `RunContext` trainers: a second stop signal after the run called `finish()` records it as completed with `forced: true`, the signal and exit code 128+signum, the code the process exits with.
- Evaluation, bots and tournaments
  - A failing eval worker stops training with `EvalWorkerError`; a worker silent for 1,800 s raises; after a failure or interrupt inside a pool call the pool refuses further use, and `close()` kills a worker that survives SIGTERM. No eval env seed changed.
  - A deterministic evaluation samples the step after an action the env rejected from the masked distribution (from the episode's own generator when seeded) and counts it in `resampled_actions`, instead of repeating the action until `max_steps`; deterministic win rates of `multi_discrete` policies can change. Seeded stochastic `multi_discrete` evaluation and `multi_discrete` model bots sample from the per-episode generator, so they draw differently from before. A replay that cannot be written during an evaluation is a warning.
  - `resolve_saved_policy_env` / `evaluate_saved_policy` keep a recorded `map_seed` (the eval seed only picks a generated map when none is recorded), and a checkpoint under `<run>/snapshots/` reads the run's `config.json`. `evaluate_saved_policy` results gain `settings`, `seed` and `deterministic`, `avg_invalid` is divided by the episodes actually played, and a WARNING is logged when the env may differ from the training one. A torn `run_status.json` falls back to `run_manifest.json`; a torn stage `config.json` is named in the error. `evaluate_checkpoint` on a stage without `config.json` reports the "no promoted checkpoint" `ValueError` (was `FileNotFoundError`).
  - A ladder or tournament game in which a model bot gave up a turn on an exception is an errored game (ladder exit 1, excluded from W/D/L and Elo); the game stops at that turn. An engine exception inside a `ModelBot` action is a turn error, not an invalid action. `bot_ladder.py` builds bots inside the game's try block, so a checkpoint that does not fit a board gives errored games instead of a traceback.
  - A stochastic `model:` ladder opponent samples from a per-game seeded generator, so its ladder numbers change once and are then reproducible for any `--workers` / `--chunk`. New ladder spec key `strict` (`model:<path>,strict=true`).
  - `bot_ladder.py` builds its model bots through `bot_registry.build_model_bot`, and each worker loads a checkpoint from the bytes whose `sha256` it checks against `meta.models`: a file that changed after it was hashed gives errored games (exit 1). Two checkpoint opponents with one label are refused before any game.
  - `eval_agent.py --compare` on a file or empty directory exits 2; new `--stochastic`, `--seats`, `--output`.
  - `ModelBot` reads the training record beside a checkpoint on every construction and warns, once per difference, when the game's `max_turns`, `enabled_units` or `engine_overrides` differ from it; `strict=true` refuses. An unreadable record is a warning for a stamped checkpoint and an error in strict mode. `AlphaZeroBot` logs action failures with `logger.exception`.
  - GUI `create_bot` raises for an unknown name and also accepts `model` and `alphazero`; `create_bots_from_config` falls back to SimpleBot with a notice. The model picker reports an unrecognised `.pt` as "Unrecognized .pt checkpoint format".
  - Tournaments and the Docker config accept `random`, `balanced_random`, `mixed`, `noop`, the alias `bot` and class names; scripted `extra_kwargs` are validated and applied (an argument the bot does not take is a `ValueError`), and a `model` bot's `extra_kwargs` reach `ModelBot`. The Docker runner exits 1 for an unknown bot type; an entry with no `name` or `type` defaults to `Bot` / `simple`. Scripted bots' display info shows the class name. `TournamentConfig.validate()` reports maps that fail `validate_map`. A failed replay write leaves the game's `replay_path` as `None`.
  - `scripts/tournament.py --map-dir` skips maps a two-player game cannot be played on (13 of 20 in `maps/1v1` remain).
- Game and GUI
  - The vacated-structure reset applies for every driver (GUI, rule bots, env, MCTS, replays); bot-vs-bot results shift slightly (63 of 26,250 ladder games). In the RL env and MCTS, which never called `end_unit_turn`, the change covers three cases: a structure vacated by a hasted unit; the scripted opponent's structures (env only); and a structure whose non-hasted seizer walked off and died to a counter-attack in the same turn, which before stayed damaged and non-regenerating (`game-verify-1`). In 3+ seat games a structure an eliminated seat was seizing is restored at the next `end_turn`. Env, eval and MCTS results are not bit-comparable with baselines recorded on `main` in games where one of these cases occurs. A replay recorded before this change, from any driver, in which one of them occurred can show different structure HP mid-playback than the original game had.
  - Starting a game on a map that does not fit the seats, with unknown tile codes or a ragged CSV is refused with "Cannot start a N-player game on <map>: ..."; a missing map raises `FileNotFoundError` naming where it looked. Relative map paths also resolve against the repository root. Direct `GameState(...)` construction and `FileIO.load_map` (previews, editor) are unchanged.
  - `GameState` validates `enabled_units` at construction: an unknown code is a `ValueError`, a string a `TypeError`, duplicates are dropped.
  - The New Game list offers only startable maps. The purchase menu shows the game's own unit names, prices and stats (`engine_overrides` applied).
  - Save and replay writers raise `OSError` and log success instead of printing; files end with a newline.
  - The CLI creates no `settings.json` or directories at start-up, prints nothing above the `--help` usage, and loads settings only in play mode; `settings.json` is written on the first settings change. The `paths` (except `paths.logs`), `audio` and `video.resolution` settings are gone from the defaults; files that carry them still load.
  - A save with empty `player_configs` loads with every seat human. A save that records a non-zero `map_padding_offset_x/y` no longer warns.
  - The replay picker no longer lists JSON objects with neither `game_info` nor `actions` (such as the archived LLM conversation logs in `tournament_results/0.1.1/llm_logs/`, named `game_*.json`). Playback warns when an action's actor cannot be resolved; video export refuses an old schema before opening an output file.
  - `notebooks/balance_analysis.ipynb`: the video cell's fallback that called the removed `FileIO.load_map_with_metadata` is gone (`game-1`).
- Env
  - `action_type` outside 0-9 is an invalid action with the penalty (was a free no-op); a wrong-shaped action raises `ValueError` (a flat index may now be a 1-element array or list); engine exceptions propagate out of `env.step`; unknown `action_space_type` or `render_mode` raises.
  - `render()` in `rgb_array` mode returns a drawn board-only frame (192x192x3 on beginner, was a blank 374x392); human mode pumps events and flips the display (new `Renderer.present()`).
  - `env.per_turn_potential` and `ppo.turn_discounting` must match unless every potential weight is 0: `ValueError` for `ppo`, `maskable_ppo`, `self_play`, `mixed`; `UserWarning` for `feudal`, `alphazero`. For a `maskable_ppo` config with curriculum stages only each stage's resolved reward config counts, not `env.reward_config` alone (`cfgrun-5`).
  - An unknown env keyword to a factory raises `TypeError` in the caller's process.
- Cloud and launcher
  - `vertex_train.py` exits 2 for a destination that is not `gs://` or an image without google-cloud-storage, 1 for a failed restore, 74 for an incomplete final sync; it logs an ERROR when the restored manifest is ahead of `latest.zip`. Periodic and final syncs delete bucket objects whose local file the run removed; a failed delete is a warning.
  - `run_seeds.py`: one launcher per group (a second exits 2); a child that cannot start is a failed seed; `--cpu-sets` naming no usable CPU is a usage error; an unreadable Vertex job state or GCS record exits 1 without resubmitting; a finished run whose job exited 74 is reported and the launch exits 1; `status --jobs` exits 1 for unknown states; `fetch` exits 1 when a seed's download failed or brought no files, and keeps a `--build-bc` run's `bc_warmstart.zip`. `run_seeds.py status` counts stages with the report's classifier and prints record problems under the table.
  - `run_seeds.py` group digest: `seed_group.json` records `config_digest_scheme: 2`, a digest of only what `train_bootstrap.py` reads. A group launched by `main` is not refused on its digest: the launcher prints a note, compares the launch config with a started seed's `resolved_config.yaml`, with the repository root as the working directory so relative map paths resolve as in the children (a real difference, or a record that exists but cannot be read, exits 2 unless `--force`) and re-records the digest. A launch without `--group` also refuses while an unfinished group recorded before the scheme has the same tag (`--new-group` overrides). A passed-through `--set` with no `=`, or with a value that is not YAML, exits 2.
  - The training image installs into `/opt/venv` and ships `assets/` (also in the Cloud Build upload, a larger build context). The new "Docker images" workflow builds both images when `Dockerfile`, `docker/**`, `.dockerignore`, `requirements.txt`, `pyproject.toml`, `reinforcetactics/**`, `scripts/cloud/**`, `scripts/train/train_bootstrap.py`, `configs/ppo/**` or `maps/**` change (`reportinfra-4`). The tournament image pre-installs matplotlib. The README Lint badge is gone.
- Reporting
  - `summarize_seeds.py` writes all six files or none; NaN/inf become null with a flag; `--glob` skips non-run directories and names starting with `_` or `.`; a named non-run directory exits 1; `--group-manifest` names missing seeds; new `--require-all-seeds`.
  - A torn or unparseable record no longer aborts the report; it is named and flagged `unreadable_artifact`.
  - The replicate check compares only what the curriculum runner reads: it skips the `feudal`, `self_play` and `alphazero` sections and `env.map_file`, `env.opponent` and `env.opponent_kwargs`, so a group mixing seeds written by `main` and by this branch is one configuration (`cfgrun-2`, `prod-3`, `reportinfra-3`). A `--build-bc` run's own warm start is compared by its path inside the run directory, and the BC build recorded under `charts/bc` is compared instead: `n_epochs`, `batch_size`, `learning_rate`, `end_turn_weight`, `val_fraction`, and each scenario's name, demonstrator, opponent, map and `n_episodes`. A run fetched without its zips is recognised as having built its own warm start by its `charts/bc` record, and a run that recorded no build settings gets a note. One case still fails, on `warm_start_path`: a run written by `main` with `--build-bc --skip-plots` (which left no `charts/bc` record) and fetched without its `bc_warmstart.zip` by an older `fetch`; fetch it again (`run_seeds.py fetch` now keeps that zip) or pass `--allow-mixed`. The verdict text says what is compared.
  - Run status: a directory with only `resolved_config.yaml` reads `interrupted` (was `aborted`), an empty one `pending`. Stage outcomes are unified between the report and the notebook (a legacy CSV-only run reads `cleared, stalled, not_reached` in both, so `stages_cleared` / `stages_stalled` shift for such archive runs); a stalled stage that lost its eval rows reads `stalled`; a stage known only from the manifest's `current` or a trace folder reads `interrupted`, so "reached" counts rise by one for such runs; `unknown_in_config` is no longer produced. Stage name order falls back config, manifest, CSV.
  - Steps for stages without recorded bounds are one eval interval larger, so `steps_ratio` against legacy baselines drops (up to 2x) and legacy stages lose a false `skip_ahead` flag.
  - The "numbers" line names the interval methods used; in paired-seat runs the non-gate mode's interval is the wider paired-seat one, also for older run directories.
  - `train_metrics.csv`: the report's reader keeps NaN/inf and drops rows without timesteps (`n_rollouts` can be lower), and `viz.load_train_metrics_csv` returns the rows before damage with a warning instead of raising. Run notes read `relative/path[:line]: message`.

### Changed outputs and records

- Self-play run directories: `<log-dir>/{self_play,mixed_training}_<UTC>_s<seed>[_<n>]` (was local time to the second), holding a `.train_bootstrap.lock` file while the run is alive; `config.json` written at start with `provenance`, `ignored_config_fields`, `resume`, `torch_threads`; `run_status.json` always written; `final_stats.json` `total_timesteps` is the model's cumulative counter, plus `start_num_timesteps`, `trained_timesteps`, `requested_timesteps`; without `--config`, reward scales are recorded as 1000/60/20 instead of null. Without a map file `config.json` `env_kwargs` carries `map_seed`; a resume that kept the resumed run's `min_win_rate_for_pool` records `resume.recorded_settings`.
- Feudal run directories: `feudal_rl_<UTC>_s<seed>[_<n>]`; `config.json` at start with `env_kwargs`, `provenance`, `ignored_config_fields`, `device_requested`, `torch_threads_in_effect`, `resume`, and `run_status.json` at the end; `config` is the effective config, `config_path` is new, `mode` and `use_action_masking` are gone. Checkpoint hyperparams gain `gold_scale`, `turn_scale`, `unit_count_scale`, `max_actions_per_turn`; new TensorBoard scalars `train/invalid_action_rate`, `eval/mean_length`, `eval/invalid_action_rate`. New feudal checkpoints carry no `autoregressive_worker` key; their `training_state` gains `reward_settings` and, on a generated map, `map_seed`, and a resume records `resume.recorded_reward_settings` in `config.json`.
- AlphaZero run directories hold `replay_buffer.npz`, `config.json`, `run_status.json`, `logs/`, and on resume `config.before_iter_NNNN.json`; `training_history.json` and the checkpoint history gain `eval_score` and `accepted` (null for iterations without an arena); the checkpoint `config` is every trainer setting and no longer records `num_action_types` / `policy_head_type`.
- Bootstrap: `run_status.json` gains `verdict` on a stall and `best_attempt`; `stages_completed` no longer counts the stalled stage; new `<run>/sanity_eval.json`; `run_status.json`, `run_manifest.json` and `eval_results.json` end with a newline; the `env_config` block of stage `config.json` and `stages[].env` of `sanity_eval.json` follow `EnvConfig` field order (so does the `env_config` that `notebooks/ppo_training.ipynb` records); `hyperparams.purchase_explore_eps` is gone. `notebooks/ppo_training.ipynb` skips a torn line of `eval_results.jsonl` with a warning instead of raising. `resolved_config_sha256` of the same record differs before and after this PR because `TrainingConfig.to_dict()` changed. `run_manifest.json` gains `resume_rollbacks` (a list of `at`, `stage`, `attempt`, `manifest_timesteps`, `checkpoint_timesteps`, `evals_dropped`) after a resume that rolled back; `policy_summary.json` is written atomically and ends with a newline.
- Seed groups: `seed_group.json` records `config_digest_scheme: 2`. A group recorded before the scheme gets the history event `config digest re-recorded`, or `forced relaunch` with the reason, when it is continued.
- `run_status.json` of the three `RunContext` trainers carries `forced: true` after a second stop signal, with status `interrupted`, or `completed` when the run had already called `finish()`.
- Eval rows: `policy_health.value_mae` / `value_bias` measure against the discounted return (old and new rows of one run differ in meaning), with new `policy_health.value_target`; `other_mode.by_seat`; held-out reports gain `kind` and `pair_seat_seeds`; screened evals number rest-block files after the screen block and `max_replays` caps the whole eval; the trace header gains `seat`. No eval env seed changed; confirmation evals of a stochastic `best_model.zip` sample from one generator per episode, so they draw differently from before (same env seeds and distribution). Eval results and `eval_results.jsonl` rows gain `resampled_actions` (per episode), per-step traces `resampled`.
- Reports: new columns `policy_value_target`, `final_policy_value_target`, `outcome_source`, `end_reason_rate_resign`, `train_nonfinite_rollouts`; new flags `value_target_mixed`, `nonfinite_value`, `train_diverged`, `missing_run`, `unreadable_artifact`; CSV floats exact or 12 significant digits.
- Replays: `final_structure_checksum` on every new replay; `initial_state` for games continued from a log-less save; tournament replays carry the shared `game_info` keys; a draw's list metadata winner is `None`. Saves and replays from tournament, ladder and BC games record `map_file`.
- `ladder.json` gains `meta.models`; `tests/data/bootstrap_ladder.json` refreshed (63 outcome characters in 45 rows).
- BC: rows carry episode, seat and scenario; `bc_training_stats.json` has `val_*` fields; the scenario table and `scenario_stats.json` gain `uniq` and `lost`; flat builds report a real action-type accuracy, so older flat numbers are not comparable; the BC sanity eval plays the seats the config evaluates, and its printed line and JSON carry per-seat win rates (`seats`, per-opponent `by_seat`). `train_bootstrap.py --build-bc` always writes `bc_training_stats.json`, `scenario_stats.json`, `bc_sanity_eval.json` and `bc_sanity_eval_sampling.json` under `charts/bc`, with the same eight `bc_config` keys as `build_bc_warmstart.py`. BC metrics and epochs gain end_turn precision and the predicted and label end_turn shares (`val_end_turn_precision`, `val_end_turn_predicted_share`, `val_end_turn_label_share`).
- Saved models record `map_seed` in `policy_env_settings` for a seeded generated map.
- Test fixtures: four new schema-3 replays under `tests/data/replays`, two each from the engine's and the tournament runner's replay writers; `tests/data/seed_report_golden.md` regenerated for the interval-method wording (`rep-7`) and the corrected steps fallback (`rep-8`).
- Scenario saves: format v2 with terrain and unit ids, about 144 KB in total (was 56 KB).

---

## Deferred findings

| id | severity | title | why deferred | recommendation |
|---|---|---|---|---|
| cfg-7 | low | Three definitions of which config fields matter | Proposed digest rule unsafe in one PR | Raised to priority by the second review and mostly done after it (FX1, R3A): one consumed-field list, versioned digest. What is left is follow-up 1. |
| cfg-14 | low | Validation and self-play YAMLs hand-copy bootstrap.yaml | Changes in-flight seed-group digests | Shared base YAML with a `to_dict()` equality check, after cfg-7. |
| env-9 | low | Env schema constants in 4-10 places | Many files, low severity | `reinforcetactics/schema.py` with re-exports. |
| env-11 | low | Flat table built twice per step with descriptors | Reuse would reintroduce mask staleness for a gain within noise | No change. |
| boot-4 | low | Unnormalised returns let the value gradient dominate | Needs training compute | Stateless `ppo.reward_scale` and an A/B on `bootstrap_validation.yaml`. |
| boot-6 | low | A stalled run can only be continued by a hand-written config | Needs design decisions (checkpoint, counters) | `--continue-from RUN_DIR [--from-stage NAME]`. |
| boot-10 | low | `bootstrap.py` size; implicit manifest `current` schema | Move-only split conflicts with every other change | Split by pure moves; type the manifest schema. |
| boot-v3 | low | No fixed-budget stage; the pilot reports a stall | Depends on boot-2 policy | Per-stage `promotion: none`. |
| eval-r08 | medium | Three copies of the eval episode loop and aggregation | Parity off by up to about 4e-16 relative; screening tests need rewriting | Accept last-bit differences or keep `merge_eval_results`. |
| eval-r12 | low | Bot-vs-bot loop exists three times | Cross-module refactor for low severity | `game/match.py` `play_match`. |
| eval-r14 | low | Scattered eval seed offsets | Stricter check could refuse valid seeds | Named constants only. |
| rep-9 | medium | Tournament ranking by order-dependent Elo; notebook counts errors as draws | Outside package scope; changes standings | Rank by Bradley-Terry; errors column; `valid_games()`. |
| rep-11 | low | Wilson / Bradley-Terry / `diff_paths` copies | Partly done by E2 and C2 | Delegate `bot_ladder.wilson`; one Bradley-Terry. |
| rep-12 | low | Ladder scores unfinished games as draws | Outside package scope | `GameRecord.counted`; `incomplete` count; non-zero exit. |
| rep-13 | low | Across-seed t-intervals out of range; censored seeds ignored | Statistical design choice | Label or drop t-intervals at small n; censored median. |
| arch-7 | medium | Training loops in scripts and notebooks | Too large with the bug fixes | Next step 3. |
| arch-13 | medium | Launcher and run-state readers hard-wired to bootstrap | Depended on arch-1..3 | Next step 2. |
| azbc-11 | medium | AlphaZero replay buffer about 98 KiB per example on 20x20 | Example format change | Compact examples, expand per batch. |
| spf-11 | low | Self-play should be a curriculum stage kind | Too large; stage resume needs pool state | Next step 3. |
| spf-12 | medium | Feudal loop exists three times | Deferred by scope | `FeudalTrainer`; notebook calls it. |
| infra-30 | low | Image provenance opt-in (`latest`, dirty tree) | Cannot be exercised without GCP | Tag by commit; refuse dirty trees; build arg. |
| infra-33 | low | Entry points outside the package | Touches every trainer and path-keyed tests | `reinforcetactics/entrypoints/` with script shims. |
| infra-v3 | low | Dependabot base bumps with no build | Dependabot entry already present; docker.yml now builds both images | No change needed beyond docker.yml. |
| legapp-17 | low | `generate_map_previews.py` has no parser and overwrites tracked images | Not in a package | Add `--output` and a pixel-based `--check`; regenerate `2v2_beginner.png`. |
| legrl-4 | low | `LEGACY_RECORD_DEFAULTS` misreads a sparse current YAML | Removal would weaken the legacy held-out-seed guard | Keep until the v52a baseline is retired. |
| legrl-8 | low | Test-only helpers kept alive by their own tests | `get_masking_stats` removed by D0a, `is_draw` by A1; `load_from_disk` now wired by S1 | Delete the rest with their tests. |
| legrl-12 | low | Gate/eval escape-hatch options no config sets | Fields appear in recorded configs | Hard-code after the validation run, with retired keys. |

Remainders of partly done findings:

| id | done | remainder |
|---|---|---|
| env-1 | validated `**env_kwargs` over one factory | no `EnvSpec` type |
| env-2 | pool workers share a seeded map; later every env of a self-play or feudal run (FY1) and `saved_policy` keeps a recorded map seed (FY2) | none |
| env-6 | shipped configs and self-play CLI are flat | library default (next step 5) |
| cfg-2, arch-1 | self-play, feudal, AlphaZero on the shared helpers | bootstrap keeps its own parser and run scaffolding |
| arch-9 | `build_ppo` in bootstrap, self-play and BC | the model cell of `notebooks/ppo_training.ipynb` still builds `MaskablePPO` by hand |
| arch-14 | per-trainer entry-point tests | no single cross-trainer run-contract test |
| boot-9 | shared atomic writers adopted in bootstrap, callbacks, reporting and the run context; later `storage.py` uses the shared `PARTIAL_SUFFIX` (FY2) and `policy_summary.json` is atomic (FX2) | `storage.py`'s download, `utils/run_config.py`, the feudal checkpoint save, the self-play pool copy and self-play `evaluations.npz` still hand-roll the `.partial` rename |
| eval-r03 | settings report and warnings | no settings stamp in the checkpoint itself |
| eval-r10 | one Wilson and paired-seat implementation for the gate, checkpoint eval and reports | `bot_ladder.wilson` / `wilson_paired_seats` (with `rep-11`) |
| rep-1 | one classifier | `saved_policy` keeps its own final-stage lookup |
| game-3 | `new_game` at the listed sites; the two direct `GameState` sites are gone (FY2 moved the AlphaZero resume check to `new_game`; the LLM demo was deleted) | tournament `fog_of_war` / `engine_overrides` |
| game-10 | one heal table | unit-code lists |
| azbc-12 | legacy layout and test-only API removed | source-aware policy head |
| spfv-1 | feudal eval reports invalid rate; no deadlock; later the MaskablePPO half: a deterministic eval resamples after a rejected action (FY2) | none |
| infra-23 | manifest uploaded last; mismatch logged; later `_plan_resume` rolls back to `latest.zip` (FX2) | `run_summary` / `summarize_seeds` do not report `resume_rollbacks` |
| infra-28 | CLI parses before settings | `generate_map_previews.py` (legapp-17) |
| infra-32 | broken Lint badge removed | shell and Dockerfile lint in CI |
| legapp-10 | key check makes a real request | none: the key checks were deleted with the LLM integration (`8123097`) |
| legapp-14 | `build_model_bot` for GUI, tournament, picker; later `bot_ladder.py` (FY2) | none |
| legapp-16 | README badge; later (`8123097`, `abf0586`, `0fbd904`): `docs/README.md` indexes every document in `docs/`, with the dated reviews in their own table; the README map path; the ROADMAP date; the docs-site tournament output page rewritten from a real run (with `--include-difficulty-tiers`, `--rng-seed`, `--log-level`); the tournaments page's archive note | the superseded reviews were kept in `docs/`, not moved |
| legrl-13 | alias and write-only fields removed; duplicated tests gone | the engine-constants hash in `utils/run_config.py` still merges `ui.assets.UNIT_ASSETS`; the Kaggle notebook is kept for the owner to decide |

Known open at `0fbd904`, beyond the tables above:

- Feudal `--total-timesteps` on `--resume` is a target total while self-play's is additive (documented).
- AlphaZero `truncation_value` defaults to `zero`, so a new network's value head trains on all-zero targets unless `material` is set.
- DQN / A2C / plain-PPO load paths remain in `saved_policy.py`, `evaluation.py` and `model_bot.py`; nothing in the repo trains such archives any more.
- `train_feudal_rl.py`, `train_alphazero.py` and `train_self_play.py` end in an `IgnoredConfigFieldError` or `ValueError` traceback, not a one-line exit 2, on some invalid configs and on `--strict` ignored fields; only `train_bootstrap.py` got the usage-error treatment (pre-existing).
- `train_alphazero.py` prints the shaping/discount pairing warning twice for an unpaired config (checked by calling its `parse_args` at `0fbd904`).
- `--resume RUN --set <unread key> --strict` is not reported as an ignored field, because the check is skipped for a config loaded from the run's own record.
- `_plan_resume` does not reconcile a manifest that is behind `latest.zip` across an attempt boundary, nor `best_model.zip`'s own step on a rollback (pre-existing). `run_summary` and `summarize_seeds` do not report `resume_rollbacks`, so a run that rolled back reads as an ordinary resumed run.
- A `--bc-scenarios` file whose scenario names a map that does not exist exits 1, not 2: only the scenario file itself counts as a missing file in the exit-code table.
- `scripts/build_bc_warmstart.py` reports a bad scenario value as a `ValueError` traceback (exit 1); `train_bootstrap.py --build-bc` reports the same check in one line (exit 2).
- MCTS has no test of its own for the counter-kill structure case (`game-verify-1`); the engine test drives the same engine calls.
- A feudal or self-play run trained on a map file and resumed without one switches to a generated map; the INFO note does not say which file the run had (pre-existing).
- `bot_ladder.py`'s process pool uses the default `fork` start method, so a notebook that ran torch before calling `run_ladder(workers>1)` can deadlock in a worker; the CLI is not affected (pre-existing).
- `RunContext`: a third stop signal (SIGINT, SIGTERM, SIGINT) records exit code 143 while the process exits 130, and a `sys.exit(2)` inside the run block is recorded as 1; no trainer does the latter. Both behave the same at `ec726ce`.
- `tests/test_documented_commands.py` validates `--set` keys against the training config schema, so it accepts `train_alphazero.py --set ppo.gamma=...`, which the script refuses; no document uses it.
- Dated review records under `docs/REVIEW_*.md` mention removed names; they are history, not call sites.

---

## Verification

What was run:

- At `0fbd904`, the last code commit (the commit after it adds only this document), on a clean export of the tree, CPU only:
  - `ruff check .` and `ruff format --check .`: clean (376 files already formatted).
  - `mypy .`: no issues in 330 source files.
  - `pytest -m 'not slow'` with CI's 65% coverage gate (3 workers): 5,004 passed, 9 skipped, 0 failed; coverage 91.53%. The 9 skips are 8 macOS-only clipboard tests and 1 test that needs a git checkout (it passes in one).
  - `pytest -m slow --no-cov`: 202 passed.
  - Docs site: `npm ci`, `npm run build` (no broken links) and `npm run typecheck` pass.

- Each package ran its affected test files plus ruff and mypy. Before/after comparisons on the production paths:
  - P1: two-stage bootstrap run; models, eval rows, CSVs and `resolved_config.yaml` identical; cross-version resume both ways.
  - S1: self-play fingerprints byte-identical to main for two seeds and configs.
  - S2: at the old reward scales, the rewritten feudal script's final weights are bit-identical to those of the script before the rewrite (already feudal-only on this branch, so not main's script).
  - V1: 24 pinned-map env cases bit-identical; G2: 24 trajectories identical, and 84 initial states equal apart from the newly recorded `map_file` (59 byte-identical).
  - V2: 7,148 greedy actions unchanged; 9,600-action executor parity. E2: 247,005 Wilson cases.
  - E0: old-vs-new tiny curriculum gives byte-identical eval, stall and sanity lines; a run interrupted under the old code resumes under the new one.
  - E1: a run started on the old tree, SIGKILLed and resumed with the new code completes with the same eval steps as an uninterrupted run.
  - Z2: stopped-and-resumed AlphaZero equals an uninterrupted same-seed run. Z1, Z3: pre-PR checkpoints load (or are refused with the removal message) as intended.
  - G1: the full 26,250-game ladder cache replayed under the new rule.
- The second review of the branch checked, independently of the package runs:
  - All 71 base config files and 72 base-code `to_dict()` dumps load under the new code.
  - Tiny 3-stage curricula run on main and on `8c39dbb`: all 13 model zips have identical weights and the CSVs are byte-identical; trajectories diverge only from `6e04b29`, the declared engine rule change.
  - Base-written run directories SIGKILLed or SIGTERMed and then continued with `--resume` (without `--strict`) end with final weights identical to main resuming them; `evaluate_checkpoint` and `eval_agent` give identical results.
  - `--check-only --strict` passes on every `configs/ppo/*.yaml` except `skirmish_bc_selfplay.yaml` (placeholder warm-start path; it fails on main too).
  - An eval worker SIGKILL gives `EvalWorkerError` within 1 s.
  - 315 single-file corruptions of run artifacts: no case where main succeeded and the new code failed. Wilson bit-identical over 28,820 cases; `classify_run` over 384 synthetic directories.
  - 84 vec-env trajectory cases identical to main once the engine rule commit `6e04b29` is reverted; with it, 11 differ, all through that rule. A fuzz of 120,000 `env.step` and 100,000 `execute_game_action` calls let no exception escape.
  - 40 runs started in the same second got 40 `RunContext` directories; real SIGTERM / SIGINT on the three `RunContext` trainers exit 143 / 130.
  - Bootstrap-to-self-play hand-off: 768 steps continued to 1,280.
  - `vertex_train.py` against a fake GCS returns 2 / 1 / 74 as documented.
  - With pygame, cv2, imageio and `google.cloud` blocked, every entry point and a default tiny bootstrap run work.
- The fix-up packages re-ran each second-review repro on copies of the reviewers' run directories (see [Second review of the branch](#second-review-of-the-branch)); the third review ran its own end-to-end checks against `8d9b90e`, and the final check against `ec726ce` and `8d9b90e` (see [Third review of the branch](#third-review-of-the-branch)).

Not verified:
- Docker only through `.github/workflows/docker.yml` on this PR: both images build and its smoke steps pass (the packages import, the training image has its assets, and `train_bootstrap.py --check-only` runs through the entrypoint). No training ran inside an image, and nothing was pushed.
- No real GCS, Vertex or gcloud.
- No full-size training run. The starter config was not trained to promotion, so whether an argument-less Vertex job ends with exit 0 or exit 3 is unknown.
- AlphaZero has not been shown to learn; every tiny-run game was cut at the action cap.
- No full-size BC build (380 / 290 episodes, 60 epochs); the `--build-bc` example in `docs/vertex_training.md` was not run.
- CPU only; GPU behaviour and determinism are untested.
- Notebooks were only partly executed.
- The GUI replay viewer was checked only through tests under the dummy SDL driver.
- Shell scripts were not checked under bash 3.2.

---

## Second review of the branch

The branch was reviewed a second time as a whole, against `8d9b90e`, in six areas: configuration and run records, env and bots, production paths, reporting and infra, behaviour cloning, and the game. It produced 23 findings: 3 high, 9 medium, 11 low. The findings of the behaviour-cloning and game areas were re-checked by a second reviewer, who lowered `bc-1` from medium to low and found two more (`bcv-m1`, `game-verify-1`); those of the other four areas were reproduced again, on copies of the reviewers' run directories, by the package that fixed them. All 23 were fixed, by FX1, FX2, FY1, FZ, FB and FG. The three high findings and five of the medium ones shared one root cause, the then-open half of `cfg-7`: the branch changed defaults in config sections the curriculum runner never reads (`feudal`, `self_play`, `alphazero`), and the resume check, the seed-group digest and the replicate check compared the whole default-expanded config, so run directories and seed groups written by `main` looked like a different config to the new code. Plain `--resume` of a base-written run without `--strict` worked and gave identical weights; the documented launcher path did not.

### cfgrun-1 (high): Run directories and seed groups written by the base commit cannot be continued by the production launcher: unrelated config-default changes count as a different config

Fixed by FX1. The seed-group digest covers only `bootstrap.consumed_config`, what `train_bootstrap.py` reads, and `seed_group.json` records `config_digest_scheme: 2`. A group recorded before the scheme is not refused on its digest: the launcher prints a note, compares the launch config with a started seed's `resolved_config.yaml` (the comparison the trainer makes), refuses a real difference unless `--force`, and re-records the digest. The resume check compares the same view, so the documented continuation works. A launch without `--group` refuses while an unfinished pre-versioning group has the same tag (`--new-group` overrides). Test: `tests/test_seed_runs.py` `TestAGroupTheBaseCommitLaunched`, on a group the base commit launched (`tests/data/base_8d9b90e_group`). Repro: a copy of the reviewer's base-launched group, continued with the command the base code printed, resumed seed 5 at `starter_simple` from its `latest.zip`; the next `--dry-run` passed on the re-recorded digest. Later, R3A refuses a started seed's record that exists but cannot be read (`records-verify-m1`) and `0fbd904` makes that comparison in the repository root, where the children run (`r4rbv-m1`).

### cfgrun-2 (medium): summarize_seeds fails the replicate check for a group that mixes base-written and new-written runs of the same config (13 spurious differences)

Fixed by FX1, with `prod-3` and `reportinfra-3`. The replicate check skips the `feudal`, `self_play` and `alphazero` sections (`REPLICATE_UNREAD_SECTIONS`); `tests/test_cross_version_records.py` `TestReplicateCheck` compares a record the base commit wrote with one this code writes. Repro: `summarize_seeds.py` on the reviewer's base-written and new-written interrupted runs exits 0, replicate check ok. R3A also skipped `env.map_file`, `env.opponent` and `env.opponent_kwargs` (`records-1`).

### cfgrun-3 (medium): train_self_play.py: a second SIGTERM ('send it again to exit now') hangs the process forever with SubprocVecEnv workers, and no run_status.json is written

Fixed by FY1, in `RunContext`. A second SIGTERM / SIGINT writes `run_status.json` (`status: interrupted`, `forced: true`, `exit_code` 128+signum) before the run unwinds. `RunContext.close()` and `close_resource()` end the `SubprocVecEnv` workers (terminate, a bounded join, then kill) instead of calling `SubprocVecEnv.close()`, which waits on the worker pipes; self-play and bootstrap's stage envs use them. A process still unwinding 3 s after the forced exit (`FORCED_EXIT_TIMEOUT`) is ended with `os._exit(128+signum)`. Tests: `tests/test_run_context.py` `TestForcedExit` and the new `tests/test_trainer_forced_exit.py` (real SIGINT and SIGTERM to a subprocess whose workers are mid-step, plus a slow real-trainer test). Repro: 10 double-SIGTERMed self-play runs each ended within 1.3 s and wrote `run_status.json`; 10 bootstrap runs exited 143 in about 1 s. Later, R3C1 joins the workers it kills (`trainers-1`) and records a run that had called `finish()` as completed and forced (`trainers-2`).

### cfgrun-4 (medium): train_self_play.py --resume-from of a multi_discrete checkpoint (the base default) now fails with 'Action spaces do not match' after the run directory is created

Fixed by FY1. `--resume-from` takes `action_space_type` (and `max_flat_actions` for a `Discrete` space) from the checkpoint instead of the `flat_discrete` default. A different explicit `--action-space` / `--max-flat-actions`, or the `env.*` entry in `--config`, is a usage error (exit 2) before the run directory exists. Test: `tests/test_self_play_resume.py` `TestResumeFollowsTheCheckpointsActionSpace`. Repro: the reviewer's base-written `multi_discrete` run resumes (exit 0, 384 to 512 steps); with `--action-space flat_discrete` it exits 2 and creates no run directory.

### cfgrun-5 (low): Shaping/discount pairing rule rejects configs the feudal and AlphaZero trainers would only ignore, and counts env.reward_config when every stage zeroes the potentials

Fixed by FX1. `train_feudal_rl.py` and `train_alphazero.py` validate their config as their own algorithm (`validate_as`), so an unlabelled config with an unpaired setting gives a warning and an ignored-field report instead of a `ValueError`. For a curriculum-labelled config with stages, only each stage's resolved reward config counts, not `env.reward_config`; a `self_play` or `mixed` config with stages is still held to `env.reward_config`, which that trainer runs. The reviewer's zeroed-stage `bootstrap_validation.yaml` variant passes `--check-only`; labelled `self_play` it is still refused. Test: `tests/test_turn_shaping_pairing.py`. Open: `train_alphazero.py` prints the warning twice.

### cfgrun-6 (low): Docs still link to the removed sweep configs; configs/README.md gives the wrong range for the archive

Fixed by FX1. `docs/bootstrap_lessons_learned.md` names the removed sweep files in the `git show 8d9b90e:configs/ppo/bootstrap_sweep/<file>` form, and `configs/README.md` gives the archive as 59 variants, v01 to v54.

### envbots-1 (medium): MCTS most-visited-edge rule (azbc-7) makes the same AlphaZero checkpoint end its turns about twice as early and lose all its wins against SimpleBot; declared only as 'can differ'

Fixed by FZ, which restored main's temperature-0 rule: the policy index with the most visits summed over its edges (the argmax of the folded distribution the policy head is trained on; a tie goes to the lower index, so `end_turn`, the last plane, loses it), then the most-visited edge within that index. The temperature-0 code in `MCTS.select_action_with_info` is main's verbatim, so this PR no longer changes greedy play; only its comment and docstring are new (the rest of `mcts.py` keeps the branch's other changes). FZ measured four rules with `AlphaZeroBot` at temperature 0, 24 games per cell (four 6x6 maps: the starter and beginner maps and two hand-made variants; both seats, three seeds, 12 turns). With the base-commit checkpoint, wins / draws / losses for main's rule against azbc-7's edge rule: 11 / 13 / 0 against 1 / 23 / 0 versus SimpleBot at 30 simulations, 14 / 10 / 0 against 0 / 24 / 0 at 100 simulations, and 2 / 17 / 5 against 0 / 1 / 23 versus MediumBot. Main's rule was best or tied in every cell but one close case. Both checkpoints measured were weak (the base one trained 2 iterations at 4 simulations), so the absolute numbers mean little. Tests in `tests/test_alphazero.py`: `test_mcts_greedy_vs_stochastic` rewritten with a seeded net, map and search, plus `test_mcts_greedy_takes_the_most_visited_index_not_the_most_visited_edge`, `test_mcts_greedy_takes_the_most_visited_edge_within_the_index` and `test_mcts_greedy_gives_an_index_tie_to_the_lower_index_so_end_turn_loses_it`; the most-visited-index and within-index tests fail under azbc-7's rule.

### envbots-2 (low): train_feudal_rl.py --resume of a run written by the base commit silently continues with reward_scale 0.001 / intrinsic 0.1 instead of the run's recorded 1.0 / 1.0

Fixed by FY1. A feudal `--resume` keeps the checkpoint's `reward_scale`, `intrinsic_reward_scale` and `worker_reward_alpha`, read from the checkpoint's new `training_state['reward_settings']` or, for an older checkpoint, from the `config.json` beside it or one directory up. A flag on the command line wins, with a WARNING naming both values; a `--config` value gives way with a WARNING, because the shipped `feudal_rl.yaml` itself changed `reward_scale`; a default gives way with an INFO line. `config.json` records `resume.recorded_reward_settings`. The same audit of self-play found `min_win_rate_for_pool` (0.55 on `main`, 0.0 now): a resume with `--use-opponent-pool` keeps the resumed run's value unless the flag is given. Tests: `tests/test_feudal_trainer.py` `TestResumeKeepsTheRewardSettings` and `tests/test_self_play_resume.py` `TestResumeKeepsThePoolGate`, with runs recorded at the old values. Repro: the base-written feudal run resumes at 1.0 / 1.0, and the base-written self-play run keeps 0.55.

### prod-1 (high): Launcher resume (--config + --resume-if-exists) of an interrupted run written by the base commit is refused: unread feudal/self_play defaults count as a config difference

Fixed by FX1. The resume check compares only the `bootstrap.consumed_config` views of the two configs (`RESUME_NONMATERIAL_PATHS` is now only `ppo.device`), so the `feudal` / `self_play` / `alphazero` sections, `logging`, `total_timesteps`, `algorithm`, `env.map_file`, `env.opponent` and `env.opponent_kwargs` no longer count. Tests: `tests/test_cross_version_records.py` `TestResumeGuard`, against the record the base commit wrote, and `TestConsumedConfig`. Repro on a copy of the reviewer's base-written run: `--check-only` exits 0 (was 1) and the full run completes the curriculum from `s2_mixed`.

### prod-2 (medium): `--resume <base-written dir> --strict` (no --config) crashes with IgnoredConfigFieldError on the run's own recorded defaults

Fixed by FX1. A config loaded from the run's own `resolved_config.yaml` (`--resume RUN` without `--config`) is not checked for ignored fields, and an `IgnoredConfigFieldError` that remains is a usage error (exit 2). Test: `tests/test_train_bootstrap_cli.py` `TestARunTheBaseCommitRecorded::test_resume_strict_reads_the_runs_own_record_without_complaint`. Repro: `--resume <base-written run> --strict` passes `--check-only` and completes the curriculum (was a traceback). Open: `--resume RUN --set <unread key> --strict` is therefore not reported.

### prod-3 (medium): summarize_seeds replicate check fails for a seed group mixing base-written and new-written run dirs of the same config

Fixed by FX1, with `cfgrun-2` and `reportinfra-3` (`REPLICATE_UNREAD_SECTIONS`). Repro: `summarize_seeds.py` on the reviewer's base-written and new-written run directories exits 0, replicate check ok (was 1).

### reportinfra-1 (high): A run directory written by the base commit can no longer be resumed with the documented command (--resume-if-exists --config ... --strict)

Fixed by FX1, with `prod-1` and `prod-2`. Repro on a copy of the reviewer's base-written run: `--config <its config> --seed 3000 --resume-if-exists --strict` exits 0 and completes the curriculum (was exit 1), and `--resume <dir> --strict` completes too (was a traceback). Test: `TestARunTheBaseCommitRecorded`.

### reportinfra-2 (medium): run_seeds refuses to continue a seed group launched by the base code: config digest mismatch on an unchanged YAML

Fixed by FX1, with `cfgrun-1`. Repro on a copy of the reviewer's base-launched group: `--dry-run` exits 0 (was 2), and the real continuation resumed seed 0 to completion (seed 1000 was already complete). Test: `TestAGroupTheBaseCommitLaunched`.

### reportinfra-3 (medium): summarize_seeds replicate check fails (exit 1) for a group mixing a base-written seed and a new-written seed of the same config

Fixed by FX1, with `cfgrun-2` and `prod-3`. Repro: `summarize_seeds.py` on the reviewer's two seeds exits 0 (was 1 with 13 differences, all in the `feudal`, `self_play` and `alphazero` sections). Test: `TestReplicateCheck::test_a_group_finished_by_newer_code_is_still_one_configuration`.

### reportinfra-4 (low): New docker.yml workflow does not run when the code its smoke steps execute changes

Fixed by FX2. The push and pull-request filters of `.github/workflows/docker.yml` also cover `reinforcetactics/**`, `scripts/cloud/**`, `scripts/train/train_bootstrap.py`, `configs/ppo/**` and `maps/**` (the `--check-only` smoke reads the maps); `workflow_dispatch` is kept. The tournament image pre-installs matplotlib, so its comment that the pre-installed dependencies cover the package is true again. Test: the new `tests/test_docker_images.py` (the smoke steps' files and the training entry point trigger both filters; docs, notebooks, tests and README alone do not; every core dependency in `pyproject.toml` is pre-installed in the tournament image), which fails on the old files. The workflow itself has still not run.

### Behaviour cloning and the game

| id | severity | problem | outcome |
|---|---|---|---|
| bc-1 | low (filed medium) | `--build-bc --check-only` said "Config OK" for a scenario file the real run refuses or cannot find; the real run then crashed after creating the run directory, and so did every `--resume-if-exists` relaunch | FB: the scenario check runs under `--check-only` and before anything is written (misfit exit 1, missing or unloadable file exit 2). `tests/test_train_bootstrap_bc_preflight.py` `TestBuildBcPreflight`, including a crashed relaunch fixed by a corrected file. |
| bc-2 | low | `--check-only` accepted a warm start whose spaces or architecture do not fit the config; the real run failed after writing the run directory | FB: the warm start is loaded into the first stage's freshly built model with an exact match before a fresh run or a resume with no checkpoint (exit 1). Tests with a 6x6 checkpoint in an 8x8 config and a `net_arch` mismatch. |
| bc-3 | low | The held-out BC metrics reported end_turn recall but not precision; `end_turn_weight` 30 makes the clone over-predict end_turn about 2.2x | FB: end_turn precision and the predicted and label end_turn shares, overall and per seat, in `evaluate_bc`, `BCStats`, the epoch line and the JSON; `end_turn_weight` unchanged. `tests/test_imitation_dataset.py`. |
| bc-4 | low | On `train_bootstrap.py --build-bc` the per-seat sanity JSON was never written, `bc_config` was `{}`, and `--skip-plots` dropped all BC JSON | FB: the four JSON files are always written, with the same eight `bc_config` keys as `build_bc_warmstart.py` (`imitation.bc_config_record`); `--skip-plots` skips only the PNGs. |
| bc-5 | low | `make_warm_started_model` with a `VecEnv` inferred default settings and recorded `multi_discrete` demos for a flat env | FB: reads a `DummyVecEnv`'s first env and refuses a `VecEnv` whose envs live in other processes. `tests/test_imitation_env_agreement.py`. |
| bcv-m1 | medium (re-check) | The replicate check failed every `--build-bc` seed group: each seed records its own in-run `warm_start_path` | FB: a warm start inside the run's own directory is compared by its path there. `tests/test_run_summary_build_bc.py`. R3A then compared the BC build settings instead (`removal-1`). |
| game-1 | low | `notebooks/balance_analysis.ipynb` still called the removed `FileIO.load_map_with_metadata` | FG: the dead fallback in the video cell is removed; a check of all seven notebooks for references to removed names finds none. |
| game-verify-1 | low (re-check) | The G1 rule also restores a structure whose non-hasted seizer walked off and died to a counter-attack in the same turn, for every driver; undeclared, and the G1 notes said the RL env was unchanged for non-hasted units | FG: no engine change; declared under [Changed behaviour](#changed-behaviour-of-existing-commands). New cases in `tests/test_engine_invariants_core.py`, one through `StrategyGameEnv.step` on `maps/1v1/beginner.csv`: on `8d9b90e` the tower stays at 15 / 30 HP, at the tip it is restored to 30 / 30. |

### Known-open items fixed in the same round

- FX1: an unpaired `--set` shaping override exits 2 with one line naming the config, no traceback; `--check-only` on `skirmish_bc_selfplay.yaml` exits 2 with one line naming the missing `warm_start_path`. It passes with `--build-bc --bc-scenarios configs/imitation/bc_skirmish_warmstart.yaml`; since FB, `--build-bc` with the default 6x6 scenarios is refused for this 8x8 config (exit 1).
- FX2: `_plan_resume` reconciles a manifest that is ahead of `latest.zip` (the trainer side of `infra-23`), `policy_summary.json` is written atomically, the two scheduler tests of `tests/test_seed_runs.py` are deterministic, and the `run_summary` CLI test pins the report clock with `SOURCE_DATE_EPOCH`.
- FY1: the rest of `env-2` (one generated map for every env of a self-play or feudal run).
- FY2: `evaluation._predict_step` reads `.distributions`, so seeded stochastic `multi_discrete` evaluation samples from the per-episode generator; a deterministic evaluation resamples after a rejected action (`resampled_actions`; a fresh `multi_discrete` model's deterministic episodes, which ran to the 100-step cap on every seed, now end in about 12 steps); `saved_policy` keeps a recorded `map_seed`; checkpoints under `snapshots/` read the run's `config.json`; the `ModelBot` fallback cap is 500, not 50; `bot_ladder.py` uses `load_model_file` and `build_model_bot`; a failed eval replay write is a warning; `storage.py` imports the shared `PARTIAL_SUFFIX`; `masking._documents_env_kwargs` is deleted; the AlphaZero resume map check uses `new_game`; the stuck-worker test is deterministic and `close()` kills a surviving worker; BC `val_*` series are plotted.

---

## Third review of the branch

After the fix-ups (up to `ec726ce`) the branch was reviewed a third time as a whole, against `8d9b90e`, in five areas: run records and reporting; trainers, evaluation and model bots; the LLM removal and behaviour cloning; a whole-branch sweep for dangling references and weakened tests; and the production path end to end at tiny scale, against the base. Each area's findings were re-checked by a second reviewer who tried to refute them.

It produced 17 findings: 11 from the reviewers and 6 more found in the re-check. All are low after the re-check (`removal-1` was filed as medium and lowered); none was refuted. What held up:
- Production path end to end on CPU at tiny scale, on the tip and on the base: `train_bootstrap.py` (`--check-only` on every `configs/ppo` file; a 24-stage stall, exit 3, with bit-identical gate evals and weights, the sanity reward differing only through the declared structure-reset rule; a 3-stage pass with identical weights; SIGTERM mid-stage and resume); `run_seeds.py` launch, continuation and `summarize_seeds --require-all-seeds`, also of base-written groups; `evaluate_checkpoint` on final, best and latest checkpoints with the same numbers as the base, except one stochastic seat of a `latest.zip`, which differs through the same structure-reset rule; a base-written interrupted run resumed, evaluated and summarised; the 8 committed saves and 5 base-GUI-style saves load, play, save and reload as on the base; `scripts/tournament.py` with four scripted bots and a model bot identical to the base, and all 20 replays play back to their recorded winners.
- Records: on a base-written run, each of 20 changed settings the runner reads was refused, and unread ones were accepted; the base fixture rebuilt from its recipe gives a byte-identical `resolved_config.yaml` and the same digest.
- Trainers: a base-written checkpoint evaluated the same at base and tip apart from the declared value-target change; ladder boards and AlphaZero-vs-SimpleBot games were the same at base and tip; forced exits ended with 143 in under 1 s for feudal, self-play and bootstrap.
- Removal: the GUI driven headless with a base-era `settings.json` and a save with an LLM-bot seat; the Docker runner on the tip config and on the base LLM config; a scripted-only tournament identical at base and tip.
- Sweep: 131 modules import from an installed copy with the repository off `sys.path`; every documented command parses with the real parsers, apart from placeholders; every logging ratchet list shrank or kept its size.

| id | problem | outcome |
|---|---|---|
| records-1 | The replicate check still compared `env.map_file`, `env.opponent` and `env.opponent_kwargs`, which the resume check and the group digest treat as unread | R3A: `REPLICATE_IGNORED` lists them; a field-by-field test ties the ignored paths to `CONSUMED_CONFIG_FIELDS`. |
| records-2 | `train_bootstrap.py`'s own argument checks still exited 1 next to the new usage-error path (`--set foo` gave 1, `--set ppo.nosuch=1` gave 2) | R3B: every argument check and `preflight_config` failure exits 2 with one line (`TestArgumentErrorsAreUsageErrors`); exit 1 is left for runtime failures. R3A: a `--set` item without `=` passed through `run_seeds.py` is a usage error there too (exit 2, before any group directory or child is made; the launcher used to accept it, and then every child failed). |
| records-verify-m1 (re-check) | `run_seeds.py` treated a started seed's `resolved_config.yaml` that does not load as "no record", accepted a changed setting and re-recorded the digest | R3A: such a record refuses the launch (exit 2 unless `--force`, logged as `forced relaunch`); R3B: the trainer reports the same record in one line (exit 2). |
| trainers-1 | `close_resource` killed workers that outlived the timeout but never joined them | R3C1: it joins them after the kill; new test with workers that ignore SIGTERM. |
| trainers-2 | A run that had called `finish()` was recorded as interrupted if a second signal arrived while its envs were closing | R3C1: recorded as completed with `forced: true` and exit code 128+signum. |
| trainers-3 | A feudal resume on a generated map used the new run's seed, so a resume without the original `--seed` trained on another map | R3C1: feudal checkpoints record `map_seed` in `training_state` and a resume keeps it, with a WARNING when the run seed would give another. |
| trainers-verify-m1 (re-check) | Self-play's no-map warning and `self_play.yaml` still said every env plays its own random map | R3C1: both say every env plays one generated map chosen by the seed. |
| trainers-verify-m2 (re-check) | `bot_ladder.py` recorded a checkpoint's sha256 before any worker loaded it, so a file overwritten in between was played under the old hash | R3C2: each worker loads from the bytes it hashes and checks them against `meta.models`; a changed file gives errored games (exit 1). |
| removal-1 | The replicate check passed `--build-bc` runs built with different BC settings as "ok" | R3A: the BC build recorded under `charts/bc` is compared (`n_epochs`, `batch_size`, `learning_rate`, `end_turn_weight`, `val_fraction`, and per scenario `name`, `demonstrator`, `opponent`, `map_file`, `n_episodes`); a run without the record gets a note. |
| removal-verify-m1 (re-check) | The `--build-bc` preflight said "Config OK" for a scenario with an unknown bot or no episodes, and crashed on a non-integer `n_episodes` | R3B: `load_scenarios_from_yaml` checks the values before any episode; exit 2 with one line. |
| dangling-1 | Config comments, a living checklist and test comments still named the deleted `constants.py` | R3D: they name `reinforcetactics/rules.py`; a dated session log is left as written. |
| dangling-2 | `evaluation.py` kept its own copy of the capture types that `artifacts.py` now holds | R3C2: it imports `artifacts.CAPTURE_TYPES`; `tests/test_eval_row_schema.py`. |
| dangling-3 | Unused or write-only leftovers added on the branch: `run_state._RUN_FILES`, `RunState.raw_status`, `AlphaZeroTrainer.resumed_from` | R3A, R3C2: removed, with `ResolvedCli.file_config` and `run_context.worker_processes` (R3C1). |
| dangling-4 | `tests/test_documented_commands.py` skipped several doc sources and could not catch unknown `--set` keys or missing `--config` files | R3D: it also reads `examples/`, `docker/`, `benchmarks/` READMEs and the docs-site pages, covers `python main.py`, and checks `--config` paths and `--set` keys. |
| dangling-verify-1 (re-check) | The signal-handler logging ratchet could not see `RunContext._handle_signal`, a bound method | R3D: the check resolves bound-method handlers; new test. |
| dangling-verify-2 (re-check) | The `pyproject.toml` tqdm/rich comment pointed to deleted examples and a tqdm import that does not exist | R3D: reworded to the real callers (`train_self_play.py --progress-bar`, `notebooks/ppo_training.ipynb`, `run_curriculum`). |
| e2e-1 | A rollback to the attempt-start checkpoint dropped the stage-entry eval and never ran it again | R3B: the rollback measures again every eval block the checkpoint had not been through, the entry eval included; three tests in `tests/test_bootstrap_checkpoint_reconcile.py`. |

Also in `848fd1e`: the progress-bar dependency test in `tests/test_dependencies.py` runs again instead of skipping (it now sees `train_self_play.py`'s default-on `--progress-bar`); the map comment in `configs/feudal/feudal_rl.yaml` says every env plays one generated map and a resume keeps the checkpoint's; and `run_summary` recognises a `--build-bc` run fetched without its zips as having built its own warm start, by its `charts/bc` record.

### Final check

After the third-review fixes (`848fd1e`) and the docs commit (`abf0586`) were committed, those two commits were checked once more, against the previous tip `ec726ce` and against `8d9b90e`, in two areas (run records, reports, `train_bootstrap.py` and BC; trainers, evaluation, ladder, tests and docs), with each finding re-checked by a second reviewer. That found 6 low findings, all fixed in `0fbd904`:
- `r4rb-1`: the BC replicate check listed a scenario's `max_turns` as compared, but `scenario_stats.json` never records it (the test used a hand-made record). Dropped; a test now ties the compared keys to the real writer. A scenario's `max_turns`, `enabled_units`, `fog_of_war`, `demonstrator_player`, `weight` and `stochastic_tiebreak` are not compared, because they are not recorded.
- `r4rb-2`: `run_seeds.py fetch` now keeps `bc_warmstart.zip`. A `--skip-plots --build-bc` group written by the base code and fetched by an older fetch needs a re-fetch or `--allow-mixed` (documented in `docs/validation_run.md`).
- `r4rb-3`: `run_seeds.py`: a `--set` value that is not YAML is a one-line usage error (exit 2).
- `r4rbv-m1` (re-check): `run_seeds.py` compares a pre-versioning group's record in the repository root, where the children run, so a launch from another directory is not refused over relative map paths.
- `r4-tet-1`: `bot_ladder.py` refuses two checkpoint opponents with one label; before, it hashed and pinned only one of them.
- `r4-tet-v1` (re-check): the docs-site standings example shows its `errors` key, and the archive note no longer says 0.1.0 keeps logs.

What held up in that check: a 30-row exit-code matrix is unchanged against the previous tip except the declared 1 -> 2 moves; every shipped config with `--build-bc --check-only` gives the same exit code as before; real 2-seed `--build-bc` groups through `run_seeds.py` (written by the tip, by the previous tip, and mixed) report ok; a normal resume gives final weights byte-identical to the previous tip; the ladder gives identical results at the tip and the previous tip for bootstrap, self-play, feudal and AlphaZero checkpoints; and `RunContext`'s record and the process exit code agree in the trainers' paths (the two exceptions, which no trainer path reaches or which predate these commits, are under Known open). The docs site builds.

---

## Appendix: finding index

One row per first-round finding. Severity as finally assessed. Verdict: `confirmed`, `corrected` (confirmed with corrections), `re-check` (found in the re-check). Outcome: the packages that implemented it and whether it is done or partial (see the package table at the top), or `deferred` / `no change needed`.

| id | sev. | title (shortened) | verdict | outcome |
|---|---|---|---|---|
| cfg-1 | medium | Argparse defaults disagree with the dataclass defaults | corrected | D0b, S2, Z2: done |
| cfg-2 | medium | Each trainer re-implements the same argv-to-validated-config block; propose ... | corrected | D0b, S2, Z2: partial (bootstrap keeps its own parser) |
| cfg-3 | medium | EnvConfig-to-env-kwargs is hand-written in 5 places with different field sets | confirmed | D0a, P1, S1, S2: done |
| cfg-4 | medium | The masked flat baseline (the README's `--config` ... | confirmed | A2b: done (path removed) |
| cfg-5 | medium | eval.eval_freq and eval.checkpoint_freq mean vec-env calls in the flat ... | confirmed | A2b: done (path removed) |
| cfg-6 | low | `train_bootstrap.py --check-only` prints "Config OK" for configs that crash ... | corrected | E1: done |
| cfg-7 | low | Three different definitions of which config fields matter | corrected | deferred; mostly done later by FX1, R3A (follow-up 1) |
| cfg-8 | medium | scripts/build_bc_warmstart.py duplicates the library BC builder with its ... | corrected | A1: done |
| cfg-9 | medium | Explicit CLI flags the selected mode never reads are accepted silently | confirmed | A2b: done |
| cfg-10 | medium | AlphaZero --resume silently ignores hyperparameter flags and config values | corrected | Z2: done |
| cfg-11 | low | `main.py --mode train` and examples/ bypass the config system | corrected | I2: done (path removed) |
| cfg-12 | low | train_feudal_rl keeps the loaded config instead of the effective one | corrected | A2b: done |
| cfg-13 | low | run_seeds always passes --device | confirmed | C1, P1: done |
| cfg-14 | low | Optional: bootstrap_validation.yaml and self_play.yaml hand-copy ... | confirmed | deferred |
| cfgv-1 | medium | README's "Feudal RL" command trains an unmasked flat PPO baseline for 10M ... | re-check | A2b: done |
| cfgv-2 | medium | AlphaZero --resume without flags resets the iteration budget | re-check | Z2: done |
| cfgv-3 | low | Three trainers name run directories by second with exist_ok=True | re-check | D0b, S2, Z2: done |
| env-1 | medium | Env construction kwargs are hand-forwarded through about 19 lists; several ... | corrected | D0a: partial (validated keyword arguments, no EnvSpec type); adopted by P1, S2 |
| env-2 | high | `map_file: null` gives train workers and the eval env different maps | corrected | V1: partial; rest done by FY1, FY2 |
| env-3 | medium | `env.per_turn_potential` and `ppo.turn_discounting` are only correct together | confirmed | V1: done |
| env-4 | medium | `render()` in rgb_array mode returns a stale frame | corrected | V1: done |
| env-5 | medium | The unmasked flat PPO baseline builds its VecEnv with no Monitor | confirmed | A2b: done (path removed) |
| env-6 | low | multi_discrete is still the default and the "Default recommended" config | corrected | A2b, S1, V1: partial (library default still multi_discrete) |
| env-7 | medium | No env-level contract test | confirmed | V1: done |
| env-8 | low | `validate_action_mask` raises on every env the factories return and never ... | corrected | D0a: done |
| env-9 | low | Env schema constants are defined in 4-10 places each | confirmed | deferred |
| env-10 | low | Dead `hierarchical` action space on the env, and unvalidated action inputs | corrected | V1: done |
| env-11 | low | Throughput: no env-side foot-gun; the one avoidable cost is building the ... | corrected | deferred (no change) |
| env-verify-1 | medium | `train_feudal_rl.py --mode flat --use-action-masking` never seeds the model | re-check | A2b: done (path removed) |
| env-verify-2 | medium | A self-play opponent factory that raises is swallowed | re-check | S1: done |
| env-verify-3 | low | Legacy `main.py --mode train` is an unmasked | re-check | I2: done (path removed) |
| env-verify-4 | low | Behaviour-cloning demos draw a new unseeded random map per episode | re-check | Z3: done |
| env-verify-5 | low | Catch-all in `execute_game_action` turns unexpected engine exceptions into ... | re-check | V1: done |
| boot-1 | medium | Resume loads the checkpoint without applying cfg.ppo | confirmed | E1: done |
| boot-2 | low | No check that a stage's budget can reach `patience` gate evals; an ... | corrected | E1: done (warn-only) |
| boot-3 | medium | Resume-critical resolved_config.yaml is written by callers in three ... | corrected | E1: done |
| boot-4 | low | Unnormalised returns let the value gradient dominate the shared trunk | corrected | deferred |
| boot-5 | low | `--resume <stalled run> --check-only` reports Config OK while the real ... | confirmed | E1: done |
| boot-6 | low | A stalled run can only be continued by hand-writing a config | corrected | deferred |
| boot-7 | low | best_eligible_after ignores min_timesteps_before_promotion | corrected | E1: done |
| boot-8 | low | Run record miscounts: stages_completed includes the stalled stage | corrected | E1: done |
| boot-9 | low | About 13 hand-rolled .partial + os.replace blocks across 8 modules | corrected | C2, P1, G3, FX2, FY2: partial (five hand-rolled renames remain) |
| boot-10 | low | bootstrap.py is 3185 lines with an 829-line `_run_curriculum_body`; the ... | confirmed | deferred |
| boot-11 | low | No test resumes a real model after SIGKILL or checks cross-artifact ... | corrected | E1: done |
| boot-v1 | medium | A fresh start with --output-dir pointing at an existing run silently trains ... | re-check | E1: done |
| boot-v2 | medium | --resume fails with a traceback when warm_start_path no longer exists | re-check | E1: done |
| boot-v3 | low | No way to declare a fixed-budget stage | re-check | deferred |
| eval-r01 | medium | ModelBot and AlphaZeroBot swallow every turn exception; the ladder and ... | corrected | V2: done |
| eval-r02 | medium | Eval pool: a worker exception or death surfaces as a bare BrokenPipeError | corrected | E2: done |
| eval-r03 | medium | Saved-policy evaluation silently plays a different game from the one the ... | corrected | E2: partial (no settings stamp in the checkpoint) |
| eval-r04 | medium | The confirmation eval of best_model.zip leaves the seeded sampling path | confirmed | E2: done |
| eval-r05 | medium | Progressive screening overwrites stall traces and eval replays | confirmed | E2: done |
| eval-r06 | low | A stochastic ModelBot samples from the unseeded global torch stream | corrected | V2: done |
| eval-r07 | low | policy_health value_mae / value_bias compare a discounted V(s0) with the ... | confirmed | E2: done |
| eval-r08 | medium | Three copies of the eval episode loop and aggregation | confirmed | deferred (E2: parity check failed) |
| eval-r09 | medium | Four post-hoc checkpoint evaluators with four output shapes; the ... | confirmed | E2: done |
| eval-r10 | low | Three Wilson implementations and three paired-seat interval implementations ... | corrected | E2: partial (gate, checkpoint eval and reports share `stats.py`; `bot_ladder.py` keeps its copies) |
| eval-r11 | low | ModelBot keeps a dead 95-line mask builder and a 210-line copy of the env's ... | confirmed | V2: done |
| eval-r12 | low | The bot-vs-bot game loop exists three times with three different stall and ... | confirmed | deferred |
| eval-r13 | medium | Tests do not cover the eval failure paths that were reproduced | confirmed | E2: done |
| eval-r14 | low | Eval seed offsets are scattered literals and the held-out seed check does ... | corrected | deferred |
| eval-v01 | medium | ModelBot plays a checkpoint on a board with a different roster and turn clock | re-check | V2: done |
| eval-v02 | low | ladder.json does not record the identity of model checkpoints | re-check | V2: done |
| eval-v03 | low | ModelBot caps a turn at 50 actions when the checkpoint records "unlimited" | re-check | V2: done |
| rep-1 | medium | Six run-outcome classifiers disagree on the same run dir (CL-01, §4.3) | corrected | C2, P1: partial (saved_policy keeps its own final-stage lookup) |
| rep-2 | medium | report.md and the notebook CSV classify the same stage differently | corrected | C2: done |
| rep-3 | medium | Three reader copies with three error policies; malformed rows silently ... | corrected | C2, P1: done on the bootstrap path |
| rep-4 | medium | One NaN in an eval row crashes summarize_seeds after 5 of 6 files are written | confirmed | C1: done |
| rep-5 | medium | report.md hides a NaN/inf training divergence; two train_metrics.csv ... | confirmed | C1: done |
| rep-6 | medium | Seeds listed in the group manifest but without a run dir vanish from report.md | confirmed | C1: done |
| rep-7 | medium | Stochastic and greedy win-rate intervals in one row use different CI ... | confirmed | C1: done |
| rep-8 | medium | Legacy steps_to_promotion fallback undercounts by one eval interval | corrected | C1: done |
| rep-9 | medium | Tournament standings are ranked by order-dependent incremental Elo; balance ... | corrected | deferred |
| rep-10 | low | --resume-if-exists prints the point win rate as 'peak gate WR' against the ... | confirmed | E1: done |
| rep-11 | low | Wilson, Bradley-Terry and diff_paths exist in 2-4 copies with no drift ... | confirmed | deferred |
| rep-12 | low | bot_ladder scores unfinished and unknown-end games as draws in W/D/L and ... | corrected | deferred |
| rep-13 | low | Across-seed statistics: t-intervals leave the valid range and ... | confirmed | deferred |
| rep-14 | medium | No writer-to-reader round-trip test | corrected | C2: done |
| repv-1 | medium | summarize_seeds --glob accepts any directory as a run | re-check | C1: done |
| repv-2 | low | per_stage.csv and comparison.csv round step counts to 6 significant digits ... | re-check | C1: done |
| repv-3 | medium | The consolidation plan must satisfy the exact logging ratchets | re-check | C2: done |
| arch-1 | high | No shared run contract: only bootstrap has a lock | corrected | D0b, S2, Z2: partial (bootstrap keeps its own run scaffolding) |
| arch-2 | high | SIGTERM handling differs per trainer | corrected | D0b, S2, Z2: done |
| arch-3 | medium | Run directories collide: concurrent self-play/feudal runs share a ... | corrected | D0b, S2, Z2: done |
| arch-4 | medium | `--seed` does not make the flat MaskablePPO baseline or AlphaZero ... | corrected | D0a, S2, Z2: done |
| arch-5 | medium | `--eval-freq` and `--checkpoint-freq` mean vec steps in the flat baseline ... | confirmed | A2b: done (path removed) |
| arch-6 | medium | `train_feudal_rl.py --mode flat` silently ignores `--resume` | confirmed | A2b: done |
| arch-7 | medium | Self-play and feudal training loops live in scripts and are re-implemented ... | confirmed | deferred |
| arch-8 | medium | The image's default command and the README path are the legacy CLI trainer | confirmed | I2: done |
| arch-9 | medium | MaskablePPO construction is written out five times with different seed | confirmed | D0a, P1, S1, Z3: partial (`ppo_training.ipynb` model cell still builds by hand) |
| arch-10 | medium | The EnvConfig to env-kwargs mapping is spelled out in six trainer-side ... | confirmed | D0a, P1, S2: done |
| arch-11 | medium | Device resolution has four copies and only bootstrap can limit torch ... | corrected | D0a, P1, S2, Z2: done |
| arch-12 | medium | scripts/build_bc_warmstart.py is a drifted copy of ... | corrected | A1, Z3: done |
| arch-13 | medium | The seed launcher and run-state readers are hard-wired to train_bootstrap | confirmed | deferred |
| arch-14 | medium | No end-to-end test of the flat baseline | confirmed | A1, D0b, S2, Z2: partial (per-trainer tests; no single cross-trainer test) |
| missed-1 | medium | Self-play `--resume-from` treats `--total-timesteps` as additional steps ... | re-check | S1: kept additive and documented (D0b change reverted) |
| missed-2 | medium | The unmasked flat PPO baseline has no Monitor wrapper | re-check | A2b: done (path removed; same as env-5) |
| missed-3 | medium | AlphaZero `--resume` silently starts with an empty replay buffer | re-check | Z2: done (same as azbc-3) |
| missed-4 | medium | Stop-at-next-safe-point signal handling can be SIGKILLed on Vertex before ... | re-check | D0b, S2, Z2: done (stop at the next step) |
| missed-5 | low | New `reinforcetactics/` modules tested only through subprocess runs put the ... | re-check | C2, D0a, D0b: done (direct unit tests) |
| game-1 | medium | Vacated-structure HP reset depends on who drives the engine | corrected | G1: done |
| game-2 | medium | Replay and invariant tests never compare structures | corrected | G1: done |
| game-3 | medium | Seven GameState construction sites each load the map and pass options ... | corrected | G2, FY2: partial (tournament fog/overrides fields) |
| game-4 | medium | Game setup accepts invalid enabled_units | corrected | G2: done |
| game-5 | medium | Two replay game_info writers with different keys | confirmed | G3: done |
| game-6 | medium | Bundled scenario saves load with id-less units; replays of games continued ... | confirmed | G3: done |
| game-7 | medium | Four name-to-bot factories accept different names | corrected | G3: done |
| game-8 | low | Seven of the 20 maps in maps/1v1 are scenario-only (no buildings) | corrected | G2: done |
| game-9 | low | Purchase menu prices and affordability come from global UNIT_DATA | corrected | G2: done |
| game-10 | low | Rule constants duplicated outside rules.py | corrected | G1: partial (heal table only) |
| game-11 | low | Save and replay writers are non-atomic and report failure by ... | confirmed | G3: done |
| game-v1 | medium | Docker tournament runner silently drops bots with an unknown or unsupported ... | re-check | B2, G3: done |
| game-v2 | medium | Legacy `main.py --mode train` is a third | re-check | I2: done (path removed) |
| game-v3 | low | Two GUI tests write replay files into the working directory's ./replays on ... | re-check | G2: done |
| azbc-1 | high | AlphaZero cannot bootstrap | confirmed | Z2: done (opt-in material value; default still zero) |
| azbc-2 | medium | BC warm-start data is seat-1 only | confirmed | Z3: done |
| azbc-3 | medium | AlphaZero resume drops the replay buffer | confirmed | Z2: done |
| azbc-4 | medium | AlphaZero hyperparameters are hand-listed in four places that have drifted ... | corrected | Z1, Z2: done |
| azbc-5 | low | BC recorder silently drops engine-accepted demonstrations when the ... | corrected | Z3: done |
| azbc-6 | medium | scripts/build_bc_warmstart.py is a drifted copy of ... | corrected | A1, Z3: done (same as arch-12) |
| azbc-7 | low | MCTS greedy selection takes the best policy index, not the most-visited edge | corrected | Z2: done; reverted by FZ after envbots-1 |
| azbc-8 | low | flat_discrete BC reports exact-match accuracy as action_type accuracy | confirmed | Z3: done |
| azbc-9 | low | AlphaZero --seed does not make a run reproducible | confirmed | Z2: done |
| azbc-10 | low | examples/train_with_bc_warmstart.py crashes with its documented --scenarios ... | confirmed | Z3: done |
| azbc-11 | medium | AlphaZero replay buffer stores about 98 KiB of dense float32 per example on ... | confirmed | deferred |
| azbc-12 | medium | AlphaZero policy head cannot say which unit acts | corrected | Z1: partial (legacy layout and unused API removed); policy head deferred |
| azbc-13 | medium | No test covers MCTS value signs on a forced line | confirmed | Z2: done |
| azbc-14 | medium | BC datasets keep no per-row episode | confirmed | Z3: done |
| azbcv-m1 | medium | BC scenario roster is not reconciled with the curriculum | re-check | Z3: done |
| azbcv-m2 | low | train_bootstrap.py --build-bc crashes on a flat_discrete config whose ... | re-check | Z3: done |
| azbcv-m3 | medium | AlphaZero training cannot be interrupted mid-iteration and exits 0 with ... | re-check | Z2: done |
| azbcv-m4 | low | configs/imitation/bc_scenarios.yaml collects byte-identical episodes | re-check | Z3: done |
| spf-1 | high | Feudal trainer's default reward_scale=1.0 collapses the policy to one ... | corrected | S2: done |
| spf-2 | high | Feudal self-play opponent | corrected | A2a, S2: done |
| spf-3 | medium | train_feudal_rl.py --mode flat | corrected | A2b: done |
| spf-4 | medium | Resume means different things per trainer; self-play resume trains the full ... | corrected | D0b, S1: done |
| spf-5 | medium | End-of-run records: self-play dies on SIGTERM with nothing saved; a crashed ... | confirmed | D0b, S2: done |
| spf-6 | low | FeudalRLAgent.evaluate() overwrites the single-env rollout's goal and ... | corrected | S2: done |
| spf-7 | medium | The 6-head feudal worker wastes most samples on invalid actions; make the ... | corrected | A2a: done |
| spf-8 | medium | CLI defaults disagree with the dataclass defaults and with the shipped ... | confirmed | S1, S2: done |
| spf-9 | medium | StrategyGameEnv kwargs are spelled out six times; feudal's copy has drifted ... | corrected | S2: done |
| spf-10 | medium | Run-dir creation, config.json writing and --config/argparse plumbing are ... | corrected | D0b, S2: done |
| spf-11 | low | Self-play should be a curriculum stage kind inside the bootstrap runner | confirmed | deferred |
| spf-12 | medium | The feudal training loop exists three times and has drifted; evaluation ... | corrected | deferred |
| spf-13 | medium | No test exercises the paths that failed here | confirmed | S1, S2: done |
| spfv-1 | high | Deterministic evaluation deadlocks for factorised policies | re-check | S2: partial (feudal half); MaskablePPO half done by FY2 |
| spfv-2 | medium | Worker reward is intrinsic + alpha x extrinsic, not the documented mix | re-check | S2: done (documented) |
| infra-21 | high | Training image very likely fails to build | confirmed | I1: done (no real build run) |
| infra-22 | high | GCS failures are silent end to end | corrected | I1: done |
| infra-23 | medium | A sync cut short leaves run_manifest.json ahead of <stage>/latest.zip in ... | corrected | I1: partial; trainer side done by FX2 |
| infra-24 | medium | Two run_seeds launchers on one group double-launch queued seeds and ... | confirmed | I1: done |
| infra-25 | low | A child that cannot be started crashes the launcher with a traceback and ... | confirmed | I1: done |
| infra-26 | low | Vertex relaunch and status report unknown or failed job states with exit 0 | corrected | I1: done (narrow scope) |
| infra-27 | low | Both training notebooks call bot_ladder.py with flags that do not exist ... | confirmed | I1: done |
| infra-28 | low | `--help` has side effects | confirmed | B2: partial (CLI part); map-preview part deferred |
| infra-29 | low | Delete the legacy GCE scripts | confirmed | A1, B2: done |
| infra-30 | low | Image provenance is opt-in | corrected | deferred |
| infra-31 | low | The training image is built without assets/ | confirmed | I1: done |
| infra-32 | low | CI never exercises shell scripts or Dockerfiles; the README Lint badge ... | corrected | I1: partial (badge removed; shell and Dockerfile lint deferred) |
| infra-33 | low | Training and eval entry points live outside the package | corrected | deferred |
| infra-v1 | medium | A Vertex --build-bc seed cannot be resumed after a preemption | re-check | I2: done |
| infra-v2 | low | The README's base install cannot run the bootstrap trainer | re-check | I2: done |
| infra-v3 | low | Dependabot bumps the training image's base with no build to validate it | re-check | deferred (Dependabot entry already present; I1 builds both images) |
| infra-v4 | low | scripts/experiment_a_setup.sh points to a document that does not exist and ... | re-check | A1: done |
| legapp-1 | low | `legacy_end_rules` engine override exists only for pre-Sept-2026 multi-seat ... | corrected | B1: done |
| legapp-2 | medium | Replay schema v1/v2 playback paths serve only two committed v1 replays | corrected | B1: done |
| legapp-3 | medium | All 8 committed scenario saves are format v1; they are the only reason v1 ... | corrected | B1: done |
| legapp-4 | low | `reinforcetactics/constants.py` compatibility facade has zero production ... | corrected | B2: done |
| legapp-5 | low | `ModelBot._compute_action_mask` is 95 lines of dead code | confirmed | A1: done (as legrl-7) |
| legapp-6 | low | LLM dynamic-prompt generator | confirmed | B2: done; superseded by the LLM removal (`8123097`) |
| legapp-7 | low | 53 translation keys (265 lines across 5 languages) and two Language methods ... | confirmed | B2: done |
| legapp-8 | low | Settings `paths`/`audio`/`video.resolution` are never read | corrected | B2: done |
| legapp-9 | medium | Docker tournament runner re-implements bot-config parsing and silently ... | corrected | B2: done |
| legapp-10 | low | Tournament LLM API-key test makes no API call | confirmed | B2: partial; superseded by the LLM removal (`8123097`) |
| legapp-11 | low | Tournament package carries unused API | corrected | B2: done |
| legapp-12 | low | FileIO has six methods with no production caller | confirmed | B2: done |
| legapp-13 | low | Tournament replays build `game_info` separately from GameState and omit the ... | corrected | G3: done (as game-5) |
| legapp-14 | low | Checkpoint-to-bot routing | corrected | G3: partial (as game-7); `bot_ladder` done by FY2 |
| legapp-15 | low | Small dead-code batch in core, game, app and UI (about 230 lines) | confirmed | B2: done |
| legapp-16 | low | Docs: five superseded review docs | confirmed | I1: partial (README badge); rest done by `8123097`, `abf0586`, `0fbd904` except moving the superseded reviews (kept) |
| legapp-17 | low | `scripts/generate_map_previews.py` has no argument parser and overwrites ... | corrected | deferred |
| legapp-18 | low | Keep list: candidates that look legacy but are load-bearing at HEAD | confirmed | no change needed (keep list; its `--mode train` item was later removed by I2 for arch-8) |
| legapp-verify-m1 | medium | Almost every proposed deletion trips the exact shrink-only ratchets in ... | re-check | B2: done |
| legapp-verify-m2 | low | The replay picker lists LLM conversation logs as replays | re-check | B1: done; kept after the LLM removal for the archived logs |
| legapp-verify-m3 | low | `Settings.load()` writes settings.json into the cwd on first read | re-check | B2: done |
| legrl-1 | medium | configs/ppo/bootstrap_sweep archive | corrected | A1: done |
| legrl-2 | medium | Legacy 6-head feudal WorkerNetwork is still the default and still ... | corrected | A2a: done |
| legrl-3 | medium | purchase_exploration module and purchase_explore_eps knobs | corrected | E0: done |
| legrl-4 | low | LEGACY_RECORD_DEFAULTS misreads a sparse current YAML passed to ... | corrected | deferred |
| legrl-5 | low | AlphaZero legacy 10-plane / fc-head layout | confirmed | Z1: done |
| legrl-6 | low | Legacy GCE / one-off experiment shell scripts | corrected | A1: done |
| legrl-7 | low | Never-called code in the RL path (about 130 lines) | confirmed | A1: done |
| legrl-8 | low | Test-only helpers kept alive solely by their own unit tests | corrected | deferred (`get_masking_stats` removed by D0a, `is_draw` by A1, `load_from_disk` wired in by S1) |
| legrl-9 | low | logging.tensorboard config field is read by no entry point but set in four ... | corrected | A1, A2a: done |
| legrl-10 | low | KEEP: run_summary legacy run-dir reading and the csv / runs_per_stage ... | confirmed | no change needed (keep) |
| legrl-11 | low | KEEP: flat_discrete decode-table versions 1-4 and the version-stamping ... | confirmed | no change needed (keep) |
| legrl-12 | low | Gate/eval escape-hatch options that no config sets | confirmed | deferred |
| legrl-13 | low | Small legacy shims and stale artifacts | corrected | A1, P1: partial (alias and write-only fields removed; engine-constants hash still merges UI assets) |
| legrl-v1 | medium | train_feudal_rl.py defaults to an unmasked flat-PPO baseline that plays ... | re-check | A2b: done |
| legrl-v2 | medium | Every config-field removal in this PR needs one retired-key mechanism | re-check | retired-key table (1537486), E0: done |
| legrl-v3 | low | scripts/build_bc_warmstart.py is a v33-specific duplicate of ... | re-check | A1: done |
| legrl-v4 | low | Unmasked-AR fallback in feudal rollouts is reachable only by test mock envs ... | re-check | A2a: done |
