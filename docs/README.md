# Contributor & Dev Documentation

This directory holds **contributor-facing** documentation that lives with the
source code: roadmap, internal code reviews, and developer guides that aren't
part of the published user manual.

> **User-facing docs** (install, game rules, API reference, tournaments) are
> published at **[reinforcetactics.com](https://reinforcetactics.com)** and
> sourced from [`docs-site/`](../docs-site/).

## What's here

| File | Audience | Purpose |
|---|---|---|
| [`ROADMAP.md`](ROADMAP.md) | Contributors | Planned features, milestones, and open work |
| [`vertex_training.md`](vertex_training.md) | Contributors | Run training on Google Cloud via Vertex AI custom jobs (Docker + GCS) |
| [`validation_run.md`](validation_run.md) | Contributors | Runbook of the 3-seed bootstrap validation run: launch (local, Colab, Vertex), resume, aggregate, report |
| [`validation_run_config.md`](validation_run_config.md) | Contributors | The validation run's config and its evidence: reward back-port, the 24 ladder-ordered stages, the Wilson gate, budgets and compute, the slice and self-play |
| [`logging.md`](logging.md) | Contributors | Logging: the `--log-level` and `RT_LOG_*` knobs, where each entry point writes its log, the context keys, `grep` and `jq` recipes, and wiring up a new entry point |
| [`MAP_EDITOR.md`](MAP_EDITOR.md) | Contributors | How the in-game map editor works internally |
| [`scripted_difficulty.md`](scripted_difficulty.md) | Contributors | The Beginner / Medium / Advanced / Master scripted opponents: what each does and its identifier |
| [`ppo_ladder_update.md`](ppo_ladder_update.md) | Contributors | How the scripted-opponent changes moved the difficulty of the 24-stage PPO curriculum |
| [`bot_ladder_2026-09.md`](bot_ladder_2026-09.md) | Contributors | Scripted-bot ladder on the bootstrap curriculum maps (Sep 2026), after the rule-bot legality fixes |
| [`bootstrap_lessons_learned.md`](bootstrap_lessons_learned.md) | Contributors | Retrospective on cold-starting PPO with the curriculum bootstrap, including the long arc of teaching HQ capture |
| [`balance_analysis_lessons_learned.md`](balance_analysis_lessons_learned.md) | Contributors | Retrospective on the bot-tournament balance-analysis pipeline and the checklist for balance changes |

### Reviews (dated records)

Each review records the code as it was on its date; names and paths in the
older ones may no longer exist. The newest review of an area supersedes the
older ones.

| File | Audience | Purpose |
|---|---|---|
| [`REVIEW_visual_ux_2026-12-22.md`](REVIEW_visual_ux_2026-12-22.md) | Contributors | Visual and usability review of the pygame client (Dec 2026): gameplay, replays, units, window handling and menus; 64 prioritised issues, before/after pictures, and the eight small fixes made from it |
| [`REVIEW_rl_pipeline_2026-12-21.md`](REVIEW_rl_pipeline_2026-12-21.md) | Contributors | The RL training pipeline end to end: what makes training hard, silent wrong results, cleanup candidates, and what was changed; 118 checked ids with their status |
| [`REVIEW_full_2026-12-19.md`](REVIEW_full_2026-12-19.md) | Contributors | Full review of the game and training pipeline (Dec 2026), the changes made from it, how they were checked, and what is left open |
| [`REVIEW_rl_observability_2026-12-18.md`](REVIEW_rl_observability_2026-12-18.md) | Contributors | RL pipeline review (Dec 2026): logging and diagnostics gaps for troubleshooting runs after the fact, and which reporting code to consolidate |
| [`REVIEW_logging_design_2026-12-18.md`](REVIEW_logging_design_2026-12-18.md) | Contributors | Repo-wide logging design (Dec 2026): one setup module for every area, conventions, enforcement and the revised first PRs |
| [`REVIEW_visual_style_2026-09-27.md`](REVIEW_visual_style_2026-09-27.md) | Contributors | Visual style review of the pygame client (Sep 2026), against the look of classic handheld grid-tactics games |
| [`REVIEW_full_2026-09-26.md`](REVIEW_full_2026-09-26.md) | Contributors | Full codebase review (Sep 2026): prioritized fixes and development roadmap across engine, bots, RL pipeline, pygame UI and animations; its Appendix B records the status of the older reviews below |
| [`REVIEW_full_2026-09-26_findings.md`](REVIEW_full_2026-09-26_findings.md) | Contributors | Appendix to the above: all 351 verified findings with locations and fixes |
| [`REVIEW_rl_pipeline_2026-07-24.md`](REVIEW_rl_pipeline_2026-07-24.md) | Contributors | RL pipeline review (Jul 2026), from the Drive run archive |
| [`REVIEW_ppo_training.md`](REVIEW_ppo_training.md) | Contributors | PPO bootstrap training review (Jul 2026): why runs did not clear the curriculum |
| [`bootstrap_runs_review.md`](bootstrap_runs_review.md) | Contributors | Review of four bootstrap runs (May 2026) |
| [`REVIEW_maintainability.md`](REVIEW_maintainability.md) | Contributors | Code-quality review (Mar 2026): duplication, bugs, refactor priorities |
| [`REVIEW_advancedbot.md`](REVIEW_advancedbot.md) | Contributors | Code review of the advanced rule-based bot |
| [`feudal_rl_review.md`](feudal_rl_review.md) | Contributors | Code review of the feudal RL implementation, with a "Still open" list |

## When to add a doc here vs. in `docs-site/`

- **Here (`docs/`)** — internal notes, review findings, roadmap items, dev
  guides that change often alongside code. Not published.
- **In [`docs-site/docs/`](../docs-site/docs/)** — anything a user would read:
  how to install, play, train, configure bots, run tournaments. Published to
  [reinforcetactics.com](https://reinforcetactics.com) via Docusaurus.

If a contributor note in `docs/` matures into something useful to users,
promote it into `docs-site/docs/` and delete (or stub out) the original.
