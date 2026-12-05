# Scripted opponents in the PPO curriculum

The scripted opponents now defend damaged friendly structures, reposition ranged units for coordinated attacks, and use the engine’s combat damage and purchase costs. These changes affect the difficulty of a training stage even when its opponent name stays the same.

## Changes to the 24-stage curriculum

Each of 15 opponents met the other 14 on five maps at the configured turn limits. Seeds 7000–7024 each played both seats, for 50 games per pairing and **26,250 completed games**. The board settings and individual results are in the compact fixture. [Game outcomes](../tests/data/bootstrap_ladder.json)

| Map | Training change | Evidence from the 15-bot pool |
| --- | --- | --- |
| Beginner | End on Advanced after the 50/50 Medium–Advanced mix. | Advanced beat the mix 36–14. Medium lost to the mix 20–30 and to Advanced 14–36. |
| Skirmish | Keep Advanced as the final opponent. Lower its Wilson threshold from 0.53 to 0.43. | Medium was the strongest challenger in this matchup, winning 26 of 50. The old threshold required 73 wins in 120 episodes. The revised threshold requires 61. |
| Corner Points | Use Balanced Random, then an episode-level 50/50 mix of Random (20 actions) and Medium, then Medium. | The mix went 26–24–0 against Balanced Random. Medium went 35–0–15 against the mix and 28–13–9 against the old capstone, Simple. |

Starter and Intermediate keep their opponents and thresholds. The largest pooled win counts achieved by a challenger against each final opponent were 17/50 on Starter, 23/50 on Beginner, 24/50 on Intermediate, 26/50 on Skirmish and 22/50 on Corner Points. Each map now ends with a threshold of 0.43, which requires 61 wins across 60 episodes per seat before a checkpoint can pass that evaluation. This is an aspirational target on four of the five maps. The eight-stage validation slice keeps the same early opponents and budgets. [Training configuration](../configs/ppo/bootstrap.yaml) · [Validation slice](../configs/ppo/bootstrap_validation.yaml)

The three changed transitions were replayed on separate seeds 80000–80024, 50 games per transition. Beginner Advanced beat the Medium–Advanced mix **36–0–14**. On Corner Points, the Random–Medium mix scored **28–22–0** against Balanced Random, and Medium scored **34–0–16** against the mix. These 150 games confirm the direction of the changed steps.

All 19 within-map transitions pass the existing ordering check. It flags a fall of at least one Elo point in the fitted Bradley–Terry rating or a significantly losing head-to-head according to the tool’s 95% Wilson interval. A draw contributes half a point to head-to-head score. Only wins count for promotion. Several adjacent random opponents drew all 50 direct games and differ in how often the rest of the pool beat them. A pass establishes the order under these checks. Learner transfer, retention and attainable PPO win rates still require checkpoint evaluation. Selecting the best challenger out of 14 also makes its measured win rate optimistic.

To regenerate the fixture and check it against the current config from the repository root, run

```sh
python scripts/eval/bot_ladder.py --config configs/ppo/bootstrap.yaml \
  --seeds 25 --seed-base 7000 --workers 4 --fail-on-flag --out-dir /tmp/rt-ladder
python tests/test_bootstrap_ladder_order.py /tmp/rt-ladder/ladder.json
python -m pytest --no-cov tests/test_bootstrap_ladder_order.py
python -m pytest -m slow --no-cov tests/test_bootstrap_ladder_order.py
```

## Independent direct matchups

The three pure opponents also met directly on seeds 80000–80024. Each pair played once per seat per seed. Results are wins–draws–losses for the first bot named.

| Curriculum map and turn limit | Medium vs. Simple | Advanced vs. Simple | Medium vs. Advanced |
| --- | ---: | ---: | ---: |
| Starter, 20 | 26–22–2 | 50–0–0 | 47–1–2 |
| Beginner, 75 | 50–0–0 | 50–0–0 | 15–0–35 |
| Intermediate, 75 | 49–1–0 | 50–0–0 | 32–0–18 |
| Skirmish, 120 | 37–3–10 | 50–0–0 | 29–0–21 |
| Corner Points, 200 | 22–16–12 | 39–0–11 | 33–0–17 |

On Beginner, Advanced beat Medium in 23 of its 25 first-seat games and 12 of its 25 second-seat games. A strong first-seat result can mask a much closer matchup in the other seat. Evaluate a promoted policy against earlier opponents and maps in both seats, and report wins, draws and losses for each seat. The runbook includes the held-out checkpoint command. [Validation runbook](validation_run.md#evaluate-a-checkpoint-on-held-out-episodes)

To reproduce the 750-game check from the repository root, run

```sh
python scripts/eval/bot_ladder.py --config configs/ppo/bootstrap.yaml \
  --opponents simple medium advanced --seeds 25 --seed-base 80000 --workers 3
```
