# Scripted difficulty levels

Choose **Beginner**, **Medium**, **Advanced** or **Master** in the new-game player menu. The same opponents are available in training and tournaments by their identifiers.

| Level | Identifier | What the bot does |
| --- | --- | --- |
| Beginner | `difficulty_beginner` | Recruits, attacks nearby enemies and moves toward captures using the basic scripted strategy. |
| Medium | `difficulty_medium` | Assigns capture targets, coordinates attacks and defends friendly structures under capture. |
| Advanced | `difficulty_advanced` | Adjusts its army to the game phase and visible enemies. It prioritizes Warriors while it has fewer than two, and recruits again when movement frees a production building. |
| Master | `difficulty_master` | Prioritizes Warriors while it has fewer than five. It uses threat estimates for retreat and charge landings and uses haste to complete a second action. |

The historical `simple`, `medium`, `advanced` and `master` identifiers keep the strategies used in saved games, training runs and the calibrated PPO curriculum. To train against a new level, select its `difficulty_*` identifier. A `mixed` stage can draw an easier or harder tier at episode start, which is useful for a particularly large difficulty step.

## Held-out games on the five curriculum maps

The strategies were frozen at `15b4c1a` before testing seeds 351000–351063. Each adjacent pair played both seats on each map at its configured turn limit, for **1,920 games**. All completed without errors or forced end turns. Results below are wins–draws–losses for the higher tier.

| Map (turn limit) | Medium vs Beginner | Advanced vs Medium | Master vs Advanced |
| --- | ---: | ---: | ---: |
| Starter (20) | 65–58–5 | 128–0–0 | 119–0–9 |
| Beginner (75) | 126–2–0 | 128–0–0 | 127–0–1 |
| Intermediate (75) | 128–0–0 | 128–0–0 | 127–0–1 |
| Skirmish (120) | 105–4–19 | 128–0–0 | 118–0–10 |
| Corner Points (200) | 59–31–38 | 128–0–0 | 103–0–25 |
| **All maps** | **483–95–62** | **640–0–0** | **594–0–46** |

With half credit for draws, the three aggregate scores were **82.9%, 100% and 92.8%**. Their conservative 95% intervals were 67.9–93.0%, 94.4–100% and 80.8–98.5%. Each seed contributes one score averaged over both seats and all five maps. The closest matchup was Medium against Beginner on Corner Points at 58.2% (41.3–73.9%). The Medium-to-Advanced jump is large enough to warrant a mixed-opponent stage if these levels are used in PPO.

The GUI uses deterministic tie-breaking. In a separate 180-game check through the GUI bot factory, each higher tier scored above 50% on all five maps. Their aggregate records were 54–6–0, 60–0–0 and 59–0–1. All 30 save/load checks reproduced the winner, final turn and remaining replay actions. These comparisons measure play between bots. Human difficulty and PPO learning speed have separate outcomes.

### Custom unit rosters

When Warriors are disabled, Master favors an affordable combat unit with high durability for its price. In a separate 120-game check on Beginner, Corner Points and The Narrows (seeds 780310–780314, both seats), Master beat Advanced on all four tested rosters. Its win counts out of 30 were 18 with Archer/Mage/Cleric, 25 with Barbarian/Archer/Knight/Rogue/Sorcerer, 22 with Mage/Archer/Knight and 25 with Barbarian/Rogue/Sorcerer. A support-only roster retains the existing support recruitment behavior.

An earlier ten-seed check (33501–33510) found an inversion on that last roster. Advanced won only 6 of 60 games against Medium with Barbarian/Rogue/Sorcerer. Check matchups separately when changing the enabled units.

### Reproduce the standard-roster report

From the repository root, run

```bash
for pair in "beginner medium" "medium advanced" "advanced master"; do
  read -r easier harder <<< "$pair"
  python scripts/eval/bot_ladder.py --config configs/ppo/bootstrap.yaml \
    --opponents "difficulty_$easier" "difficulty_$harder" \
    --seeds 64 --seed-base 351000 --workers 4 --chunk 2 --out-dir "/tmp/rt-tiers/$harder"
done
python scripts/eval/difficulty_report.py /tmp/rt-tiers/{medium,advanced,master}/ladder.json
```

To include the four difficulty levels alongside the historical opponents in the tournament CLI, pass `--include-difficulty-tiers`.
