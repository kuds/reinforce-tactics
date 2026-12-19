---
sidebar_position: 5
id: tournament-system
title: Tournament System
---

# Tournament System

This document describes the tournament system for Reinforce Tactics, which allows running round-robin tournaments between different bot types.

:::tip
Looking for tournament results? Check out the [Bot Tournaments](./tournaments) page!
:::

## Overview

The tournament system automatically discovers and runs competitions between:
- **SimpleBot**: Built-in basic rule-based bot (always included)
- **MediumBot**: Built-in improved rule-based bot with advanced strategies (always included)
- **AdvancedBot**: Built-in sophisticated bot extending MediumBot with map analysis, enhanced unit composition, mountain positioning, ranged combat prioritization, and special ability usage (always included)
- **MasterBot**: Master-tier bot extending AdvancedBot with threat maps, HP-ascending focus fire, HQ-snipe priority, and Haste follow-through
- **MixedBot**: Curriculum-only bot that samples one of two inner bots per episode (used for bootstrap training, not for standings)
- **Model Bots**: Trained Stable-Baselines3 models (from `models/` directory)

## Quick Start

Run a tournament with default settings:

```bash
python3 scripts/tournament.py
```

This will:
- Use the `maps/1v1/beginner.csv` map
- Discover all available bots
- Run 4 games per matchup (2 per side)
- Save results to `tournament_results/`

## Command-Line Options

```bash
python3 scripts/tournament.py [OPTIONS]
```

### Options

- `--maps PATH [PATH ...]`: List of map file paths to use in evaluation
- `--map-dir PATH`: Directory to load all maps from (alternative to listing individual maps). Maps a two-player game cannot be played out on are skipped, each with a logged reason: maps for another number of players, files that are not a rectangular grid of tile codes, and the scenario terrain in `maps/1v1` on which no player owns a building
- `--map-pool-mode {cycle,random,all}`: How to select maps: `cycle` (default), `random`, or `all`
- `--models-dir PATH`: Directory containing trained models (default: `models/`)
- `--output-dir PATH`: Directory for results and replays (default: `tournament_results/`)
- `--games-per-side INT`: Number of games per side in each matchup (default: 2)
- `--max-turns INT`: Maximum turns per game (default: 500)
- `--test`: Test mode - adds duplicate SimpleBots for testing
- `--concurrent INT`: Number of concurrent games (default: 1, sequential)
- `--include-difficulty-tiers`: Add the Beginner through Master game levels to the roster
- `--no-models`: Skip trained model bot discovery
- `--rng-seed INT`: Seed for reproducible games and random maps
- `--log-level SPEC`: Log level, `LEVEL` or `LEVEL,logger=LEVEL,...` (default: `$RT_LOG_LEVEL`, else the command's default); see [Logging](https://github.com/kuds/reinforce-tactics/blob/main/docs/logging.md)

### Examples

Run a tournament on a specific map:
```bash
python3 scripts/tournament.py --maps maps/1v1/beginner.csv
```

Run a tournament across multiple maps:
```bash
python3 scripts/tournament.py --maps maps/1v1/beginner.csv maps/1v1/funnel_point.csv
```

Run a tournament on all maps in a directory:
```bash
python3 scripts/tournament.py --map-dir maps/1v1/ --map-pool-mode all
```

Run more games per matchup:
```bash
python3 scripts/tournament.py --games-per-side 5
```

Save results to a custom directory:
```bash
python3 scripts/tournament.py --output-dir my_tournament
```

Run with concurrent games:
```bash
python3 scripts/tournament.py --concurrent 4
```

Test the tournament system:
```bash
python3 scripts/tournament.py --test --games-per-side 1
```

## Bot Discovery

### SimpleBot, MediumBot, AdvancedBot & MasterBot
The built-in scripted bots are always available. No configuration needed.

- **SimpleBot** buys units and sends them toward nearby enemies or capturable structures.
- **MediumBot**: Advanced strategy with coordinated attacks and maximized unit production
- **AdvancedBot**: Extends MediumBot with map analysis, optimized unit composition (Warriors 25%, Archers 20%, Mages 15%, Knights 10%, Rogues 10%, Barbarians 8%, Clerics 7%, Sorcerers 5%), mountain positioning for archers, ranged combat prioritization, and special ability usage (Mage Paralyze, Cleric Heal)
- **MasterBot** extends AdvancedBot with a threat map for choosing retreat tiles, concentrates attacks on low-HP enemies, prioritizes capturing the enemy HQ in the conquer phase, and uses a hasted unit's extra action.

With fog of war enabled, these bots pursue enemies they can see and plan captures using each structure's last-seen owner and HP. MediumBot can start buying Knights to counter Archers once it spots them. AdvancedBot updates its terrain analysis as it scouts, and MasterBot estimates threats from visible enemies.

### Stochastic Tiebreak

All scripted bots accept an optional `rng` (a `random.Random` instance). When provided, the bot uses it to tiebreak at every sort / max / best-tracking site so two runs of the same scenario don't produce byte-identical games. Without an `rng`, the bots remain deterministic. This is plumbed through `MixedBot` to its inner bot so the curriculum-bridge bot's stochastic tiebreaking actually engages.

### Curriculum Bridge (MixedBot)

`MixedBot` is not a standalone strategy — it is a training-time curriculum bridge. On construction it samples one of two inner bots with probability `p_hard` and delegates `take_turn()` to that instance for the lifetime of the episode (the environment reconstructs the opponent on every `reset()`, so the choice effectively resamples per episode). Configure it via `opponent_kwargs` in `configs/ppo/bootstrap.yaml`, e.g. `{easy: simple, hard: medium, p_hard: 0.5}` for the simple→medium bridge.

### Model Bots
Place checkpoints trained on the Reinforce Tactics environment in `models/` for automatic discovery. Tournaments load MaskablePPO, PPO, A2C and DQN from `.zip` files, and Feudal RL agents from `.pt` files.

Example model file: `models/ppo_best_model.zip`

## Tournament Format

### Round-Robin Structure
Every bot plays against every other bot exactly once.

### Matchup Structure
Each matchup consists of `2 × games-per-side` games:
- `games-per-side` games with Bot A as Player 1
- `games-per-side` games with Bot B as Player 1

This accounts for first-move advantage.

Example with `--games-per-side 2`:
- Game 1: Bot A (P1) vs Bot B (P2)
- Game 2: Bot A (P1) vs Bot B (P2)
- Game 3: Bot B (P1) vs Bot A (P2)
- Game 4: Bot B (P1) vs Bot A (P2)

### Game Execution
- All games run in **headless mode** (no rendering) for speed
- Maximum 500 turns per game (prevents infinite games)
- Games end when:
  - One player wins (captures enemy HQ or eliminates all enemy units)
  - Turn limit reached (counts as draw)

### ELO Rating System
The tournament tracks ELO ratings for all bots:
- **Starting rating**: 1500 for all bots
- **K-factor**: 32 (standard chess rating adjustment)
- Ratings are updated after each game based on expected vs actual outcomes
- Final rankings include ELO rating and change from initial rating

## Output Files

Every run writes its files into `--output-dir` (default `tournament_results/`), named with the run's start time (`<ts>` is `YYYYMMDD_HHMMSS`):

| File | Contents |
|---|---|
| `tournament_results_<ts>.json` | Everything below in one file |
| `tournament_standings_<ts>.csv` | One row per bot: `Bot,Wins,Losses,Draws,Total Games,Win Rate,Elo,Elo Change` |
| `tournament_matchups_<ts>.csv` | One row per pairing: `Bot 1,Bot 2,Bot 1 Wins,Bot 2 Wins,Draws` |
| `tournament_matrix_<ts>.csv` | Head-to-head matrix; each cell is the row bot's `wins-losses-draws` against the column bot |
| `replays/<map>/game_<ts>_id<NNNN>_<Bot1>_vs_<Bot2>_<map>.json` | One replay per game, which the game's replay viewer plays back |
| `logs/tournament.<UTC time>.p<pid>.log` | The run's log |

### `tournament_results_<ts>.json`

Top-level keys:

- `timestamp`, `start_time`, `end_time`
- `maps_used`, `total_games`, `errored_games`
- `end_reasons` and `end_reasons_by_map`: how games ended: `hq_capture`, `elimination`, `resign` or `max_turns_draw`
- `seat_summary`: games, `p1_wins`, `p2_wins`, draws and each seat's win rate
- `bradley_terry`: Bradley-Terry ratings, `overall` and `by_map`
- `standings`: one entry per bot, sorted best first
- `matchups`: per pairing, `bot1`, `bot2`, `bot1_wins`, `bot2_wins`, `draws`
- `elo_history`: each bot's Elo after every game
- `games`: per game, `game_id`, `bot1`, `bot2`, `winner`, `winner_name`, `turns`, `map`, `replay_path` and `end_reason`
- `config`: the settings the run used (maps, map pool mode, games per side, max turns, concurrency, enabled units, RNG seed and so on)
- `metadata`

A `standings` entry looks like this:

```json
{
  "bot": "AdvancedBot",
  "wins": 5,
  "losses": 1,
  "draws": 0,
  "total_games": 6,
  "win_rate": 0.833,
  "win_rate_ci95": [0.4365, 0.9699],
  "elo": 1554.0,
  "elo_change": 54.0,
  "bradley_terry_elo": 176.58,
  "bradley_terry_se": 117.46,
  "seat_stats": {"p1": {"wins": 3, "losses": 0, "draws": 0, "win_rate": 1.0}, "p2": {"wins": 2, "losses": 1, "draws": 0, "win_rate": 0.6667}},
  "per_map_stats": {"beginner.csv": {"wins": 5, "losses": 1, "draws": 0}},
  "errors": 0
}
```

## ModelBot Integration

The `ModelBot` class allows trained Stable-Baselines3 models to participate in tournaments.

### Creating Compatible Models

Train a model using the Reinforcement Learning environment:

```python
from stable_baselines3 import PPO
from reinforcetactics.rl.gym_env import StrategyGameEnv

# Create environment
env = StrategyGameEnv(map_file="maps/1v1/beginner.csv", opponent="bot", render_mode=None)

# Train model
model = PPO("MultiInputPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

# Save model
model.save("models/my_trained_bot")
```

The saved model will be automatically discovered and used in tournaments.

### Action Translation

For a Stable-Baselines3 checkpoint, ModelBot reads the saved action space. A `MultiDiscrete` policy returns `[action_type, unit_type, from_x, from_y, to_x, to_y]`. A `flat_discrete` policy returns an index into the current position's action table. ModelBot uses the checkpoint's saved table version to look up that index. Older checkpoints without a version use the original v1 ordering. The action is then carried out by the same function the training environment's `step` uses (`gym_env.execute_game_action`).

### Faults and Mismatched Settings

- If a model bot raises during its turn, it logs the exception and ends the turn, so a game someone is playing goes on. A tournament does not count such a game: it is recorded with an `error` and left out of the standings and Elo, like a game whose bot raised.
- ModelBot compares the roster (`enabled_units`), the turn limit (`max_turns`) and the rules (`engine_overrides`) the checkpoint's training recorded with the game it is asked to play, and logs one warning per difference. The record is the `config.json` or `resolved_config.yaml` next to the checkpoint; a checkpoint copied away from its run directory has none, and nothing is compared.
- `ModelBot(..., strict=True)` raises instead in both cases. `scripts/eval/bot_ladder.py` takes it per opponent: `model:<path>,strict=true`.

## Troubleshooting

### "Need at least 2 bots for a tournament"
- Only SimpleBot was found
- Train some models
- Or use `--test` flag to add a duplicate SimpleBot

### Model bot not discovered
- Ensure `.zip` file is in `models/` directory
- Verify model is Stable-Baselines3 compatible
- Check that `stable-baselines3` is installed: `pip install stable-baselines3`

### Games ending in draws
- Map may be too large or defensive positions too strong
- Try a smaller map or increase turn limit in code
- Check bot logic is aggressive enough

## Testing

Run the test suite:
```bash
python3 -m pytest tests/test_tournament.py -v
```

Quick tournament test:
```bash
python3 scripts/tournament.py --test --games-per-side 1 --output-dir /tmp/test
```

## Architecture

### Key Components

1. **BotDescriptor**: Describes a bot and knows how to instantiate it
2. **TournamentRunner**: Manages tournament execution
3. **TournamentConfig**: Unified configuration for tournament settings
4. **ELO Rating**: Rating system with configurable K-factor
5. **TournamentSchedule**: Round-robin scheduling with resume support
6. **ModelBot**: Wrapper for Stable-Baselines3 models
7. **Bot discovery**: Automatic detection of available bots (built-in, model)
8. **Results tracking**: Win/loss/draw statistics with CSV/JSON export

### Code Structure

```
scripts/
  tournament.py              # Main tournament CLI script
reinforcetactics/
  game/
    bot.py                   # SimpleBot, MediumBot, AdvancedBot, MasterBot, MixedBot
    model_bot.py             # ModelBot for trained models
  tournament/
    bots.py                  # Bot descriptors and discovery
    runner.py                # Tournament execution engine
    config.py                # Tournament configuration
    schedule.py              # Round-robin scheduling with resume support
    results.py               # Results tracking and export
    elo.py                   # ELO rating system
tests/
  test_tournament.py         # Tournament system tests
  test_tournament_library.py # Tournament library tests
```

## Docker Tournament Runner

For more advanced tournament features, see the Docker-based tournament runner in `docker/tournament/`:

```bash
cd docker/tournament
docker-compose up --build
```

The Docker tournament runner includes:
- **ELO rating system**: Tracks bot skill ratings throughout the tournament
- **Concurrent game execution**: Run multiple games in parallel (configurable 1-32)
- **Resume capability**: Continue interrupted tournaments from where they left off
- **Google Cloud Storage**: Upload results to GCS for cloud deployments
- **Multi-map tournaments**: Play across multiple maps with per-map configuration

See `docker/tournament/README.md` for detailed configuration options.

## Future Enhancements

Possible improvements:
- Swiss-system tournament format
- Real-time progress visualization
- Tournament brackets for elimination format
- Head-to-head statistics
- Performance profiling per bot
