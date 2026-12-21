# Reinforce Tactics Tournament Docker Container

Run bot tournaments (scripted bots and trained models) in a containerized environment.

## Quick Start

### 1. Configure the Tournament

Edit `config.json` to customize:
- **bots**: Which bots to include
- **maps**: Which maps to use
- **tournament settings**: games per matchup, max turns, etc.

The optional logging settings (see [Logging](#logging)) can go in a `.env` file
in this directory (`cp .env.example .env`); `docker compose` reads it to fill
the `${...}` variables in `docker-compose.yml`. The repo's `.dockerignore`
keeps every `.env` file (and `output/`) out of the build context.

### 2. Run the Tournament

```bash
# Build and run
docker-compose up --build

# Or run in detached mode
docker-compose up -d --build

# View logs
docker-compose logs -f
```

### 3. View Results

Results are saved to the `output/` directory:
- `output/results/` - Tournament results (JSON, CSV)
- `output/results/logs/` - Run log (`tournament.<UTC>.p<pid>.log`) with every log line of the run
- `output/replays/` - Game replays

## Configuration

### Tournament Settings

| Setting | Description | Default |
|---------|-------------|---------|
| `name` | Tournament name for identification | (none) |
| `games_per_matchup` | Games per side per map | 1 |
| `max_turns` | Default maximum turns before draw | 100 |
| `map_pool_mode` | Map selection: `all`, `cycle`, `random` | `all` |
| `save_replays` | Save game replays | `false` |
| `concurrent_games` | Number of games to run in parallel (1-32) | 1 |

### Map Configuration

Maps can be specified in two formats:

**Simple format** (uses default `max_turns`):
```json
"maps": ["maps/1v1/beginner.csv", "maps/1v1/funnel_point.csv"]
```

**Object format** (with per-map `max_turns`):
```json
"maps": [
  {"path": "maps/1v1/beginner.csv", "max_turns": 50},
  {"path": "maps/1v1/funnel_point.csv", "max_turns": 75},
  {"path": "maps/1v1/center_mountains.csv", "max_turns": 100}
]
```

You can mix both formats:
```json
"maps": [
  {"path": "maps/1v1/beginner.csv", "max_turns": 50},
  "maps/1v1/funnel_point.csv"
]
```

### Bot Types

| Type | Description | Requirements |
|------|-------------|--------------|
| `difficulty_beginner`, `difficulty_medium`, `difficulty_advanced`, `difficulty_master` | Difficulty levels from the game's player setup menu | None |
| `simple`, `medium`, `advanced`, `master` | Historical scripted opponents used in training runs and tournament comparisons | None |
| `random`, `balanced_random`, `mixed`, `noop` | The baseline opponents the RL environment trains against. Constructor arguments go under `extra_kwargs`, e.g. `{"max_actions": 10}` for `random` or `{"easy": "simple", "hard": "medium", "p_hard": 0.5}` for `mixed` | None |
| `model` | Trained RL model bot | Model file |
| `alphazero` | AlphaZero bot (MCTS guided by a trained network; optional `temperature`) | Model file |

### Logging

Both variables are optional; set them in `.env` or export them before `docker compose up`.

| Variable | Effect | Default |
|----------|--------|---------|
| `RT_LOG_LEVEL` | Level SPEC: `LEVEL` or `LEVEL,logger=LEVEL,...`, e.g. `DEBUG` or `INFO,reinforcetactics.tournament=DEBUG` | `INFO` |
| `RT_LOG_FORMAT` | `json` prints JSON lines on the console instead of text (the run log stays text) | text |

`--log-level SPEC` after the image name (as with `--resume`) overrides `RT_LOG_LEVEL`.

## Example Configurations

### Simple Tournament

```json
{
  "tournament": {
    "games_per_matchup": 2,
    "max_turns": 100,
    "map_pool_mode": "all"
  },
  "maps": ["maps/1v1/beginner.csv"],
  "bots": [
    {"name": "SimpleBot", "type": "simple"},
    {"name": "MediumBot", "type": "medium"},
    {"name": "AdvancedBot", "type": "advanced"}
  ]
}
```

### Per-Map Turn Limits

```json
{
  "tournament": {
    "games_per_matchup": 1,
    "max_turns": 100,
    "map_pool_mode": "all"
  },
  "maps": [
    {"path": "maps/1v1/beginner.csv", "max_turns": 50},
    {"path": "maps/1v1/funnel_point.csv", "max_turns": 75},
    {"path": "maps/1v1/center_mountains.csv", "max_turns": 100}
  ],
  "bots": [
    {"name": "SimpleBot", "type": "simple"},
    {"name": "MediumBot", "type": "medium"},
    {"name": "AdvancedBot", "type": "advanced"}
  ]
}
```

## Building Manually

```bash
# From the repository root
docker build -f docker/tournament/Dockerfile -t reinforce-tactics-tournament .

# Run with config
docker run --rm \
  -v $(pwd)/docker/tournament/config.json:/app/config/config.json:ro \
  -v $(pwd)/docker/tournament/output:/app/output \
  -v $(pwd)/maps:/app/maps:ro \
  reinforce-tactics-tournament
```

## Troubleshooting

### Unknown Bot Type

A bot whose `type` names no bot stops the run before any game with one line
such as `Invalid bot in config: Unknown bot type: llm (accepted: ...)`. The LLM
bots (`llm`) were removed; take them out of the config.

### Not Enough Bots

The tournament requires at least 2 bots. A `model` or `alphazero` bot whose
model file is missing is skipped with a warning; add more rule-based bots or
fix the model paths.

### Permission Denied on Output

The container runs as non-root user `appuser` (UID `1000`). Make sure the host `output/` directory is owned by UID `1000` (or pass `--user "$(id -u):$(id -g)"` to `docker run`):
```bash
chown -R 1000:1000 output/
```

## Advanced Features

### Resuming Interrupted Tournaments

If a tournament is interrupted (e.g., due to network issues, container restart, or manual stop), you can resume it by passing the `--resume` flag with the path to the previous output folder:

```bash
# Resume from previous output
docker run --rm \
  -v $(pwd)/docker/tournament/config.json:/app/config/config.json:ro \
  -v $(pwd)/docker/tournament/output:/app/output \
  -v $(pwd)/maps:/app/maps:ro \
  reinforce-tactics-tournament --resume /app/output
```

The resume feature:
- Scans existing replay files to determine which matches have been completed
- Skips already completed matches
- Plays only the remaining matches
- Logs resume statistics showing skipped vs new games

**Note**: Resume requires `save_replays: true` in the config so that completed match information is available.

### Concurrent Game Execution

To speed up tournaments, you can run multiple games in parallel:

```json
{
  "tournament": {
    "concurrent_games": 4
  }
}
```

| Setting | Description | Range | Default |
|---------|-------------|-------|---------|
| `concurrent_games` | Number of games to run simultaneously | 1-32 | 1 |

**Usage Notes:**
- For rule-based bots only (SimpleBot, MediumBot, AdvancedBot), you can safely use higher concurrency (e.g., 8-16)
- Games within each round are executed concurrently, but rounds run sequentially
- Actual concurrency is bounded by the number of games in the current round

### Google Cloud Storage Upload

For cloud deployments (e.g., Google Cloud Run, GCE), you can configure automatic upload of tournament output to Google Cloud Storage.

#### Configuration

Add a `gcs` section to your `config.json`:

```json
{
  "gcs": {
    "enabled": true,
    "bucket": "your-bucket-name",
    "prefix": "tournaments/run-001/",
    "credentials_file": null
  }
}
```

| Setting | Description | Default |
|---------|-------------|---------|
| `enabled` | Enable GCS upload | `false` |
| `bucket` | GCS bucket name (required if enabled) | - |
| `prefix` | Optional folder prefix in bucket | `""` |
| `credentials_file` | Path to service account JSON (optional) | `null` |

#### Authentication

GCS upload supports multiple authentication methods:

1. **Service Account JSON** (recommended for production):
   ```json
   {
     "gcs": {
       "enabled": true,
       "bucket": "my-bucket",
       "credentials_file": "/app/config/service-account.json"
     }
   }
   ```

2. **Environment Variable** (default credentials):
   ```bash
   export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
   ```

3. **GCE Metadata Server** (automatic on Google Cloud):
   When running on GCE, GKE, or Cloud Run, credentials are obtained automatically from the metadata server. Just ensure the service account has Storage Object Admin permissions.

#### Running on Google Cloud

Example for Google Cloud Run:

```bash
# Build and push image
docker build -f docker/tournament/Dockerfile -t gcr.io/my-project/tournament .
docker push gcr.io/my-project/tournament

# Deploy to Cloud Run
gcloud run deploy tournament \
  --image gcr.io/my-project/tournament \
  --memory 4Gi \
  --timeout 3600
```

#### GCS Output Structure

When GCS upload is enabled, files are uploaded with this structure:

```
gs://bucket-name/prefix/
├── results/
│   ├── tournament_results_YYYYMMDD_HHMMSS.json
│   ├── tournament_standings_YYYYMMDD_HHMMSS.csv
│   └── ...
└── replays/
    └── {map_name}/{bot1}_vs_{bot2}/
        └── game_*.json
```

### Combined Resume + GCS

You can use both features together for robust cloud execution:

```json
{
  "tournament": {
    "save_replays": true
  },
  "gcs": {
    "enabled": true,
    "bucket": "my-tournament-bucket",
    "prefix": "tournament-2024-01/"
  }
}
```

To resume a cloud tournament, download the previous output and mount it:

```bash
# Download previous output from GCS
gsutil -m cp -r gs://my-tournament-bucket/tournament-2024-01/replays ./output/replays

# Resume the tournament
docker run --rm \
  -v $(pwd)/config.json:/app/config/config.json:ro \
  -v $(pwd)/output:/app/output \
  reinforce-tactics-tournament --resume /app/output
```
