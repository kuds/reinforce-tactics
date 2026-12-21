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
docker compose up --build

# Or run in detached mode
docker compose up -d --build

# View logs
docker compose logs -f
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

The runner can upload its results and replays to a Cloud Storage bucket when
the tournament ends, so they outlive the container: a Cloud Run job's
filesystem, for one, is gone when the job exits.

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
| `credentials_file` | Path to a service-account key file (optional, see below) | `null` |

A file that fails to upload is logged as a warning (`Failed to upload ...`)
and does not fail the run, so check the log for `Uploaded N files from ...`.

#### Authentication

With `credentials_file` left at `null`, the runner uses Application Default
Credentials (ADC):

1. **On Google Cloud** (a Cloud Run job, Compute Engine, GKE): ADC is the
   service account attached to the job or VM. Nothing goes in the image or the
   config; give that service account access to the bucket
   (`roles/storage.objectUser`, as in the next section).

2. **On your machine**: run `gcloud auth application-default login`. Then
   mount the file it writes (`~/.config/gcloud/application_default_credentials.json`
   on Linux and macOS) next to a config whose `gcs` section is enabled, and
   name your project: user credentials do not always carry one, and the client
   does not start without it. The file is readable only by you, so the
   container runs as you:
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" \
     -v $(pwd)/docker/tournament/config.json:/app/config/config.json:ro \
     -v $HOME/.config/gcloud/application_default_credentials.json:/app/config/adc.json:ro \
     -e GOOGLE_APPLICATION_CREDENTIALS=/app/config/adc.json \
     -e GOOGLE_CLOUD_PROJECT=my-project \
     -v $(pwd)/docker/tournament/output:/app/output \
     reinforce-tactics-tournament
   ```

3. **A service-account key file**, only where neither of those works: mount it
   at run time and set `credentials_file` (or `GOOGLE_APPLICATION_CREDENTIALS`)
   to its path in the container. A key is a long-lived secret, and
   organizations created on or after 2024-05-03 block creating keys by default
   (the `iam.disableServiceAccountKeyCreation` policy). `.dockerignore` keeps
   `*service-account*.json` and `*credentials*.json` files out of the image.

#### Running on Google Cloud

The container plays the tournament, uploads its output and exits; it serves no
HTTP, so on Cloud Run it is a *job* (a Cloud Run service must listen on
`$PORT` and would fail its startup check). The commands below push the image
to the Artifact Registry repository the training image uses
(`scripts/cloud/build_image.sh` creates `reinforce-tactics`), give the job a
service account of its own, and keep the job's config in the bucket its output
goes to.

```bash
PROJECT_ID=my-project
REGION=us-central1
BUCKET=my-tournament-bucket
IMAGE=${REGION}-docker.pkg.dev/${PROJECT_ID}/reinforce-tactics/tournament:latest
SA=tournament-runner@${PROJECT_ID}.iam.gserviceaccount.com

# One-time setup. Skip the repository if build_image.sh already created it.
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com \
  --project=${PROJECT_ID}
gcloud artifacts repositories create reinforce-tactics \
  --repository-format=docker --location=${REGION} --project=${PROJECT_ID}
gcloud storage buckets create gs://${BUCKET} --location=${REGION} --project=${PROJECT_ID}
gcloud iam service-accounts create tournament-runner --project=${PROJECT_ID}
gcloud storage buckets add-iam-policy-binding gs://${BUCKET} \
  --member=serviceAccount:${SA} --role=roles/storage.objectUser

# Build and push, from the repository root. Cloud Run runs only linux/amd64
# images and docker builds for the host's platform by default, so --platform
# makes an ARM host (Apple silicon, for one) build an image Cloud Run can start.
gcloud auth configure-docker ${REGION}-docker.pkg.dev
docker build --platform=linux/amd64 -f docker/tournament/Dockerfile -t ${IMAGE} .
docker push ${IMAGE}
```

The job's config is a copy of `config.json` whose `gcs` section turns the
upload on (`"enabled": true`, `"bucket": "my-tournament-bucket"`, a `prefix`
such as `"tournaments/run-001/"`, `"credentials_file": null`). Copy it, edit
that section, and put it in the bucket's `config/` folder:

```bash
cp docker/tournament/config.json tournament-config.json   # then edit its "gcs" section
gcloud storage cp tournament-config.json gs://${BUCKET}/config/config.json
```

Then create the job and run it. The bucket's `config/` folder is mounted
read-only at `/app/config`, so the runner reads the config from its default
`--config` path, `/app/config/config.json`; `uid` and `gid` hand the mount to
the image's user (`appuser`, UID 1000). `--max-retries=0`, because a retry
plays the whole tournament again from the start.

```bash
gcloud run jobs deploy tournament \
  --image=${IMAGE} \
  --region=${REGION} \
  --project=${PROJECT_ID} \
  --service-account=${SA} \
  --memory=4Gi \
  --task-timeout=60m \
  --max-retries=0 \
  --add-volume=mount-path=/app/config,type=cloud-storage,bucket=${BUCKET},readonly=true,mount-options="only-dir=config;uid=1000;gid=1000"

gcloud run jobs execute tournament --region=${REGION} --project=${PROJECT_ID} --wait

# What the run uploaded
gcloud storage ls --recursive gs://${BUCKET}/tournaments/run-001/
```

To change the tournament, upload a new `config/config.json` with a new
`prefix` and execute the job again. Every uploaded file has a timestamp in its
name, so a reused prefix does not replace the last run's files: it puts both
runs' results and replays in the same folders, and a later `--resume` from
those replays counts the earlier run's games as already played. After pushing
a new image, run the `gcloud run jobs deploy` command again. Raise
`--task-timeout` for long tournaments, and `--cpu` along with
`concurrent_games`.

#### GCS Output Structure

When GCS upload is enabled, files are uploaded with this structure:

```
gs://bucket-name/prefix/
├── results/
│   ├── tournament_results_YYYYMMDD_HHMMSS.json
│   ├── tournament_standings_YYYYMMDD_HHMMSS.csv
│   ├── tournament_matchups_YYYYMMDD_HHMMSS.csv
│   ├── tournament_matrix_YYYYMMDD_HHMMSS.csv
│   └── logs/
│       └── tournament.YYYYMMDDTHHMMSSZ.p{pid}.log
└── replays/
    └── {map_stem}/
        └── game_YYYYMMDD_HHMMSS_idNNNN_{bot1}_vs_{bot2}_{map_stem}.json
```

`{map_stem}` is the map's file name without `.csv` (`beginner` for
`maps/1v1/beginner.csv`), `NNNN` the game's number in the tournament's
schedule (from `0000`), and the log's timestamp is UTC.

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
# From docker/tournament/: download the previous replays into output/replays/
mkdir -p output
gcloud storage cp --recursive gs://my-tournament-bucket/tournament-2024-01/replays output/

# Resume the tournament
docker run --rm \
  -v $(pwd)/config.json:/app/config/config.json:ro \
  -v $(pwd)/output:/app/output \
  reinforce-tactics-tournament --resume /app/output
```
