# Cloud Training on Vertex AI

Run a single, long-running training job on Google Cloud using the project's
Docker image and Vertex AI **custom jobs**. You build the image once, push it to
Artifact Registry, then submit a job with a CLI command. Vertex provisions a
GPU machine, runs your training command to completion (which can take hours or
days), streams logs, and tears the machine down afterwards.

Because that machine is ephemeral, the image's entrypoint
([`scripts/cloud/vertex_train.py`](../scripts/cloud/vertex_train.py)) uploads the
output directories (`models/`, `checkpoints/`, `tensorboard/`, `logs/`, and the
curriculum runs under `benchmarks/bootstrap/`) to Google Cloud Storage
**periodically and on exit**, so your trained model survives the job ending (or
being preempted/cancelled). A preempted or cancelled job keeps everything up to
its last periodic sync (every `SYNC_INTERVAL` seconds) plus whatever the final
upload manages in Vertex's shutdown grace period.

## Prerequisites

- A GCP project with billing enabled.
- The [`gcloud` CLI](https://cloud.google.com/sdk/docs/install) installed and
  authenticated (`gcloud auth login`, `gcloud config set project PROJECT_ID`).
- These APIs enabled:
  ```bash
  gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
  ```
- A GCS bucket for outputs (in the same region as the job for best performance):
  ```bash
  gcloud storage buckets create gs://YOUR_BUCKET --location=us-central1
  ```
- GPU quota for the region (e.g. `NVIDIA_TESLA_T4` in `us-central1`). Check under
  *IAM & Admin → Quotas* and request an increase if needed.

## 1. Build and push the image

```bash
PROJECT_ID=your-project REGION=us-central1 ./scripts/cloud/build_image.sh
```

This uses **Cloud Build** (no local Docker required), creates the Artifact
Registry repo `reinforce-tactics` on first run, and pushes:

```
us-central1-docker.pkg.dev/your-project/reinforce-tactics/rl-trainer:latest
```

Override `AR_REPO`, `IMAGE_NAME`, `TAG`, or `BUILD_TIMEOUT` via environment
variables. To build locally instead:

```bash
docker build -t us-central1-docker.pkg.dev/your-project/reinforce-tactics/rl-trainer:latest .
docker push   us-central1-docker.pkg.dev/your-project/reinforce-tactics/rl-trainer:latest
```

## 2. Submit a training job

Everything after the script name is the training command run inside the
container. The image entrypoint wraps it with GCS sync.

```bash
# No command: the starter curriculum, the image's default
# (python3 scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml)
BUCKET=YOUR_BUCKET ./scripts/cloud/submit_vertex_job.sh

# Feudal RL: the first phase, on the 6x6 starter map against the passive bot
# (the config's header has the command for the next phase; without --config the
# script starts on a 20x20 map against SimpleBot, where an untrained agent
# never wins)
BUCKET=YOUR_BUCKET ./scripts/cloud/submit_vertex_job.sh \
  python3 scripts/train/train_feudal_rl.py --config configs/feudal/feudal_rl.yaml --device cuda
```

`BUCKET` is required — it's where artifacts land. Outputs for a job go to
`gs://BUCKET/jobs/<JOB_NAME>/{models,checkpoints,tensorboard,logs}/`, and a
`train_bootstrap.py` run to `gs://BUCKET/jobs/<JOB_NAME>/<run timestamp>/`.

The default job is one curriculum stage (SimpleBot on the 6x6 starter map) of
at most 500k steps, 1M if the stage spends its retry, on whatever device the
machine has. It ends with exit code `0` when the stage promotes and `3` when
it runs out of budget first (Vertex then shows the job as *Failed*; the run,
with its `final_model.zip`, is in the bucket either way; see
[Exit codes](#exit-codes)). An argument-less job starts a new run each time:
to continue an interrupted one, see
[Resuming an interrupted run](#resuming-an-interrupted-run), or launch seeds
with `scripts/train/run_seeds.py --backend vertex`, which restores and resumes
them.

### Choosing a config on the CLI

Pass the training command's own flags through the submit script. Which entry
points accept `--config <yaml>`:

| Entry point | `--config`? |
|---|---|
| `scripts/train/train_bootstrap.py` (curriculum) | ✅ |
| `scripts/train/train_feudal_rl.py` | ✅ |
| `scripts/train/train_alphazero.py` | ✅ |
| `scripts/train/train_self_play.py` | ✅ |

### Curriculum bootstrap — charts & videos

`scripts/train/train_bootstrap.py` is a headless CLI mirror of
`notebooks/ppo_bootstrap.ipynb`: it runs the curriculum (`run_curriculum`),
writes all the diagnostic **charts** (`viz.plot_*`), and records a per-stage
replay **video** (`.mp4`) — the same artifacts the notebook produces, minus the
Colab/Drive bits. The image already bundles the libraries (matplotlib, pygame,
opencv, imageio+ffmpeg) and forces headless rendering (`SDL_VIDEODRIVER=dummy`,
`MPLBACKEND=Agg`), so it runs unattended.

```bash
# Reproduce the ppo_bootstrap pipeline on Vertex; pick the YAML with --config
BUCKET=YOUR_BUCKET ./scripts/cloud/submit_vertex_job.sh \
  python3 scripts/train/train_bootstrap.py \
    --config configs/ppo/bootstrap.yaml --device cuda

# With a BC warm-start built first. The scenario maps must match the config's
# stage maps: skirmish_bc_selfplay.yaml and bc_skirmish_warmstart.yaml are both 8x8.
# The scenarios take the config's unit roster and the seats its agent_seat trains;
# a tenth of the episodes is held out and reported per seat (charts/bc/: the JSON
# statistics and the BC sanity eval are written with --skip-plots too).
BUCKET=YOUR_BUCKET ./scripts/cloud/submit_vertex_job.sh \
  python3 scripts/train/train_bootstrap.py \
    --config configs/ppo/skirmish_bc_selfplay.yaml \
    --build-bc --bc-scenarios configs/imitation/bc_skirmish_warmstart.yaml --device cuda
```

The script writes everything under one run directory
(`benchmarks/bootstrap/<timestamp>/` by default) — `charts/`, `videos/`,
`checkpoints/`, the config snapshot, `bootstrap_results.csv`, `final_model.zip` —
and that whole tree ends up in `gs://BUCKET/jobs/<JOB_NAME>/<timestamp>/`: on
success, on a stall, on an error, and on the `SIGTERM` Vertex sends when a job
is cancelled or preempted. While the run is in progress, the entrypoint's
periodic sync mirrors `benchmarks/bootstrap/` to that location, and its final
sync after the script exits uploads whatever changed since, so the script
leaves the upload to it rather than re-sending every checkpoint inside the
shutdown grace period. Run outside the entrypoint, or with a `--gcs-output` or
`--output-dir` the entrypoint does not sync to that same place, the script
uploads the tree itself on the way out. Checkpoints are written to a
`.partial` file and renamed into place, so a run stopped mid-save never
replaces a good `best_model.zip` (locally or in the bucket) with a truncated
one.

Useful flags: `--skip-videos`, `--skip-plots`, `--sanity-episodes N`,
`--set dotted.key=value` (config overrides), `--gcs-output gs://...`
(explicit destination). Run `python3 scripts/train/train_bootstrap.py --help`
for the full list. Fetch the results with:

```bash
gcloud storage cp -r gs://YOUR_BUCKET/jobs/JOB_NAME ./bootstrap_run
```

#### Exit codes

`train_bootstrap.py` exits with a code that says how the run ended. Vertex marks
a job **Failed** for any non-zero exit, so a stalled curriculum no longer shows
up as a success; the entrypoint passes the code through unchanged.

| Code | Meaning | Artifacts |
|---|---|---|
| `0` | Every curriculum stage promoted | Complete, uploaded |
| `1` | Failure: an exception during the run (see the traceback in the log), a config the run cannot start with (a `warm_start_path` that does not load into the network it builds, `--build-bc` scenarios whose roster, fog or grid the first stage's env cannot use), or a run directory that cannot be resumed (for one, with a config that differs from the run's record and no `--force`) | Whatever the run wrote, uploaded (nothing for a startup error) |
| `2` | Usage error, reported as a `train_bootstrap.py: error: ...` message without a traceback: bad arguments (argparse, a malformed `--set`, flags that cannot be combined such as `--seed` with `--set seed=...`), a `--config` / `--set` value that does not load or validate (an unknown key, a value out of range, `env.per_turn_potential` without `ppo.turn_discounting` whatever the config's `algorithm` label, an unknown device, policy or extractor class, no curriculum stages), on a resume a `resolved_config.yaml` that does not load, a `warm_start_path` or `--bc-scenarios` file that does not exist (or a scenario file that does not load, or names a bot or a map file that does not exist or a count that is not a positive integer), or with `--strict` a config field the curriculum runner does not read (on `--resume` without `--config`, a `--set` key it does not read, set away from its default) | None; the run never started |
| `3` | **Stalled**: a stage used its `max_timesteps` budget, and its retries (`curriculum.max_retries`, default 1: one more full budget from the stage's `best_model.zip`), without meeting its promotion criterion | Partial run post-processed (charts, videos, sanity eval) and uploaded; `run_status.json` says `curriculum_stalled` |
| `130` | Interrupted with Ctrl-C (`SIGINT`) | Uploaded |
| `143` | Terminated by `SIGTERM` (Vertex cancel/preemption, `docker stop`) | Uploaded on the way out, within the grace period |

A `SIGTERM` that arrives once the run has ended, while its upload is in
progress, is ignored so the upload can finish; the exit code then still reports
how the run ended.

`train_feudal_rl.py`, `train_self_play.py` and `train_alphazero.py` use `0`,
`1`, `130` and `143` the same way (they have no `3`), and `2` for a usage
error, a `<script>: error: ...` message without a traceback, before the run
directory exists: bad arguments (among them a map file that does not exist
and, for the feudal and self-play trainers, a device torch cannot parse), a
`--config` file (or an AlphaZero `--set` item) that does not load or
validate, or with `--strict` a config field the run does not read.

The entrypoint (`scripts/cloud/vertex_train.py`) adds three endings of its own,
each with an `ERROR` line in the job log that names the cause:

| Code | Meaning |
|---|---|
| `2` | The output destination cannot be used (not a `gs://` URI, or the image has no `google-cloud-storage`). The command was not started: nothing it wrote could have been kept |
| `1` | `RESTORE_DIRS` could not be downloaded. The command was not started, so a resubmitted seed never begins again from step 0 over its own history |
| `74` | The command exited `0`, and the final sync and one retry still left files that are not in the bucket. `run_seeds.py` reports such a seed instead of calling it finished |

A command that ended with its own non-zero code keeps that code whatever the
upload did.

#### Resuming an interrupted run

A run that ended with `143` (or `130`, or was killed outright) can continue
where it stopped. Download its directory (or run in the same container) and
pass it to `--resume`:

```bash
python3 scripts/train/train_bootstrap.py --resume ./bootstrap_run --device cuda
```

The stages whose `config.json` says `promoted: true` are skipped (so are
stages whose `config.json` write failed but whose promotion `run_manifest.json`
recorded); the stage that was running continues from its rolling
`<stage>/latest.zip` (saved every `eval.checkpoint_freq` stage steps, on
promotion, and on `SIGTERM`) with the rest of its budget, its eval timeline,
promotion streak, best-model record and schedule positions (see
`run_manifest.json`). A stage whose checkpoint was taken on its promoting eval
is finished rather than trained again, and a retry killed before its first
checkpoint restarts from the checkpoint it began from. A run killed after its
last stage promoted but before `final_model.zip` / `run_status.json` is written
up without training: `final_model.zip` comes from the last stage's
`best_model.zip` (with `restore_best_checkpoint_between_stages`) or
`stage_final.zip`, and `run_status.json` says `completed_curriculum` with
`finished_on_resume: true`. `num_timesteps` and the
TensorBoard curves continue. Without `--config` the run's own
`resolved_config.yaml` is used (a record written before the eval-gate change
keeps its greedy gate, greedy-only evals, no stall retries and a constant
learning rate, since `ppo.lr_schedule` was not applied then). `--strict` does
not judge that record: it was checked when the run was created, and what it
holds in the sections the curriculum runner does not read are the defaults of
the code that wrote it. It does judge the `--set` keys given with it: one the
runner does not read is a warning, and an error with `--strict`. A config that
differs from the record in what is trained or measured is refused unless
`--force`; only the fields the runner reads are compared, so the other
trainers' sections (`feudal`, `self_play`, `alphazero`), `logging`,
`total_timesteps`, `algorithm` and `ppo.device` may differ, and a run recorded
before one of their defaults changed resumes with the config that started it.
With `--force` the edited PPO hyperparameters and the seed apply from the
resume point on; a different `ppo.policy`, `ppo.policy_kwargs` or
`env.action_space_type` is refused even then, because the checkpoint's network
is what continues.
`--force` is also needed to resume a run whose records stop short of stages
that already have output (resuming would overwrite them), a `--build-bc`
run stopped before its warm start was built (it then resumes without one;
`--resume-if-exists --build-bc`, the command `run_seeds.py` repeats, builds
the warm start again instead, and continues a run whose warm start is built
with the checkpoint its record names), or
a run directory whose `resolved_config.yaml` was lost (pass its config with
`--config`; it must train the action space of the checkpoint the resume
continues, which is checked before anything is written). The warm-start checkpoint has to exist only when no checkpoint
of the run was saved yet, so stage 1 starts over. A plain `--output-dir`
that already holds a run is refused rather than started over in place. A
stalled run (`run_status.json` says `curriculum_stalled`) is not resumed: start
a new run with `warm_start_path` set to the stalled stage's `best_model.zip`.
`metadata_write_failures` in `run_status.json` counts the best-effort writes
that failed in every session of the run.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `PROJECT_ID` | current gcloud project | GCP project |
| `REGION` | `us-central1` | Region for the job and image |
| `BUCKET` | *(required)* | GCS bucket for outputs (name or `gs://` URI) |
| `JOB_NAME` | `rt-train-<timestamp>` | Display name and output subfolder |
| `IMAGE_URI` | derived | Full image URI (overrides `AR_REPO`/`IMAGE_NAME`/`TAG`) |
| `MACHINE_TYPE` | `n1-highmem-8` | Worker machine type |
| `ACCELERATOR_TYPE` | `NVIDIA_TESLA_T4` | GPU type |
| `ACCELERATOR_COUNT` | `1` | GPUs per replica (`0` = CPU-only) |
| `REPLICA_COUNT` | `1` | Worker replicas |
| `SYNC_INTERVAL` | `300` | Seconds between GCS syncs (`0` = only on exit) |
| `SYNC_DIRS` | *(unset)* | Extra local dirs to sync, comma-separated: `dir` goes to `gs://.../jobs/<name>/dir/`, `dir=prefix` to `.../prefix/`, and `dir=` straight into `gs://.../jobs/<name>/`. A file under two entries (e.g. `benchmarks` and the default `benchmarks/bootstrap`) is uploaded to both places, and a warning is logged. Sets `GCS_SYNC_DIRS` in the container |
| `OUTPUT_URI` | `gs://<BUCKET>/jobs/<JOB_NAME>` | The job's `gs://` output base. `scripts/train/run_seeds.py` sets `gs://<BUCKET>/jobs/<group>` so every seed of a group lands under one prefix (`<base>/<group>_s<seed>/`) |
| `RESTORE_DIRS` | *(unset)* | Dirs to download from the output base before the command starts, as `dir=prefix` entries (the `SYNC_DIRS` syntax). Sets `GCS_RESTORE_DIRS`; a resubmitted seed job restores its run dir this way and `train_bootstrap.py --resume-if-exists` continues it. `charts/`, `videos/`, `checkpoints/`, `traces/` and `tensorboard/` are not restored; a failed restore fails the job before the command runs |
| `RESTART_ON_WORKER_RESTART` | *(unset)* | `1` adds `scheduling.restartJobOnWorkerRestart: true` to the job spec |
| `RT_LOG_LEVEL` | *(unset)* | Log level SPEC for the job; see [logging.md](logging.md). Passed to the container when set; `run_seeds.py` also sets `RT_LOG_CONTEXT`, the run, seed and job that name the job's log files |
| `SERVICE_ACCOUNT` | *(unset)* | Run the job as this service account |

On success the submit script prints `JOB_RESOURCE=projects/.../customJobs/<id>`,
which `run_seeds.py` records so that a relaunch checks the job's state before
it would resubmit. Multi-seed runs: see [validation_run.md](validation_run.md).

## 3. Monitor the job

```bash
gcloud ai custom-jobs list --region=us-central1
gcloud ai custom-jobs stream-logs JOB_ID --region=us-central1
```

You can also watch it in the Cloud Console under *Vertex AI → Training → Custom
jobs*.

The wrapper writes its own log to
`logs/vertex_train.<UTC>[.<run>-s<seed>].p<pid>.log`, synced to
`gs://<bucket>/jobs/<name>/logs/` (`<name>` is the group for `run_seeds.py`
jobs). `train_bootstrap.py` writes `<run>/logs/train.*.log`, which is uploaded
with the run to `gs://<bucket>/jobs/<name>/<run>/logs/`. See
[logging.md](logging.md) for the levels, the context on each line and how to
read the files.

## 4. Retrieve the trained model

```bash
gcloud storage ls   gs://YOUR_BUCKET/jobs/JOB_NAME/
gcloud storage cp -r gs://YOUR_BUCKET/jobs/JOB_NAME ./bootstrap_run
```

Then evaluate locally. A `train_bootstrap.py` run is the `<run timestamp>/`
directory in there; its `final_model.zip` is played with the settings the run
recorded:

```bash
python main.py --mode evaluate --model ./bootstrap_run/RUN_TIMESTAMP/final_model.zip --episodes 20
```

## How artifact persistence works

The container entrypoint is the wrapper, not the training command directly:

```dockerfile
ENTRYPOINT ["python3", "scripts/cloud/vertex_train.py"]
CMD ["python3", "scripts/train/train_bootstrap.py", "--config", "configs/ppo/maskable_ppo.yaml"]
```

The wrapper:

1. Resolves the GCS destination from `GCS_OUTPUT_URI` (set by the submit script),
   falling back to Vertex's `AIP_MODEL_DIR`. With neither set it just runs
   locally — the same image works on your laptop. With `GCS_RESTORE_DIRS`
   set, it first downloads those prefixes of the destination into the named
   local directories (before the command and before any sync).
2. Runs the training command as a child process, with `GCS_WRAPPER_SYNC` in its
   environment describing what the final sync will upload.
3. Every `GCS_SYNC_INTERVAL` seconds, uploads `models/`, `checkpoints/`,
   `tensorboard/`, and `logs/` to `gs://.../jobs/<name>/<dir>/`, each run
   directory under `benchmarks/bootstrap/` to `gs://.../jobs/<name>/<run>/` (the
   same place `train_bootstrap.py` uploads it to when run on its own), and any
   `GCS_SYNC_DIRS` entries. Unchanged files, and `*.partial` files still being
   written, are skipped. A file the trainer removed after the job uploaded or
   restored it (a promoted stage's `latest.zip`, the `bc_warmstart.pending`
   marker of a `--build-bc` run) is deleted from the bucket by a later sync,
   so a resubmitted job restores the run as it stood. Objects the job did not
   upload or restore are never deleted.
4. Forwards `SIGTERM`/`SIGINT` (Vertex sends `SIGTERM` on cancel/preemption) to
   the trainer so it can checkpoint, then performs a **final sync** before exit.
   `train_bootstrap.py` turns the `SIGTERM` into a clean exit (code 143); seeing
   `GCS_WRAPPER_SYNC` cover its run directory, it leaves the upload to this final
   sync, which only sends what changed since the last periodic one.
5. Exits with the trainer's exit code, or `128 + N` when the trainer was killed by
   signal `N`.

A failed upload is logged and tried again by the next sync (a file is recorded
as sent only once it is stored). An object that cannot be deleted (a service
account that may create objects but not delete them) is logged as a warning
and stays in the bucket; the job does not fail for it. `run_manifest.json` is uploaded last, and only
when every other file of its run directory was stored, so the bucket never
holds a manifest that is ahead of the `latest.zip` it describes. A restored run
directory whose manifest is nevertheless ahead of its checkpoint is reported
with an `ERROR` line before the command starts (a run stored before that
ordering, say), and `train_bootstrap.py` then resumes from the step the
checkpoint holds: the evals recorded after it, the promotion streak and the
regression guard's count are left out, and the manifest's `resume_rollbacks`
records the rollback. A `latest.zip` from before the attempt in progress began
is refused. What is still missing after the
final sync and its retry fails the job (exit `74` above).

## IAM / permissions

By default a custom job runs as the **Vertex AI Custom Code Service Agent**. For
the GCS upload to succeed, that identity (or a `SERVICE_ACCOUNT` you pass) needs
write access to the bucket:

```bash
# Grant the job's service account object access to the bucket
gcloud storage buckets add-iam-policy-binding gs://YOUR_BUCKET \
  --member="serviceAccount:YOUR_SERVICE_ACCOUNT" \
  --role="roles/storage.objectAdmin"
```

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Job fails at once with `Cannot sync outputs to ... not starting the command` (exit 2) | The destination is not a `gs://` URI, or the image wasn't built with the `[cloud]` extra. Rebuild with `build_image.sh` (the `Dockerfile` installs it). |
| Job marked *Failed* with exit code 74 | The run finished but its upload did not: read the `Sync to ... is incomplete` line in the log (usually a permission or quota error on the bucket). |
| Job runs but bucket stays empty | Service account lacks `storage.objectAdmin` on the bucket (see IAM above). |
| Bootstrap job marked *Failed* with exit code 3 | The curriculum stalled (see [Exit codes](#exit-codes)); the partial run is in the bucket. |
| `Quota exceeded` on submit | Request GPU quota for the region, or set `ACCELERATOR_COUNT=0` for a CPU smoke test. |
| Cloud Build times out | Raise `BUILD_TIMEOUT` (e.g. `BUILD_TIMEOUT=7200s`). |
| Want a shell in the image | `docker run --entrypoint bash -it IMAGE_URI` (bypasses the wrapper). |
