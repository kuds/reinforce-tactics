# Cloud training scripts (Vertex AI)

Submit a single, long-running training run on Google Cloud as a **Vertex AI
custom job**, using the project's Docker image. Artifacts are synced to GCS so
they survive the ephemeral job.

| File | Purpose |
|---|---|
| `setup_claude_access.sh` | One-time: create a dedicated project, service account and key so a Claude cloud session can build images, create VMs and submit jobs. Run it in Cloud Shell; its header lists the variables. |
| `build_image.sh` | Build the training image and push it to Artifact Registry (via Cloud Build). |
| `submit_vertex_job.sh` | Submit a Vertex AI custom job running a training command. |
| `vertex_train.py` | Container entrypoint: restores any `GCS_RESTORE_DIRS` from GCS, runs the training command and syncs `models/`, `checkpoints/`, `tensorboard/`, `logs/` and the `benchmarks/bootstrap/` runs (plus any `GCS_SYNC_DIRS`) to GCS (periodic + on exit). |

Several seeds of the bootstrap curriculum (one job per seed, resubmittable,
all under `gs://<bucket>/jobs/<group>/`) are launched with
`scripts/train/run_seeds.py --backend vertex`; see
[docs/validation_run.md](../../docs/validation_run.md).

## Quickstart

```bash
# 1. Build + push the image (creates the Artifact Registry repo on first run)
PROJECT_ID=your-project REGION=us-central1 ./scripts/cloud/build_image.sh

# 2. Submit a job (BUCKET is required — where outputs are uploaded). With no
#    command it runs the starter curriculum (one stage, at most 1M steps):
#    python3 scripts/train/train_bootstrap.py --config configs/ppo/maskable_ppo.yaml
BUCKET=your-bucket ./scripts/cloud/submit_vertex_job.sh

# ...or name the command: the full curriculum, as in the ppo_bootstrap
# notebook (charts + videos):
BUCKET=your-bucket ./scripts/cloud/submit_vertex_job.sh \
  python3 scripts/train/train_bootstrap.py --config configs/ppo/bootstrap.yaml --device cuda

# 3. Monitor
gcloud ai custom-jobs list --region=us-central1
gcloud ai custom-jobs stream-logs JOB_ID --region=us-central1

# 4. Fetch the run (final_model.zip, per-stage checkpoints, charts, videos)
gcloud storage cp -r gs://your-bucket/jobs/JOB_NAME ./bootstrap_run
```

See **[docs/vertex_training.md](../../docs/vertex_training.md)** for prerequisites
(API enablement, GPU quota, IAM), all configuration variables, and
troubleshooting.
