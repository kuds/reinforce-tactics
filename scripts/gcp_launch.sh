#!/bin/bash
# Legacy GCE launcher for training instances.
# Prefer Vertex AI jobs via scripts/cloud/submit_vertex_job.sh for new runs.

set -euo pipefail

# Configuration (override via environment variables)
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-central1}"
ZONE="${ZONE:-us-central1-a}"
AR_REPO="${AR_REPO:-reinforce-tactics}"
IMAGE_NAME="${IMAGE_NAME:-rl-trainer}"
TAG="${TAG:-latest}"
IMAGE_URI="${IMAGE_URI:-${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${IMAGE_NAME}:${TAG}}"
BUCKET="${BUCKET:-}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-highmem-8}"
GPU_TYPE="${GPU_TYPE:-nvidia-tesla-t4}"
GPU_COUNT="${GPU_COUNT:-1}"
IMAGE_FAMILY="${IMAGE_FAMILY:-pytorch-latest-gpu}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"

if [ -z "$PROJECT_ID" ]; then
    echo "ERROR: PROJECT_ID is not set and no default gcloud project is configured." >&2
    exit 1
fi
if [ -z "$BUCKET" ]; then
    echo "ERROR: BUCKET is required so trained artifacts are uploaded to GCS before shutdown." >&2
    echo "       export BUCKET=my-bucket" >&2
    exit 1
fi

case "$BUCKET" in
    gs://*) BASE_BUCKET="${BUCKET%/}" ;;
    *)      BASE_BUCKET="gs://${BUCKET%/}" ;;
esac

# Parse arguments
MODE=${1:-flat}  # flat or feudal
TIMESTEPS=${2:-10000000}
SEEDS=${3:-5}

echo "=================================="
echo "Launching GCP Training"
echo "=================================="
echo "Project:   $PROJECT_ID"
echo "Image:     $IMAGE_URI"
echo "Bucket:    $BASE_BUCKET"
echo "Mode:      $MODE"
echo "Timesteps: $TIMESTEPS"
echo "Seeds:     $SEEDS"
echo "=================================="

# Build and push Docker image to Artifact Registry
echo "Building Docker image..."
docker build -t "${IMAGE_URI}" .
docker push "${IMAGE_URI}"

# Launch training instances (one per seed)
for seed in $(seq 0 $((SEEDS-1))); do
    INSTANCE_NAME="rl-trainer-${MODE}-seed${seed}-$(date +%s)"
    GCS_OUTPUT_URI="${BASE_BUCKET}/jobs/${INSTANCE_NAME}"

    echo "Launching instance: $INSTANCE_NAME"

    gcloud compute instances create "$INSTANCE_NAME" \
        --project="$PROJECT_ID" \
        --zone="$ZONE" \
        --machine-type="$MACHINE_TYPE" \
        --accelerator="type=${GPU_TYPE},count=${GPU_COUNT}" \
        --image-family="$IMAGE_FAMILY" \
        --image-project="$IMAGE_PROJECT" \
        --boot-disk-size=100GB \
        --boot-disk-type=pd-ssd \
        --scopes=cloud-platform \
        --maintenance-policy=TERMINATE \
        --metadata=startup-script="#!/bin/bash
            set -euo pipefail
            gcloud auth configure-docker ${REGION}-docker.pkg.dev --quiet
            docker pull ${IMAGE_URI}
            docker run --gpus all \
                -e GCS_OUTPUT_URI=${GCS_OUTPUT_URI} \
                ${IMAGE_URI} \
                python3 scripts/train/train_feudal_rl.py \
                    --mode ${MODE} \
                    --total-timesteps ${TIMESTEPS} \
                    --seed ${seed} \
                    --n-envs 4 \
                    --device cuda

            # Shutdown instance after training and final GCS sync
            shutdown -h now
        "

    echo "✅ Instance $INSTANCE_NAME launched (outputs: ${GCS_OUTPUT_URI})"
done

echo ""
echo "=================================="
echo "All instances launched!"
echo "=================================="
echo "Monitor progress:"
echo "  gcloud compute instances list --project=${PROJECT_ID}"
echo "  gcloud compute ssh <instance-name> --project=${PROJECT_ID} --zone=${ZONE}"
