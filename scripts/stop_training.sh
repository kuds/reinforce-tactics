#!/bin/bash
# Stop (delete) all legacy GCE training instances.
# Prefer Vertex AI jobs via scripts/cloud/submit_vertex_job.sh for new runs.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [ -z "$PROJECT_ID" ]; then
    echo "ERROR: PROJECT_ID is not set and no default gcloud project is configured." >&2
    exit 1
fi

echo "Stopping all training instances in project ${PROJECT_ID}..."

# Get list of training instances
INSTANCES=$(gcloud compute instances list \
    --project="$PROJECT_ID" \
    --filter="name~'rl-trainer-*'" \
    --format="value(name,zone)")

if [ -z "$INSTANCES" ]; then
    echo "No training instances found"
    exit 0
fi

# Stop each instance
while IFS=$'\t' read -r name zone; do
    echo "Stopping $name in $zone..."
    gcloud compute instances delete "$name" --project="$PROJECT_ID" --zone="$zone" --quiet
done <<< "$INSTANCES"

echo "✅ All training instances stopped"
