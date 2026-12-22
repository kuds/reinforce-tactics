#!/usr/bin/env bash
#
# Set up a dedicated GCP project that a Claude cloud session can train in.
# Run it in Google Cloud Shell, or anywhere gcloud is signed in as an owner.
#
# It creates (or reuses, on a re-run) the project, links billing, enables the
# APIs, creates a bucket and a `claude-trainer` service account that can build
# images, create VMs and submit Vertex AI jobs, then prints the environment
# variables to paste into the Claude environment's settings. The last of them
# is the service account's private key: paste it nowhere else.
#
# The roles are broad (Compute instances, Storage admin, Artifact Registry
# admin), so the script refuses a project it did not create itself. Keep
# nothing else in that project.
#
#   PROJECT_ID       New project's ID                    (REQUIRED)
#   BILLING_ACCOUNT  `gcloud billing accounts list`      (REQUIRED until linked)
#   REGION           Region                              (default: us-central1)
#   BUCKET           Bucket name, without gs://          (default: <PROJECT_ID>-training)
#   BUDGET           Monthly budget alert, e.g. 100USD   (optional; does not cap spend)
#   NEW_KEY          1 = create another key when one exists
#
# Example:
#   PROJECT_ID=my-rt-claude BILLING_ACCOUNT=XXXXXX-XXXXXX-XXXXXX BUDGET=100USD \
#     ./scripts/cloud/setup_claude_access.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-}"
BILLING_ACCOUNT="${BILLING_ACCOUNT:-}"
REGION="${REGION:-us-central1}"
BUDGET="${BUDGET:-}"
LABEL="claude-sandbox"
SA_NAME="claude-trainer"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

step() { echo "==> $*" >&2; }

# New service accounts and freshly enabled APIs take a while to be visible to
# IAM, so the first grant can fail for no lasting reason.
retry() {
  local attempt
  for attempt in 1 2 3 4 5; do
    "$@" >/dev/null && return 0
    echo "    attempt ${attempt} failed, waiting..." >&2
    sleep $((attempt * ${RETRY_DELAY:-5}))
  done
  die "still failing after 5 attempts: $*"
}

[[ -n "${PROJECT_ID}" ]] || die "set PROJECT_ID to the ID of the new project."
command -v gcloud >/dev/null || die "gcloud is not installed (Cloud Shell has it)."
BUCKET="${BUCKET:-${PROJECT_ID}-training}"
BUCKET="${BUCKET#gs://}"
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

if gcloud projects describe "${PROJECT_ID}" >/dev/null 2>&1; then
  mark="$(gcloud projects describe "${PROJECT_ID}" --format="value(labels.${LABEL})")"
  [[ "${mark}" == "true" ]] ||
    die "project ${PROJECT_ID} exists and was not created by this script. Pick a new ID."
else
  [[ -n "${BILLING_ACCOUNT}" ]] ||
    die "set BILLING_ACCOUNT (see: gcloud billing accounts list)."
  step "Creating project ${PROJECT_ID}"
  gcloud projects create "${PROJECT_ID}" --labels="${LABEL}=true"
fi

if [[ "$(gcloud billing projects describe "${PROJECT_ID}" --format='value(billingEnabled)')" != "True" ]]; then
  [[ -n "${BILLING_ACCOUNT}" ]] ||
    die "set BILLING_ACCOUNT (see: gcloud billing accounts list)."
  step "Linking billing"
  gcloud billing projects link "${PROJECT_ID}" --billing-account="${BILLING_ACCOUNT}" >/dev/null
fi

step "Enabling APIs (takes a few minutes)"
apis=(compute aiplatform artifactregistry cloudbuild iam logging serviceusage)
[[ -z "${BUDGET}" ]] || apis+=(billingbudgets)
gcloud services enable "${apis[@]/%/.googleapis.com}" --project="${PROJECT_ID}"

if ! gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1; then
  step "Creating bucket gs://${BUCKET}"
  gcloud storage buckets create "gs://${BUCKET}" --project="${PROJECT_ID}" --location="${REGION}"
fi

if ! gcloud iam service-accounts describe "${SA}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  step "Creating service account ${SA}"
  gcloud iam service-accounts create "${SA_NAME}" --project="${PROJECT_ID}" \
    --display-name="Claude training runs"
fi

grant() { # member role
  retry gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:$1" --role="roles/$2" --condition=None
}

step "Granting ${SA_NAME} its roles"
# viewer: `gcloud builds submit` needs it to stream the build log.
for role in viewer compute.instanceAdmin.v1 aiplatform.user artifactregistry.admin \
  cloudbuild.builds.editor serviceusage.serviceUsageConsumer storage.admin; do
  grant "${SA}" "${role}"
done

# Cloud Build and new VMs run as the project's default compute account.
number="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
RUN_SA="${number}-compute@developer.gserviceaccount.com"
step "Granting ${RUN_SA} what builds and VMs need"
for role in cloudbuild.builds.builder logging.logWriter storage.objectAdmin; do
  grant "${RUN_SA}" "${role}"
done
retry gcloud iam service-accounts add-iam-policy-binding "${RUN_SA}" \
  --project="${PROJECT_ID}" --member="serviceAccount:${SA}" \
  --role="roles/iam.serviceAccountUser"

if [[ -n "${BUDGET}" ]]; then
  name="claude-${PROJECT_ID}"
  if ! existing="$(gcloud billing budgets list --billing-account="${BILLING_ACCOUNT}" \
    --billing-project="${PROJECT_ID}" --format='value(displayName)')"; then
    echo "WARNING: could not list budgets; set one in the console (Billing > Budgets)." >&2
  elif ! grep -qxF "${name}" <<<"${existing}"; then
    step "Creating a ${BUDGET} budget alert"
    gcloud billing budgets create --billing-account="${BILLING_ACCOUNT}" \
      --billing-project="${PROJECT_ID}" --display-name="${name}" \
      --budget-amount="${BUDGET}" --filter-projects="projects/${PROJECT_ID}" \
      --threshold-rule=percent=0.5 --threshold-rule=percent=1.0 >/dev/null ||
      echo "WARNING: budget alert not created; set it in the console (Billing > Budgets)." >&2
  fi
fi

keys="$(gcloud iam service-accounts keys list --iam-account="${SA}" \
  --project="${PROJECT_ID}" --managed-by=user --format='value(name)')"
if [[ -n "${keys}" && "${NEW_KEY:-0}" != "1" ]]; then
  echo
  echo "Setup is complete. ${SA} already has a key, so no new one was made."
  echo "Lost it? Re-run with NEW_KEY=1 and delete the old key in the console."
  exit 0
fi

key_dir="$(mktemp -d)"
trap 'rm -rf "${key_dir}"' EXIT
step "Creating a key"
gcloud iam service-accounts keys create "${key_dir}/key.json" \
  --iam-account="${SA}" --project="${PROJECT_ID}" ||
  die "key creation refused. If your organization forbids service account keys, run Claude on your own computer instead."
encoded="$(base64 <"${key_dir}/key.json" | tr -d '\n')"

cat <<EOF

Done. Add these to a new Claude environment (not your Default), in its
environment variables. The first line is a secret: paste it nowhere else.

GCP_SA_KEY_B64=${encoded}
PROJECT_ID=${PROJECT_ID}
REGION=${REGION}
BUCKET=${BUCKET}

Then clear this terminal (command: clear). For GPU runs, request quota under
IAM & Admin > Quotas: Vertex AI and Compute Engine count GPUs separately.
EOF
