#!/usr/bin/env bash
# One-time bootstrap for the GCP demo. Run it on your own computer, from the repo root:
#
#   gcloud auth login
#   gcloud auth application-default login
#   bash infra/bootstrap.sh
#
# It creates only what Terraform and GitHub Actions need before they can run:
#   * the Terraform state bucket (versioned),
#   * a private bucket holding the curated library bundle (data/library is uploaded to it),
#   * the deploy service account GitHub Actions impersonates,
#   * a Workload Identity Federation pool + OIDC provider that trusts only this repository's
#     main branch (no service account keys anywhere).
# Terraform (infra/terraform) adopts these with import blocks and manages everything else.
# Safe to re-run: every step checks before it creates.
set -euo pipefail

PROJECT="${PROJECT:-vidquery-demo}"
REGION="${REGION:-us-central1}"
GITHUB_REPO="${GITHUB_REPO:-alisoltani7596/vidquery}"
LIBRARY_DIR="${LIBRARY_DIR:-data/library}"
STATE_BUCKET="${STATE_BUCKET:-$PROJECT-tfstate}"
LIBRARY_BUCKET="${LIBRARY_BUCKET:-$PROJECT-library}"
SA_NAME="github-deployer"
POOL="github"
PROVIDER="github"

say() { printf '\n== %s\n' "$*"; }

command -v gcloud >/dev/null || { echo "gcloud is not installed" >&2; exit 1; }
[[ -d "$LIBRARY_DIR" ]] || { echo "No $LIBRARY_DIR here: run from the repo root, or set LIBRARY_DIR" >&2; exit 1; }
ACCOUNT="$(gcloud config get-value account 2>/dev/null || true)"
[[ -n "$ACCOUNT" ]] || { echo "Run 'gcloud auth login' first" >&2; exit 1; }

say "Project $PROJECT as $ACCOUNT"
gcloud config set project "$PROJECT" >/dev/null
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
BILLING_ACCOUNT="$(gcloud billing projects describe "$PROJECT" --format='value(billingAccountName)' | sed 's#billingAccounts/##')"
[[ -n "$BILLING_ACCOUNT" ]] || { echo "Project $PROJECT has no billing account linked" >&2; exit 1; }
SA_EMAIL="$SA_NAME@$PROJECT.iam.gserviceaccount.com"

say "Enabling the APIs the bootstrap needs"
gcloud services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
    cloudresourcemanager.googleapis.com serviceusage.googleapis.com storage.googleapis.com \
    cloudbilling.googleapis.com billingbudgets.googleapis.com

say "Buckets"
for bucket in "$STATE_BUCKET" "$LIBRARY_BUCKET"; do
    if ! gcloud storage buckets describe "gs://$bucket" >/dev/null 2>&1; then
        gcloud storage buckets create "gs://$bucket" --location="$REGION" \
            --uniform-bucket-level-access --public-access-prevention
    fi
done
gcloud storage buckets update "gs://$STATE_BUCKET" --versioning >/dev/null

say "Deploy service account $SA_EMAIL"
gcloud iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 \
    || gcloud iam service-accounts create "$SA_NAME" --display-name="GitHub Actions deployer"
# Scoped to this one demo project. Terraform needs IAM admin to wire service accounts,
# and the rest covers the services it manages.
for role in roles/editor roles/resourcemanager.projectIamAdmin roles/iam.serviceAccountAdmin \
    roles/iam.serviceAccountUser roles/iam.workloadIdentityPoolAdmin roles/run.admin \
    roles/storage.admin roles/secretmanager.admin roles/artifactregistry.admin \
    roles/cloudfunctions.admin roles/pubsub.admin roles/monitoring.admin \
    roles/serviceusage.serviceUsageAdmin roles/cloudbuild.builds.editor; do
    gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA_EMAIL" \
        --role="$role" --condition=None --quiet >/dev/null
done
# Budgets live on the billing account, so the deployer needs Costs Manager there.
gcloud billing accounts add-iam-policy-binding "$BILLING_ACCOUNT" \
    --member="serviceAccount:$SA_EMAIL" --role=roles/billing.costsManager >/dev/null

say "Workload Identity Federation for $GITHUB_REPO (main branch only)"
gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 \
    || gcloud iam workload-identity-pools create "$POOL" --location=global \
        --display-name="GitHub Actions"
if ! gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" >/dev/null 2>&1; then
    gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
        --workload-identity-pool="$POOL" --display-name="GitHub OIDC" \
        --issuer-uri="https://token.actions.githubusercontent.com" \
        --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
        --attribute-condition="assertion.repository == '$GITHUB_REPO' && assertion.ref == 'refs/heads/main'"
fi
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" --role=roles/iam.workloadIdentityUser \
    --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$GITHUB_REPO" \
    >/dev/null

say "Uploading $LIBRARY_DIR to gs://$LIBRARY_BUCKET/library (private)"
gcloud storage rsync --recursive "$LIBRARY_DIR" "gs://$LIBRARY_BUCKET/library"
gcloud storage du --summarize --readable-sizes "gs://$LIBRARY_BUCKET/library"

say "Done. Paste this block back into the chat (IDs only, nothing secret):"
cat <<EOF
GCP_PROJECT=$PROJECT
GCP_PROJECT_NUMBER=$PROJECT_NUMBER
GCP_REGION=$REGION
GCP_BILLING_ACCOUNT=$BILLING_ACCOUNT
GCP_WIF_PROVIDER=projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER
GCP_DEPLOY_SA=$SA_EMAIL
TF_STATE_BUCKET=$STATE_BUCKET
LIBRARY_BUCKET=$LIBRARY_BUCKET
EOF
