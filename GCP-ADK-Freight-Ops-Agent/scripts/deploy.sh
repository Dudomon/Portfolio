#!/usr/bin/env bash
# Build the image with Cloud Build and roll it out with Terraform.
#   PROJECT_ID=my-project TAG=v2 bash scripts/deploy.sh
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}"
TAG=${TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)}
REGION=${REGION:-us-central1}
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/freight-ops/agent:$TAG"

gcloud builds submit --project "$PROJECT_ID" --region "$REGION" --tag "$IMAGE" .
terraform -chdir=infra apply -auto-approve -var "project_id=$PROJECT_ID" -var "image=$IMAGE"
