# Deploy to Google Cloud Run

Infrastructure is managed with OpenTofu under [`infra/`](../infra/). Images are built and pushed by GitHub Actions (Workload Identity Federation — no JSON keys). Region is **us-central1** for Cloud Run free-tier eligibility. The service scales to zero (`min-instances=0`), uses 1 CPU / 1Gi, and is publicly invokable.

## 1. Manual steps (Google Cloud Console)

1. Create a GCP project (or reuse one) and note the **Project ID**.
2. Link a **billing account** (required even for free-tier usage).
3. Optional but recommended: Billing → Budgets → create a low alert (e.g. $1–5).
4. Enable Cloud Resource Manager if the project is brand new:
   ```bash
   gcloud services enable cloudresourcemanager.googleapis.com --project=YOUR_PROJECT_ID
   ```
5. Install locally: [Google Cloud SDK](https://cloud.google.com/sdk), [OpenTofu](https://opentofu.org/), Docker. Then:
   ```bash
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   gcloud auth application-default login
   ```

You do **not** need to create Artifact Registry, Cloud Run, or service accounts in the Console — OpenTofu creates those.

## 2. OpenTofu state bucket (one-time CLI)

```bash
gcloud storage buckets create "gs://${PROJECT_ID}-tf-state" --location=us-central1
gcloud storage buckets update "gs://${PROJECT_ID}-tf-state" --versioning
```

## 3. Apply infrastructure

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars: set project_id (and github_repo if different)

tofu init -backend-config="bucket=${PROJECT_ID}-tf-state"
tofu apply
tofu output
```

The first apply creates APIs, Artifact Registry, runtime/deploy service accounts, GitHub Workload Identity Federation, and a Cloud Run service on a temporary public hello image (so apply succeeds before your image exists). CI replaces that image on the next deploy.

## 4. GitHub Actions secrets

How CI and Deploy workflows run, including WIF and the CI gate: [github-actions.md](github-actions.md).

In the GitHub repo → Settings → Secrets and variables → Actions, add:

| Secret | Value |
|--------|--------|
| `GCP_PROJECT_ID` | Your GCP project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `tofu output -raw workload_identity_provider` |
| `GCP_SERVICE_ACCOUNT` | `tofu output -raw deploy_service_account` |

## 5. Deploy

Push to `main` / `master` (Deploy runs only after the **CI** workflow succeeds), or run the **Deploy** workflow manually (`workflow_dispatch`). The workflow builds the Dockerfile, pushes to Artifact Registry (`…/hv-cb-detection/hv:$SHA` and `:latest`), and deploys Cloud Run on port **8000** with `/status` probes.

## 6. Smoke test

```bash
SERVICE_URL="$(cd infra && tofu output -raw service_url)"
# Or copy the URL from the workflow summary / Cloud Console → Cloud Run

curl "${SERVICE_URL}/status"
curl -X POST "${SERVICE_URL}/detect" -F "file=@test_images/img1.png"
```

## Free-tier notes

- Keep the service in **us-central1** (or another US free-tier region).
- Leave **min instances at 0**; avoid “CPU always allocated”.
- Artifact Registry has a small free storage allowance — prune old digests if the repo grows.
- Builds run on GitHub Actions (not Cloud Build) to avoid spending Cloud Build minutes.
