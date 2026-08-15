# GitHub Actions

Two workflows live under [`.github/workflows/`](../.github/workflows/):

| Workflow | File | What it does |
| --- | --- | --- |
| **CI** | `ci.yml` | Lint, format check, and tests |
| **Deploy** | `deploy.yml` | Build the Docker image, push to Artifact Registry, deploy Cloud Run |

CI is the same checks as `./scripts/run_tests.sh`. Deploy runs only after CI succeeds on `main` / `master` (or when you start it by hand). First-time GCP setup and secrets: [docs/deploy.md](deploy.md).

```mermaid
flowchart LR
  push[Push or pull request]
  ci[CI workflow]
  main[main / master and CI green]
  deploy[Deploy workflow]
  run[Cloud Run]
  push --> ci
  ci --> main --> deploy --> run
```

## CI

Triggers:

- Push to `main` or `master`
- Every pull request

Job `check` on `ubuntu-latest`:

1. Check out the repo
2. Python 3.12 with pip cache
3. `pip install -r requirements.txt -r requirements-dev.txt`
4. `ruff check .`
5. `ruff format --check .`
6. `pytest`

A failing step fails the workflow. Pull requests never deploy; they only run CI.

## Deploy

Triggers:

- **Automatic:** `workflow_run` after the **CI** workflow completes on `main` or `master`. The job is skipped unless that CI run **succeeded**.
- **Manual:** Actions → Deploy → Run workflow (`workflow_dispatch`). This does not wait for CI; use it only when you intend to ship the current commit.

The workflow checks out the commit that passed CI (`workflow_run.head_sha`), or `github.sha` on a manual run. It then:

1. Authenticates to GCP with Workload Identity Federation (OIDC — no JSON key)
2. Logs in to Artifact Registry in `us-central1`
3. Builds the Dockerfile and pushes `…/hv-cb-detection/hv:$SHA` and `:latest`
4. Deploys Cloud Run service `hv-cb-detection` on port **8000** with `/status` startup and liveness probes, `ALLOW_DEBUG=false`, 1 CPU / 1Gi, min instances 0, max 2
5. Writes the service URL to the job summary

Builds run on GitHub-hosted runners (not Cloud Build) so they do not spend Cloud Build minutes.

### Permissions

The workflow requests `contents: read` and `id-token: write`. The latter is required for GitHub’s OIDC token so GCP can mint short-lived credentials.

## Secrets

Repo → Settings → Secrets and variables → Actions:

| Secret | Source |
| --- | --- |
| `GCP_PROJECT_ID` | GCP project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `tofu output -raw workload_identity_provider` |
| `GCP_SERVICE_ACCOUNT` | `tofu output -raw deploy_service_account` |

OpenTofu creates the WIF pool and binds it to this repository (`github_repo` in `infra/terraform.tfvars`). Only that `owner/name` can impersonate the deploy service account.

If secrets are missing or WIF does not match the repo, the **Authenticate to Google Cloud** step fails. Fork PRs cannot deploy; they never trigger this workflow.

## What not to change without intent

- Do not add long-lived GCP JSON keys; WIF is the auth model.
- Deploy must stay gated on CI success for `main` / `master` (except explicit `workflow_dispatch`).
- Cloud Run region (`us-central1`), min instances (`0`), and `ALLOW_DEBUG=false` are set in the Deploy workflow to match [docs/deploy.md](deploy.md).
