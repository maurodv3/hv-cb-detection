resource "google_service_account" "runtime" {
  account_id   = "hv-cb-runtime"
  display_name = "HV Cloud Run runtime"
  description  = "Identity used by the Cloud Run service"

  depends_on = [google_project_service.required]
}

resource "google_service_account" "deploy" {
  account_id   = "hv-cb-deploy"
  display_name = "HV GitHub Actions deploy"
  description  = "Pushes images and deploys Cloud Run from GitHub Actions"

  depends_on = [google_project_service.required]
}

resource "google_project_iam_member" "deploy_artifact_registry_writer" {
  project = var.project_id
  role    = "roles/artifactregistry.writer"
  member  = "serviceAccount:${google_service_account.deploy.email}"
}

resource "google_project_iam_member" "deploy_run_developer" {
  project = var.project_id
  role    = "roles/run.developer"
  member  = "serviceAccount:${google_service_account.deploy.email}"
}

resource "google_service_account_iam_member" "deploy_act_as_runtime" {
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deploy.email}"
}
