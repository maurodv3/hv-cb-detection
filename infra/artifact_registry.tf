resource "google_artifact_registry_repository" "app" {
  location      = var.region
  repository_id = var.artifact_repo_id
  description   = "Docker images for HV checkbox detection"
  format        = "DOCKER"

  depends_on = [google_project_service.required]
}

locals {
  image_base = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.app.repository_id}/${var.image_name}"
  # Bootstrap image so the first tofu apply can create Cloud Run before CI pushes.
  # CI owns subsequent image tags via lifecycle ignore_changes.
  bootstrap_image = "us-docker.pkg.dev/cloudrun/container/hello"
}
