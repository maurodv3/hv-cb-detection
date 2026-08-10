output "service_url" {
  description = "HTTPS URL of the Cloud Run service"
  value       = google_cloud_run_v2_service.app.uri
}

output "artifact_registry" {
  description = "Artifact Registry Docker repository path"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.app.repository_id}"
}

output "image_base" {
  description = "Base image reference without tag (append :sha or :latest)"
  value       = local.image_base
}

output "workload_identity_provider" {
  description = "Full WIF provider resource name for GitHub Actions GCP_WORKLOAD_IDENTITY_PROVIDER"
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "deploy_service_account" {
  description = "Deploy service account email for GitHub Actions GCP_SERVICE_ACCOUNT"
  value       = google_service_account.deploy.email
}

output "runtime_service_account" {
  description = "Cloud Run runtime service account email"
  value       = google_service_account.runtime.email
}
