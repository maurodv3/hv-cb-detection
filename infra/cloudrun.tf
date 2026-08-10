resource "google_cloud_run_v2_service" "app" {
  name                = var.service_name
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.runtime.email

    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }

    containers {
      # Public hello image so the first tofu apply succeeds before CI pushes.
      # GitHub Actions replaces this via gcloud run deploy; see lifecycle.
      image = local.bootstrap_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle = true
      }

      env {
        name  = "ALLOW_DEBUG"
        value = "false"
      }
    }
  }

  lifecycle {
    # CI owns image, port (8000), and probes after the first deploy.
    ignore_changes = [
      client,
      client_version,
      template[0].containers,
    ]
  }

  depends_on = [
    google_project_service.required,
    google_artifact_registry_repository.app,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  project  = google_cloud_run_v2_service.app.project
  location = google_cloud_run_v2_service.app.location
  name     = google_cloud_run_v2_service.app.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
