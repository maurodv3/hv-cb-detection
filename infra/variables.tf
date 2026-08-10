variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "region" {
  description = "GCP region (use a Cloud Run free-tier region)"
  type        = string
  default     = "us-central1"
}

variable "github_repo" {
  description = "GitHub repository in owner/name form allowed to deploy via WIF"
  type        = string
  default     = "maurodv3/hv-cb-detection"
}

variable "service_name" {
  description = "Cloud Run service name"
  type        = string
  default     = "hv-cb-detection"
}

variable "artifact_repo_id" {
  description = "Artifact Registry repository ID"
  type        = string
  default     = "hv-cb-detection"
}

variable "image_name" {
  description = "Container image name within the Artifact Registry repo"
  type        = string
  default     = "hv"
}
