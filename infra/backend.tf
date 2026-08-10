# Partial backend config — pass the bucket at init time:
#   tofu init -backend-config="bucket=YOUR_PROJECT_ID-tf-state"
terraform {
  backend "gcs" {
    prefix = "hv-cb-detection"
  }
}
