locals {
  serving_apis = [
    "run.googleapis.com",              # Cloud Run
    "artifactregistry.googleapis.com", # the image registry
    "iam.googleapis.com",              # the API's service account
  ]
}

resource "google_project_service" "serving" {
  for_each = toset(local.serving_apis)

  project = var.project_id
  service = each.value

  # Left on by terraform destroy: they cost nothing
  disable_on_destroy = false
}
