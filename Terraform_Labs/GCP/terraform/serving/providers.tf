provider "google" {
  project = var.project_id
  region  = var.region

  # Send every API call's quota and billing to this project (the data project does the same with its own)
  billing_project       = var.project_id
  user_project_override = true

  default_labels = {
    lab        = "lab6"
    managed-by = "terraform"
  }
}
