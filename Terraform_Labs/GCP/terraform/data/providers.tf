provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone

  # Send every API call's quota and billing to this project. Some APIs (Billing Budgets) refuse calls
  # made with a personal Google login unless a project is named this way.
  billing_project       = var.project_id
  user_project_override = true

  # Added to everything that takes labels, so the lab's resources are easy to find and to tell apart
  default_labels = {
    lab        = "lab6"
    managed-by = "terraform"
  }
}
