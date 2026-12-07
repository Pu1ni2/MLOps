# Where scripts/push_image.ps1 pushes the API image. Apply it first, on its own, so there is somewhere to
# push to: terraform apply -target=google_artifact_registry_repository.images
resource "google_artifact_registry_repository" "images" {
  repository_id = "penguin"
  location      = var.region
  format        = "DOCKER"
  description   = "Images of the penguin API (the FastAPI lab)"

  # Storage costs: an image that lost its tag (an older push of the same tag) is deleted after 30 days.
  # Tagged images, including the one Cloud Run runs, are never deleted.
  cleanup_policies {
    id     = "delete-untagged-after-30-days"
    action = "DELETE"
    condition {
      tag_state  = "UNTAGGED"
      older_than = "2592000s"
    }
  }

  depends_on = [google_project_service.serving]
}
