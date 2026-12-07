# Where scripts/push_image.ps1 pushes the API image. Apply it first, on its own, so there is somewhere to
# push to: terraform apply -target=google_artifact_registry_repository.images
resource "google_artifact_registry_repository" "images" {
  repository_id = "penguin"
  location      = var.region
  format        = "DOCKER"
  description   = "Images of the penguin API (the FastAPI lab)"

  # Storage costs: keep the 3 newest images, delete older ones
  cleanup_policies {
    id     = "keep-newest-3"
    action = "KEEP"
    most_recent_versions {
      keep_count = 3
    }
  }
  cleanup_policies {
    id     = "delete-the-rest"
    action = "DELETE"
    condition {
      tag_state = "ANY"
    }
  }

  depends_on = [google_project_service.serving]
}
