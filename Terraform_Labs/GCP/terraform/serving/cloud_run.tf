# The FastAPI lab's penguin API on Cloud Run. It serves the model in the data bucket, not the copy baked into
# the image: the bucket is mounted read-only and MODEL_DIR points at its models/ folder. A new model is
# uploaded to the bucket (scripts/push_image.ps1); the API picks it up when a new instance starts.

locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/penguin-api:${var.image_tag}"
}

resource "google_cloud_run_v2_service" "api" {
  name        = "penguin-api"
  location    = var.region
  description = "Penguin species API (the FastAPI lab). Private: callers need run.invoker and an ID token"

  # Reachable over HTTPS, but IAM refuses every call without an allowed identity (iam.tf)
  ingress = "INGRESS_TRAFFIC_ALL"
  # Lets terraform destroy remove it
  deletion_protection = false

  template {
    service_account       = google_service_account.api.email
    execution_environment = "EXECUTION_ENVIRONMENT_GEN2" # mounts the bucket with Cloud Storage FUSE
    timeout               = "60s"

    scaling {
      min_instance_count = 0 # no calls, no instances, no cost
      max_instance_count = var.max_instances
    }

    volumes {
      name = "data-bucket"
      gcs {
        bucket    = local.data_bucket
        read_only = true
      }
    }

    containers {
      image = local.image

      ports {
        container_port = 8000 # the FastAPI lab's uvicorn port
      }

      env {
        name  = "MODEL_DIR"
        value = "/mnt/data/models"
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle          = true # CPU is billed only while a request is being answered
        startup_cpu_boost = true # faster cold starts (loading the model)
      }

      volume_mounts {
        name       = "data-bucket"
        mount_path = "/mnt/data"
      }

      # No traffic until the model is loaded and checked against its model card (the FastAPI lab's /ready)
      startup_probe {
        http_get {
          path = "/ready"
        }
        period_seconds    = 3
        timeout_seconds   = 2
        failure_threshold = 20
      }

      # Restart an instance whose process stops answering
      liveness_probe {
        http_get {
          path = "/health"
        }
        period_seconds  = 30
        timeout_seconds = 3
      }
    }
  }

  depends_on = [
    google_project_service.serving,
    google_storage_bucket_iam_member.api_reads_data_bucket,
  ]
}
