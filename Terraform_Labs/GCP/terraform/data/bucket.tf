# The data bucket, laid out by folder:
#   airflow/       docker-compose.yaml and the DAG; the VM copies them every 15 minutes (vm/startup.sh)
#   requests/      penguins waiting for a prediction (the samples in ../../requests)
#   models/        the model Cloud Run serves, uploaded by scripts/push_image.ps1
#   predictions/   one file per day, written by the DAG (the only folder the VM may write to: iam.tf)

resource "google_storage_bucket" "data" {
  name                        = "${var.project_id}-data"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # A lab: terraform destroy removes the bucket even with predictions and the model still in it
  force_destroy = true

  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["predictions/"]
    }
    action {
      type = "Delete"
    }
  }
}

locals {
  lab_dir       = "${path.module}/../.."
  airflow_files = setunion(fileset("${local.lab_dir}/airflow", "*.yaml"), fileset("${local.lab_dir}/airflow", "dags/*.py"))
  request_files = fileset("${local.lab_dir}/requests", "*.json")
}

# Terraform delivers Airflow: change a file here, run terraform apply, and the VM picks it up
resource "google_storage_bucket_object" "airflow" {
  for_each = local.airflow_files

  bucket = google_storage_bucket.data.name
  name   = "airflow/${each.value}"
  source = "${local.lab_dir}/airflow/${each.value}"
}

resource "google_storage_bucket_object" "requests" {
  for_each = local.request_files

  bucket       = google_storage_bucket.data.name
  name         = "requests/${each.value}"
  source       = "${local.lab_dir}/requests/${each.value}"
  content_type = "application/json"
}
