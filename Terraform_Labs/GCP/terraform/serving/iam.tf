# The API's own identity, with one permission: reading the data bucket, which is in the other project
resource "google_service_account" "api" {
  account_id   = "penguin-api-sa"
  display_name = "Penguin API (Cloud Run)"
  description  = "Runs the penguin API on Cloud Run. Reads the model from the data bucket, nothing else"

  depends_on = [google_project_service.serving]
}

resource "google_storage_bucket_iam_member" "api_reads_data_bucket" {
  bucket = local.data_bucket
  role   = "roles/storage.objectViewer"
  member = google_service_account.api.member
}

# The API is private: no allUsers. Only the Airflow VM's service account may call it, plus project owners
# (you), whose role already includes calling Cloud Run services.
resource "google_cloud_run_v2_service_iam_member" "airflow_calls_api" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${local.airflow_vm_sa_email}"
}
