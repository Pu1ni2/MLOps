# Who may do what in the data project. No key files anywhere: the VM proves who it is through the metadata
# server, and you use your own Google login.

# The VM's own identity, with only what it needs
resource "google_service_account" "airflow_vm" {
  account_id   = "airflow-vm-sa"
  display_name = "Airflow VM"
  description  = "Runs the Airflow VM: reads the data bucket, writes predictions/, reads the admin password, calls the API"

  depends_on = [google_project_service.data]
}

# Read the whole bucket: the Airflow files, the requests (and the model, though only Cloud Run uses it)
resource "google_storage_bucket_iam_member" "vm_reads_bucket" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.airflow_vm.member
}

# Write, but only under predictions/ (an IAM condition): a broken DAG can't overwrite the model or the requests
resource "google_storage_bucket_iam_member" "vm_writes_predictions" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectUser"
  member = google_service_account.airflow_vm.member

  condition {
    title       = "predictions-only"
    description = "Only objects under predictions/"
    expression  = "resource.name.startsWith(\"projects/_/buckets/${google_storage_bucket.data.name}/objects/predictions/\")"
  }
}

# Read the admin password (this one secret only)
resource "google_secret_manager_secret_iam_member" "vm_reads_admin_password" {
  secret_id = google_secret_manager_secret.airflow_admin.id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.airflow_vm.member
}

# Send the startup script's log to Cloud Logging
resource "google_project_iam_member" "vm_writes_logs" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = google_service_account.airflow_vm.member
}

# Instance schedules start and stop VMs as Google's Compute Engine service agent, which needs permission to
data "google_project" "data" {
  project_id = var.project_id
}

resource "google_project_iam_member" "compute_agent_runs_schedule" {
  project = var.project_id
  role    = "roles/compute.instanceAdmin.v1"
  member  = "serviceAccount:service-${data.google_project.data.number}@compute-system.iam.gserviceaccount.com"

  depends_on = [google_project_service.data]
}
