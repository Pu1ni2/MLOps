# The Airflow admin password. Terraform makes it and stores it in Secret Manager, but never saves it in its
# state: the password is an ephemeral value, sent through a write-only argument. The VM reads it at boot.
# To change it, raise secret_data_wo_version: the next apply stores a new random password.

ephemeral "random_password" "airflow_admin" {
  length  = 24
  special = false
}

resource "google_secret_manager_secret" "airflow_admin" {
  secret_id = "airflow-admin-password"

  replication {
    auto {}
  }

  depends_on = [google_project_service.data]
}

resource "google_secret_manager_secret_version" "airflow_admin" {
  secret                 = google_secret_manager_secret.airflow_admin.id
  secret_data_wo         = ephemeral.random_password.airflow_admin.result
  secret_data_wo_version = 1
}
