# The serving project reads data_bucket and airflow_vm_sa_email from this project's state.
output "data_bucket" {
  description = "The data bucket's name."
  value       = google_storage_bucket.data.name
}

output "airflow_vm_sa_email" {
  description = "The VM's service account; the serving project lets it call the API."
  value       = google_service_account.airflow_vm.email
}

output "api_url_in_vm_metadata" {
  description = "The API URL the DAG uses (empty until the serving project is deployed)."
  value       = google_compute_instance.airflow.metadata["penguin-api-url"]
}

# Ready-made commands
output "ssh" {
  description = "SSH into the VM through IAP, with your Google login."
  value       = "gcloud compute ssh ${google_compute_instance.airflow.name} --zone ${var.zone} --project ${var.project_id} --tunnel-through-iap"
}

output "airflow_ui_tunnel" {
  description = "Open the Airflow UI at http://localhost:8080 through an IAP tunnel (leave it running)."
  value       = "gcloud compute start-iap-tunnel ${google_compute_instance.airflow.name} 8080 --local-host-port=localhost:8080 --zone ${var.zone} --project ${var.project_id}"
}

output "airflow_admin_password" {
  description = "Show the Airflow admin password (user: admin)."
  value       = "gcloud secrets versions access latest --secret ${google_secret_manager_secret.airflow_admin.secret_id} --project ${var.project_id}"
}
