# The data project reads api_url from this project's state and puts it in the VM's metadata.
output "api_url" {
  description = "The API's URL. Private: calls need an ID token from an allowed identity."
  value       = google_cloud_run_v2_service.api.uri
}

output "image" {
  description = "The image the API runs."
  value       = local.image
}

output "api_service_account" {
  description = "The identity the API runs as."
  value       = google_service_account.api.email
}

output "try_it" {
  description = "Ask the API for a prediction with your own login (you are a project owner)."
  value       = "curl.exe -s -H \"Authorization: Bearer $(gcloud auth print-identity-token)\" ${google_cloud_run_v2_service.api.uri}/v1/model"
}
