# The APIs this project needs, switched on by Terraform (scripts/bootstrap.ps1 switched on the three
# Terraform needs to start, plus Compute Engine so it could remove the default network).
locals {
  data_apis = [
    "compute.googleapis.com",        # the VM, the network, Cloud NAT and the instance schedule
    "iam.googleapis.com",            # the VM's service account
    "iap.googleapis.com",            # SSH and the Airflow UI through IAP tunnels
    "oslogin.googleapis.com",        # SSH with your Google login instead of SSH keys in metadata
    "secretmanager.googleapis.com",  # the Airflow admin password
    "logging.googleapis.com",        # the VM's startup script log
    "billingbudgets.googleapis.com", # the budget
  ]
}

resource "google_project_service" "data" {
  for_each = toset(local.data_apis)

  project = var.project_id
  service = each.value

  # Left on by terraform destroy: they cost nothing, and switching Compute Engine off and on is slow
  disable_on_destroy = false
}
