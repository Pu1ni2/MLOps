# The Airflow VM: Ubuntu 24.04 with Docker, running the stack in ../../airflow. Terraform only describes it;
# vm/startup.sh (in its metadata) sets it up on every boot, and the instance schedule turns it on and off.

# The API's address, from the serving project's state. Empty until that project is deployed: the DAG then
# skips its runs.
data "terraform_remote_state" "serving" {
  backend = "gcs"

  config = {
    bucket = "${var.serving_project_id}-tfstate"
    prefix = "serving"
  }
}

locals {
  serving_outputs = data.terraform_remote_state.serving.outputs
  api_url         = try(local.serving_outputs.api_url, null) == null ? "" : local.serving_outputs.api_url
}

resource "google_compute_instance" "airflow" {
  name         = "airflow-vm"
  description  = "Runs Airflow, which asks the penguin API for predictions every evening"
  machine_type = var.machine_type
  zone         = var.zone
  tags         = ["airflow"] # the firewall rule in network.tf applies to this tag

  labels = {
    role = "airflow"
  }

  boot_disk {
    initialize_params {
      image = "ubuntu-os-cloud/ubuntu-2404-lts-amd64"
      size  = 20
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.lab.id
    # No access_config block, so no public IP address
  }

  service_account {
    email  = google_service_account.airflow_vm.email
    scopes = ["cloud-platform"] # what it may do is decided by IAM (iam.tf)
  }

  shielded_instance_config {
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  metadata = {
    enable-oslogin = "TRUE" # SSH with your Google login; SSH keys in metadata are ignored
    # The VM publishes its SSH host keys. gcloud compute ssh then checks them by itself on Mac and Linux; on
    # Windows, compare them with the fingerprint plink shows the first time (see the README)
    enable-guest-attributes = "TRUE"
    startup-script          = file("${local.lab_dir}/vm/startup.sh")
    data-bucket             = google_storage_bucket.data.name
    penguin-api-url         = local.api_url
    dag-cron                = var.dag_cron
    admin-password-secret   = google_secret_manager_secret.airflow_admin.secret_id
  }

  resource_policies = [google_compute_resource_policy.daily_window.self_link]

  # Some changes (the machine type) need the VM stopped; Terraform may do that itself
  allow_stopping_for_update = true

  # Everything the first boot needs must exist before the VM starts
  depends_on = [
    google_compute_router_nat.lab,
    google_storage_bucket_object.airflow,
    google_storage_bucket_iam_member.vm_reads_bucket,
    google_secret_manager_secret_version.airflow_admin,
    google_secret_manager_secret_iam_member.vm_reads_admin_password,
    google_project_iam_member.vm_writes_logs,
    google_project_iam_member.compute_agent_runs_schedule,
  ]
}
