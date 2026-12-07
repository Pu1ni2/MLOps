# What this project needs from the data project, read from the data project's state (its outputs.tf)
data "terraform_remote_state" "data" {
  backend = "gcs"

  config = {
    bucket = "${var.data_project_id}-tfstate"
    prefix = "data"
  }
}

locals {
  data_bucket         = data.terraform_remote_state.data.outputs.data_bucket
  airflow_vm_sa_email = data.terraform_remote_state.data.outputs.airflow_vm_sa_email
}
