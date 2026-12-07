variable "project_id" {
  description = "The data project: network, VM with Airflow, data bucket and admin password."
  type        = string
}

variable "serving_project_id" {
  description = "The serving project (Cloud Run). Its state gives the API's URL, and the budget covers it too."
  type        = string
}

variable "billing_account" {
  description = "The billing account the budget watches, like XXXXXX-XXXXXX-XXXXXX (gcloud billing accounts list)."
  type        = string
  sensitive   = true # private, so kept out of plan output
}

variable "region" {
  description = "Where everything runs."
  type        = string
  default     = "us-east1"
}

variable "zone" {
  description = "The VM's zone, inside var.region."
  type        = string
  default     = "us-east1-b"

  validation {
    condition     = startswith(var.zone, "${var.region}-")
    error_message = "The zone must be in var.region, for example us-east1-b for us-east1."
  }
}

variable "machine_type" {
  description = "The VM's size. e2-medium (2 vCPUs, 4 GB) fits Airflow and PostgreSQL."
  type        = string
  default     = "e2-medium"
}

variable "time_zone" {
  description = "The time zone for the VM's on/off schedule (the DAG's schedule uses the same one)."
  type        = string
  default     = "America/New_York"
}

variable "vm_start_cron" {
  description = "When the instance schedule turns the VM on (cron, in var.time_zone): 30 minutes before the DAG."
  type        = string
  default     = "30 17 * * *"
}

variable "vm_stop_cron" {
  description = "When the instance schedule turns the VM off (cron, in var.time_zone): an hour after the DAG."
  type        = string
  default     = "0 19 * * *"
}

variable "dag_cron" {
  description = "When the penguin_daily DAG runs (cron, New York time). It must fall inside the VM's on window."
  type        = string
  default     = "0 18 * * *"
}

variable "budget_usd" {
  description = "Monthly budget for both projects, in US dollars. Emails at 50% and 100%, and when a 100% overrun is forecast."
  type        = number
  default     = 10
}
