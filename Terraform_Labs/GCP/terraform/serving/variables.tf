variable "project_id" {
  description = "The serving project: Artifact Registry and the Cloud Run API."
  type        = string
}

variable "data_project_id" {
  description = "The data project. Its state gives the data bucket and the Airflow VM's service account."
  type        = string
}

variable "region" {
  description = "Where the registry and the API run (the same region as the data bucket)."
  type        = string
  default     = "us-east1"
}

variable "image_tag" {
  description = "The penguin-api image tag to run. scripts/push_image.ps1 pushes it; a new tag deploys a new image."
  type        = string
  default     = "v1"
}

variable "max_instances" {
  description = "Most API instances Cloud Run may start. With 0 minimum, an idle API costs nothing."
  type        = number
  default     = 2
}
