terraform {
  required_version = "~> 1.17"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }

  # The state lives in the bucket scripts/bootstrap.ps1 made, gs://<data project>-tfstate. Its name is
  # given once, at init: terraform init -backend-config="bucket=<data project>-tfstate"
  backend "gcs" {
    prefix = "data"
  }
}
