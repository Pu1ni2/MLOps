terraform {
  required_version = "~> 1.17"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  # The state lives in gs://<serving project>-tfstate (made by scripts/bootstrap.ps1). Its name is given
  # once, at init: terraform init -backend-config="bucket=<serving project>-tfstate"
  backend "gcs" {
    prefix = "serving"
  }
}
