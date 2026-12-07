# MLOps Labs

Hands-on MLOps projects covering automated testing, CI/CD, ML workflows, pipeline orchestration, model monitoring, experiment tracking, model serving and infrastructure as code. Each lab has its own folder.

| Lab | Folder | What it covers |
|-----|--------|----------------|
| GitHub Lab 1 | [Github_Labs/Lab1](Github_Labs/Lab1) | Unit testing with pytest and unittest, run by GitHub Actions on every push and pull request |
| GitHub Lab 2 | [Github_Labs/Lab2](Github_Labs/Lab2) | Spam-detection model that GitHub Actions trains, calibrates, checks against a quality gate and publishes as a versioned GitHub Release |
| Airflow Lab 1 | [Airflow_Labs/Lab1](Airflow_Labs/Lab1) | Customer-segmentation pipeline orchestrated with Apache Airflow 3: data checks with retries, parallel training with dynamic task mapping, a quality-gate branch and settings chosen at trigger time |
| Data Monitoring | [Data_Labs/Data_Monitoring](Data_Labs/Data_Monitoring) | Drift monitoring for an income-prediction model with Evidently: a simulated month with injected drift, daily data-quality, drift and prediction checks, performance once the delayed labels arrive, an OK / WARNING / CRITICAL gate with alerts, a dashboard defined in code, and drift thresholds calibrated on thousands of simulated days |
| MLflow | [Experiment_Tracking_Labs/MLflow](Experiment_Tracking_Labs/MLflow) | Wine-quality models tracked on a self-hosted MLflow server: datasets with fingerprints, baselines with evaluation charts, Optuna tuning with nested runs, a champion/challenger registry gate with aliases and rollback, a verified REST API and batch scoring, and a study that reproduces the original lab's score and shows how duplicates inflated it |
| FastAPI | [API_Labs/FastAPI](API_Labs/FastAPI) | Penguin-species prediction API with FastAPI: strict input checks with errors that name each wrong field, a checksum-verified model loaded once at start-up, micro-batching that a Locust load study measures at 11× the original's requests per second, request IDs, JSON logs and Prometheus metrics |
| Terraform on GCP | [Terraform_Labs/GCP](Terraform_Labs/GCP) | Daily penguin predictions on Google Cloud, built entirely with Terraform across two projects: a private Airflow VM (no public IP, reached through IAP) that an instance schedule wakes for the 18:00 run, the FastAPI model on private Cloud Run reading its model from a mounted bucket, one least-privilege service account per job with an IAM condition, a password kept out of Terraform's state, remote state, and a budget |

## Repository layout

- Each lab has its own folder, grouped by topic (`Github_Labs/`, `Airflow_Labs/`, `Data_Labs/`, `Experiment_Tracking_Labs/`, `API_Labs/`, `Terraform_Labs/`).
- All GitHub Actions workflows are in [.github/workflows](.github/workflows), because GitHub only runs workflows from there. Each workflow runs inside its own lab's folder and only starts when that lab's files change.
- Airflow, Data, Experiment Tracking and API labs run locally in Docker. Each one has its own `docker-compose.yaml` and a README with setup and run steps.
- The Terraform lab runs on Google Cloud: its README covers the account, the two projects, the deployment and the teardown.
