# Terraform on GCP Lab: Daily Penguin Predictions, All in Terraform

Terraform builds a small machine-learning system that runs itself, spread over two Google Cloud projects. Every evening a private VM wakes up and Airflow takes the penguin measurements waiting in a bucket. It asks the penguin model from the [FastAPI lab](../../API_Labs/FastAPI) for their species; the model runs privately on Cloud Run. Airflow saves the answers, and the VM goes back to sleep. Everything is code:
- the network and the VM;
- Airflow and its schedule;
- the API and the model it reads;
- every permission, the admin password and the budget.

![The whole lab: Terraform builds a data project, where a private VM runs Airflow, and a serving project, where Cloud Run serves the model](diagrams/01_architecture.png)

**Nothing is open to the internet.**
- The VM has no public IP address. SSH and the Airflow UI go through Google's Identity-Aware Proxy, which checks your Google login first.
- The API is private: a call without an ID token from an allowed identity gets `403 Forbidden`.

**No keys anywhere.**
- No service-account key files: the VM proves who it is through Google's metadata server, and you use your own login.
- The Airflow admin password is made by Terraform and kept in Secret Manager. It is never saved in Terraform's state.

**Each identity can do one job.**
- The VM can read the data bucket but write only under `predictions/`: an IAM condition blocks every other folder.
- The API's identity can read the bucket and nothing else.

**It runs on its own, and costs little.**
- The VM switches itself on at 17:30 and off at 19:00, New York time (an instance schedule). Airflow runs the job at 18:00.
- The API scales to zero when nobody calls it.
- A budget emails you at 50% and 100% of $10.

**Terraform delivers the software too.**
- Edit the DAG and run `terraform apply`: the file goes to the bucket, and the VM picks it up within 15 minutes.
- The model sits in the bucket, and Cloud Run mounts it read-only.

## How it works

```
                                  you: gcloud login (no key files)
            terraform apply | SSH and the Airflow UI through IAP | API calls with your ID token
                                               |
   +------------------- data project ----------+------------+   +-------- serving project ---------+
   |  lab-vpc: no public IPs                                |   |                                  |
   |    firewall: only Google's IAP range, ports 22 + 8080  |   |  Artifact Registry               |
   |    Cloud NAT: outbound only (packages, Docker Hub)     |   |    penguin-api:v1 (FastAPI lab)  |
   |                                                        |   |                                  |
   |    airflow-vm (e2-medium, Ubuntu 24.04)                |   |  Cloud Run: penguin-api, private |
   |      runs as airflow-vm-sa                             |   |    runs as penguin-api-sa        |
   |      docker compose: Airflow 3.3.2 + PostgreSQL 16 ----+---+--> POST /v1/predict/batch        |
   |      DAG penguin_daily, 18:00 New York   (ID token)    |   |    model: mounted from the       |
   |                                                        |   |    data bucket (read-only)       |
   |  data bucket  <----------------------------------------+---+----                              |
   |    airflow/  requests/  models/  predictions/          |   |                                  |
   |  Secret Manager: airflow-admin-password                |   |                                  |
   |  instance schedule: VM on 17:30, off 19:00             |   |                                  |
   |  budget: $10 a month for both projects                 |   |                                  |
   +--------------------------------------------------------+   +----------------------------------+
     Terraform state: gs://<data project>-tfstate              gs://<serving project>-tfstate
```

**Every evening, step by step:**

![One evening: the schedule starts the VM at 17:30, the DAG runs at 18:00, the schedule stops the VM at 19:00](diagrams/03_daily_timeline.png)

| Time (New York) | What happens |
|-----------------|--------------|
| 17:30 | The instance schedule starts the VM. Its startup script ([vm/startup.sh](vm/startup.sh)) copies the Airflow files from the bucket, writes the admin password from Secret Manager to a file, and starts Airflow with Docker Compose |
| 18:00 | Airflow runs `penguin_daily`: **read_requests** reads every file under `requests/`, **predict** sends all the penguins to the API in one call (with an ID token from the VM's metadata server), **write_predictions** saves `predictions/<date>.json` |
| 19:00 | The schedule stops the VM. A stopped VM costs only its disk |

A systemd timer also runs the startup script every 15 minutes. A new DAG in the bucket, or a new API URL or schedule in the VM's metadata, reaches the VM without a restart.

**Who may do what:**

| Identity | May | May not |
|----------|-----|---------|
| `airflow-vm-sa` (the VM) | read the data bucket; write and delete under `predictions/` only; read the admin password; call the API; write logs | write `models/`, `requests/` or `airflow/`; anything not listed here |
| `penguin-api-sa` (Cloud Run) | read the data bucket | write anything |
| You (project owner) | everything, including SSH and the UI through IAP, and calling the API with your ID token | |
| Anyone else on the internet | nothing | reach the VM (no public IP); call the API (`403`) |

**How traffic gets in and out.**
- In: only through IAP, which checks your Google login, and only on ports 22 and 8080.
- Out: through Cloud NAT, which never accepts a connection from outside.
- Google's APIs are reached over Google's own network (Private Google Access).

![Traffic in goes through IAP and the firewall; traffic out goes through Cloud NAT, and to Google APIs through Private Google Access](diagrams/02_network.png)

**Two Terraform configurations, one per project, each with its own state** (in [terraform/](terraform)):
- `terraform/data` builds the network, VM, bucket, secret, schedule and budget.
- `terraform/serving` builds the registry and the API.

They read each other's outputs from their state files:
- `serving` takes the bucket's name and the VM's service account from `data`;
- `data` takes the API's URL from `serving`.

## Results

Everything below ran on 6 December 2026. The outputs are in [What a successful run looks like](#what-a-successful-run-looks-like), and screenshots are at its end.

**The daily job works end to end.** The DAG read 7 penguins from 2 request files and called the private API, which answered with the model in the bucket (version `79f508fc618a`). The DAG saved the answers. All 7 species match the dataset's true labels:

| Island | Bill (mm) | Flipper (mm) | Mass (g) | Sex | Predicted | Chance |
|--------|-----------|--------------|----------|-----|-----------|--------|
| Torgersen | 39.2 × 19.6 | 195 | 4675 | male | Adelie | 1.00 |
| Dream | 36.5 × 18.0 | 182 | 3150 | female | Adelie | 0.99 |
| Dream | 46.1 × 18.2 | 178 | 3250 | female | Chinstrap | 0.91 |
| Torgersen | 34.1 × 18.1 | 193 | 3475 | (not recorded) | Adelie | 1.00, with a warning that sex was unknown |
| Biscoe | 45.4 × 14.6 | 211 | 4800 | female | Gentoo | 1.00 |
| Biscoe | 48.7 × 15.7 | 208 | 5350 | male | Gentoo | 1.00 |
| Dream | 53.5 × 19.9 | 205 | 4500 | male | Chinstrap | 0.97 |

**It ran unattended.** For a test, the schedule was moved to the next hour (VM on 20:15, DAG 20:40, VM off 21:00, New York time), and the VM was stopped by hand. Then nobody touched anything:
- Google's Compute Engine service agent started the VM at 20:19, and the VM set itself up from its metadata.
- At 20:40 Airflow's scheduler ran `penguin_daily` as a `scheduled` run. It saved the same 7 predictions in 29 seconds.
- The schedule stopped the VM at 21:00.

One `terraform apply` then put the daily times back.

**The security checks hold:**

| Check | Result |
|-------|--------|
| Call the API with no token | `403 Forbidden` |
| Call the API with a made-up token | `401 Unauthorized` |
| Call the API with your own ID token | `200`, with predictions |
| The VM writes to `models/`, `requests/`; deletes a request file | denied |
| The VM writes to and deletes from `predictions/` | allowed |
| Log in to Airflow with a wrong password; with the one in Secret Manager | `401`; logged in |
| The VM's public IP address | none (outbound traffic leaves through Cloud NAT) |
| `terraform plan` after each apply, in both projects | `No changes` |

**What it costs.** These are list prices in us-east1, about $0.30 a day while the lab is deployed. Education credits cover it, and the budget emails you long before $10.

| Item | About |
|------|-------|
| The VM, 1.5 hours a day (e2-medium) | $0.05 a day |
| Its 20 GB disk, all day | $0.07 a day |
| Cloud NAT's IP address and gateway | $0.15 a day |
| Cloud Run (scales to zero), Artifact Registry, Cloud Storage, Secret Manager | within the free tiers |

After `scripts/teardown.ps1` nothing is left running.

## Requirements

**On your computer:**

| Tool | Version tested | Notes |
|------|----------------|-------|
| [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) (`gcloud`) | 592.0.0 | Logs you in, and runs the scripts' Google Cloud commands |
| [Terraform](https://developer.hashicorp.com/terraform/install) | 1.17.2 | `terraform/*/versions.tf` asks for `~> 1.17` |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Docker 29.4.0, Compose v5.1.2 | Builds the API image and runs the DAG tests. Must be running |
| Windows PowerShell | 5.1 | Runs the scripts in [scripts/](scripts). The commands below are for PowerShell |
| [Git](https://git-scm.com/downloads) | 2.50 | To download the repository |

**In Google Cloud:**
- A Google account with a billing account. An education credit coupon works.
- One project you create yourself, the data project. The bootstrap script creates the second one, the serving project.

**Downloaded and installed automatically:**

| Component | Version |
|-----------|---------|
| Terraform providers | hashicorp/google 8.12.0, hashicorp/random 3.9.1 (locked in `.terraform.lock.hcl`) |
| On the VM | Ubuntu 24.04 LTS, Docker and Docker Compose from Ubuntu's packages |
| Airflow stack | `apache/airflow:3.3.2-python3.12`, `postgres:16` |
| The API image | built from [API_Labs/FastAPI](../../API_Labs/FastAPI): Python 3.14, FastAPI 0.165, scikit-learn 1.9.1 |

## Setup (first time only)

1. **Install the tools** (PowerShell; skip any you already have), then close and reopen the terminal so the new commands are found:

   ```powershell
   winget install Google.CloudSDK
   winget install Hashicorp.Terraform
   winget install Docker.DockerDesktop
   winget install Git.Git
   ```

2. **Download the repository** and open the lab folder:

   ```powershell
   git clone https://github.com/Pu1ni2/MLOps.git
   cd MLOps/Terraform_Labs/GCP
   ```

3. **Make a gcloud profile for the lab and log in.**
   - The profile keeps the lab's commands apart from any other project you use.
   - The second login lets Terraform act as you. It saves a login token on your computer, not a key file.

   ```powershell
   gcloud config configurations create lab6
   gcloud config set account YOUR-EMAIL
   gcloud auth login
   gcloud auth application-default login
   ```

4. **Create the data project.** Project IDs are global, so pick your own, like `lab6-` followed by 6 digits:

   ```powershell
   gcloud projects create lab6-123456 --name="Lab6"
   ```

5. **Run the bootstrap** with your two project IDs; the serving project's ID is new. It takes 3 to 6 minutes, and is safe to run again:

   ```powershell
   .\scripts\bootstrap.ps1 -DataProject lab6-123456 -ServingProject lab6-serving-123456
   ```

   It creates the serving project and links both projects to your billing account. Then it switches on the APIs Terraform needs to start, plus Compute Engine. Compute Engine comes with an open `default` network, which the script deletes. Last, it makes a private, versioned state bucket in each project.

   If PowerShell refuses to run scripts, allow it for this terminal: `Set-ExecutionPolicy -Scope Process Bypass`.

6. **Fill in your settings.** Copy the examples and put in your project IDs. For the data project, also add your billing account ID, which `gcloud billing accounts list` shows. Git ignores these files.

   ```powershell
   Copy-Item terraform\data\terraform.tfvars.example terraform\data\terraform.tfvars
   Copy-Item terraform\serving\terraform.tfvars.example terraform\serving\terraform.tfvars
   notepad terraform\data\terraform.tfvars
   notepad terraform\serving\terraform.tfvars
   ```

## Run the lab

Run these from `Terraform_Labs/GCP`, in this order. Every `apply` shows its plan and waits for you to type `yes`.

```powershell
$data = 'lab6-123456'; $serving = 'lab6-serving-123456'   # your two project IDs

# 1. The data project: network, VM with Airflow, bucket, password, schedule, budget (about 2 minutes)
terraform -chdir=terraform/data init -backend-config="bucket=$data-tfstate"
terraform -chdir=terraform/data apply

# 2. The serving project: the registry first, so the image has somewhere to go
terraform -chdir=terraform/serving init -backend-config="bucket=$serving-tfstate"
terraform -chdir=terraform/serving apply -target="google_artifact_registry_repository.images"

# 3. Build the API image, push it, and put its model in the data bucket (a few minutes)
.\scripts\push_image.ps1 -ServingProject $serving -DataProject $data

# 4. The rest of the serving project: the API on Cloud Run and its permissions (about 1 minute)
terraform -chdir=terraform/serving apply

# 5. Connect them: the API's URL goes into the VM's metadata (the VM picks it up within 15 minutes)
terraform -chdir=terraform/data apply
```

Why this order:
- `serving` reads the data project's state, so `data` comes first.
- The API needs its image (step 3) and the model in the bucket (also step 3).
- The VM needs the API's URL, which exists only after step 4.

Until step 5, the DAG skips its runs.

**Then look around:**

| What | Command |
|------|---------|
| SSH into the VM (through IAP, with your login) | `gcloud compute ssh airflow-vm --zone us-east1-b --project $data --tunnel-through-iap` |
| Open the Airflow UI at http://localhost:8080 (leave this running) | `gcloud compute start-iap-tunnel airflow-vm 8080 --local-host-port=localhost:8080 --zone us-east1-b --project $data` |
| The UI's password (user `admin`) | `gcloud secrets versions access latest --secret airflow-admin-password --project $data` |
| Run the DAG now, without waiting for 18:00 | in the UI: **penguin_daily**, then **Trigger**; or on the VM: `sudo docker exec penguin-airflow-airflow-1 airflow dags trigger penguin_daily` |
| Today's predictions (New York date) | `gcloud storage cat gs://$data-data/predictions/2026-12-06.json` |
| What the VM did at boot (its startup script's log) | `gcloud logging read 'logName:google_metadata_script_runner' --project $data --limit 10 --format="value(jsonPayload.message)"` |
| Call the API yourself | see below |

```powershell
$url = terraform -chdir=terraform/serving output -raw api_url
curl.exe -s -o NUL -w "%{http_code}`n" "$url/health"                    # 403: no token
$token = gcloud auth print-identity-token
curl.exe -s -H "Authorization: Bearer $token" "$url/v1/model"            # the model card
curl.exe -s -H "Authorization: Bearer $token" -H "Content-Type: application/json" `
  --data "@requests/field-notes-02.json" "$url/v1/predict/batch"         # 3 predictions
```

**Try a change.** Everything is code, so a change is an edit plus `terraform apply`:
- **New penguins:** add a file to [requests/](requests).
- **A new DAG:** edit [airflow/dags/penguin_daily.py](airflow/dags/penguin_daily.py). Within 15 minutes, the VM copies it and Airflow reloads it.
- **A different budget:** set `budget_usd` in `terraform.tfvars`.
- **A different time:** set `vm_start_cron`, `dag_cron` and `vm_stop_cron`. The DAG must run while the VM is on.

## What a successful run looks like

Real output from this lab. The project IDs are replaced with the placeholders used above, and the API's address is shortened.

**Bootstrap** (first run; a second run reports every step as already done):

```
[6/8] Switching on Compute Engine in the data project
    Switching on compute.googleapis.com (about a minute)...
    lab6-123456 : Compute Engine is on

[7/8] Removing the open default network
    Deleted the firewall rules default-allow-icmp, default-allow-internal, default-allow-rdp, default-allow-ssh
    Deleting the default network (about a minute)...
    Deleted the default network

Done. Terraform can take over from here.
  Billing account : Billing Account for Education
  Data project    : lab6-123456  (state: gs://lab6-123456-tfstate)
  Serving project : lab6-serving-123456  (state: gs://lab6-serving-123456-tfstate)
```

**Step 1, the data project.** The plan hides the billing account and the password:

```
  + billing_account = (sensitive value)
  + secret_data_wo         = (write-only attribute)
Plan: 28 to add, 0 to change, 0 to destroy.
...
google_compute_instance.airflow: Creation complete after 28s
Apply complete! Resources: 28 added, 0 changed, 0 destroyed.
```

The VM sets itself up in about 2 minutes. This is the startup script's log, from the VM's serial console:

```
penguin-startup: installing Docker and Docker Compose
penguin-startup: project lab6-123456, bucket lab6-123456-data, schedule '0 18 * * *', API not deployed yet
penguin-startup: Airflow is up: the UI listens on port 8080, reachable only through an IAP tunnel
```

Checks run over SSH on the VM:

```
== identity the metadata server gives the VM
airflow-vm-sa@lab6-123456.iam.gserviceaccount.com
== outbound address (through Cloud NAT)
35.243.x.x
== containers
SERVICE    IMAGE                             STATUS
airflow    apache/airflow:3.3.2-python3.12   Up About a minute (healthy)
postgres   postgres:16                       Up About a minute (healthy)
== sync timer
NEXT                        LEFT  UNIT               ACTIVATES
Mon 2026-12-07 01:01:45 UTC 10min penguin-sync.timer penguin-sync.service
== files made on the VM (names and owners only)
-rw------- root root fernet_key
-rw------- root root jwt_secret
drwx------ 50000 root secrets
-rw------- 50000 root passwords.json

write  models/permission-check.txt     : DENIED
write  requests/permission-check.txt   : DENIED
write  predictions/permission-check.txt: allowed
read   requests/field-notes-01.json    : allowed
delete predictions/permission-check.txt: allowed
delete requests/field-notes-01.json    : DENIED
```

The Airflow UI through the IAP tunnel, logging in with the password from Secret Manager:

```
UI page through the tunnel -> HTTP 200
wrong password -> HTTP 401
password from Secret Manager -> token received
DAG: penguin_daily | paused: False | schedule: 0 18 * * * | next run after: 2026-12-07T23:00:00Z
```

**Steps 2 to 4, the serving project:**

```
[3/5] Copying the trained model out of the image into models/
    Model version 79f508fc618a, trained 2026-12-07T00:57:59+00:00
[4/5] Pushing the image to Artifact Registry
    v1: digest: sha256:0626ab17fc8d... size: 856
[5/5] Uploading the model to gs://lab6-123456-data/models/
...
google_cloud_run_v2_service.api: Creation complete after 41s
Apply complete! Resources: 4 added, 0 changed, 0 destroyed.
api_url = "https://penguin-api-abc123xyz-ue.a.run.app"
```

The API is private, and serves the model from the bucket:

```
== no token:          GET /health -> HTTP 403
== made-up token:     GET /health -> HTTP 401
== your ID token:     GET /ready  -> {"status":"ready","model_version":"79f508fc618a"}
== your ID token:     POST /v1/predict/batch with requests/field-notes-02.json:
    Gentoo {'Adelie': 0.0, 'Chinstrap': 0.0, 'Gentoo': 1.0} []
    Gentoo {'Adelie': 0.003, 'Chinstrap': 0.0, 'Gentoo': 0.997} []
    Chinstrap {'Adelie': 0.027, 'Chinstrap': 0.973, 'Gentoo': 0.0} []
```

Cloud Run's log shows where the model came from: the bucket, mounted at `/mnt/data`, not the copy inside the image:

```
Model 79f508fc618a loaded from /mnt/data/models
```

**Step 5, connecting them.** The data project reads the API's URL from the serving project's state:

```
  # google_compute_instance.airflow will be updated in-place
  ~ "penguin-api-url"         = null -> "https://penguin-api-abc123xyz-ue.a.run.app"
Plan: 0 to add, 1 to change, 0 to destroy.
```

On its next sync, the VM recreates only the Airflow container, with the new URL. PostgreSQL keeps running:

```
penguin-startup: project lab6-123456, bucket lab6-123456-data, schedule '0 18 * * *', API https://penguin-api-abc123xyz-ue.a.run.app
 Container penguin-airflow-postgres-1  Running
 Container penguin-airflow-airflow-1  Recreated
penguin-startup: Airflow is up: the UI listens on port 8080, reachable only through an IAP tunnel
```

**A run of the DAG** (triggered by hand here; the scheduled one is below):

```
triggered: manual__2026-12-07T01:03:16.684820+00:00
run state: success (after ~20 s)
   read_requests      success  try 1  10.3s
   predict            success  try 1  0.6s
   write_predictions  success  try 1  1.0s

Saved 7 predictions from model 79f508fc618a to gs://lab6-123456-data/predictions/2026-12-06.json: {'Adelie': 3, 'Chinstrap': 2, 'Gentoo': 2}
```

`predictions/2026-12-06.json` (first prediction shown):

```json
{
  "date": "2026-12-06",
  "run_id": "manual__2026-12-07T01:03:16.684820+00:00",
  "run_type": "manual",
  "model_version": "79f508fc618a",
  "request_files": ["requests/field-notes-01.json", "requests/field-notes-02.json"],
  "count": 7,
  "species_counts": {"Adelie": 3, "Chinstrap": 2, "Gentoo": 2},
  "predictions": [
    {
      "penguin": {"bill_length_mm": 39.2, "bill_depth_mm": 19.6, "flipper_length_mm": 195, "body_mass_g": 4675, "island": "Torgersen", "sex": "male"},
      "species": "Adelie",
      "probabilities": {"Adelie": 1.0, "Chinstrap": 0.0, "Gentoo": 0.0},
      "warnings": []
    }
  ]
}
```

**The unattended run.** To see a whole evening without waiting for 17:30, the schedule was moved to the next hour with three variables, and the VM was stopped by hand:

```powershell
terraform -chdir=terraform/data apply -var "vm_start_cron=15 20 * * *" -var "dag_cron=40 20 * * *" -var "vm_stop_cron=0 21 * * *"
gcloud compute instances stop airflow-vm --zone us-east1-b --project $data
```

After that, nobody touched anything. The audit log shows who started and stopped the VM (New York time):

```
2026-12-06 20:04:49  v1.compute.instances.stop   YOUR-UNIVERSITY-EMAIL      <- by hand, before the test
2026-12-06 20:19:08  v1.compute.instances.start  service-PROJECT_NUMBER@compute-system.iam.gserviceaccount.com
2026-12-06 21:00:01  v1.compute.instances.stop   service-PROJECT_NUMBER@compute-system.iam.gserviceaccount.com
```

The schedule started the VM 4 minutes after 20:15 and stopped it at 21:00 exactly. Google starts scheduled VMs within about 15 minutes of the set time, which is why the daily schedule starts the VM 30 minutes before the DAG.

The startup log as the VM came up. It read the test schedule from the VM's metadata:

```
20:20:38  penguin-startup: project lab6-123456, bucket lab6-123456-data, schedule '40 20 * * *', API https://penguin-api-abc123xyz-ue.a.run.app
20:21:04  penguin-startup: Airflow is up: the UI listens on port 8080, reachable only through an IAP tunnel
```

Airflow's scheduler started the run at 20:40:00 and it finished 29 seconds later. Airflow names runs in UTC: 01:40 UTC is 20:40 in New York.

```
scheduled__2026-12-07T01:40:00+00:00   scheduled   success
   read_requests      success  try 1  8.3s
   predict            success  try 1  18.7s
   write_predictions  success  try 1  0.8s

Saved 7 predictions from model 79f508fc618a to gs://lab6-123456-data/predictions/2026-12-06.json: {'Adelie': 3, 'Chinstrap': 2, 'Gentoo': 2}
```

`predict` took 18.7 s because the API had scaled to zero and had to start (a cold start), well within the task's 120-second timeout. `predictions/2026-12-06.json` now begins:

```
{
  "date": "2026-12-06",
  "run_id": "scheduled__2026-12-07T01:40:00+00:00",
  "run_type": "scheduled",
  "model_version": "79f508fc618a",
  "count": 7,
  "species_counts": {"Adelie": 3, "Chinstrap": 2, "Gentoo": 2},
```

The first evening also tested the two safety nets. The VM was only built after 18:00. When Airflow first started on it, at 19:50, the scheduler ran that day's 18:00 run once, without catching up any earlier days. Its tasks were skipped, not failed, because the API wasn't deployed yet.

A plain `terraform -chdir=terraform/data apply`, with no `-var`, then put the daily times back. It made two changes in place and nothing else:

```
  # google_compute_instance.airflow will be updated in-place
          ~ "dag-cron"                = "40 20 * * *" -> "0 18 * * *"
  # google_compute_resource_policy.daily_window will be updated in-place
          ~ vm_start_schedule {
              ~ schedule = "15 20 * * *" -> "30 17 * * *"
          ~ vm_stop_schedule {
              ~ schedule = "0 21 * * *" -> "0 19 * * *"
Plan: 0 to add, 2 to change, 0 to destroy.
...
Apply complete! Resources: 0 added, 2 changed, 0 destroyed.
```

**Drift: a change made outside Terraform.** The firewall was opened to every address with gcloud, the kind of change someone makes in a hurry in the Console:

```powershell
gcloud compute firewall-rules update allow-iap-ssh-and-airflow-ui --source-ranges=0.0.0.0/0 --project $data
terraform -chdir=terraform/data plan
```

The plan caught it, and proposed putting IAP's range back and nothing else:

```
  # google_compute_firewall.iap_in will be updated in-place
  ~ resource "google_compute_firewall" "iap_in" {
        name                    = "allow-iap-ssh-and-airflow-ui"
      ~ source_ranges           = [
          - "0.0.0.0/0",
          + "35.235.240.0/20",
        ]
Plan: 0 to add, 1 to change, 0 to destroy.
```

`terraform apply` reverted it (`Apply complete! Resources: 0 added, 1 changed, 0 destroyed.`). The next plan, in both projects, said `No changes. Your infrastructure matches the configuration.` The open rule did no harm here, because the VM has no public address, but the plan catches it just the same.

**In the browser.** These screenshots come from a rebuild later the same evening. After the teardown, the lab was built again with the five steps in [Run the lab](#run-the-lab), from 21:43 to 21:50 New York time. Step 5 also set the DAG to 22:10 (`-var "dag_cron=10 22 * * *"`), so that a scheduled run could be shown. Then the lab was torn down again.

- **Airflow** (http://localhost:8080 through the IAP tunnel, user `admin`). The schedule says 22:10, and the grid on the left holds the evening's two runs: the 18:00 run, whose tasks were skipped (pink), and the 22:10 run, which succeeded (green). Neither failed:

  ![The DAG's overview: schedule 10 22 * * *, the 18:00 run skipped and the 22:10 run a success](screenshots/01_airflow_runs.png)

- The 22:10 run, started by the scheduler (Run Type: Scheduled). Its three tasks succeeded in 28 seconds, and it saved the same 7 predictions with model `79f508fc618a`:

  ![The 22:10 run's graph: all three tasks succeeded](screenshots/02_airflow_graph.png)

- The 18:00 run. Airflow ran it once when it first started, at 21:50, without catching up earlier days. Its tasks were skipped, not failed, because the API's URL hadn't reached the VM yet:

  ![The 18:00 run: all three tasks skipped](screenshots/03_airflow_graph_skipped.png)

- **The API** at its Cloud Run URL, with no token. Google refuses the request before it reaches the API:

  ![403 Forbidden from Cloud Run](screenshots/04_api_forbidden.png)

- With an ID token in each request, the API's `/docs` page opens. **Try it out** on `/v1/predict/batch` sends the example, 3 penguins, and gets a prediction for each. The `x-model-version` header names the model, read from the bucket:

  ![A batch prediction in the API's docs: code 200, Adelie, Chinstrap and Gentoo](screenshots/05_api_prediction.png)

## Tests

**Terraform:** formatting and validation, for both projects:

```powershell
terraform fmt -check -recursive terraform
terraform -chdir=terraform/data validate
terraform -chdir=terraform/serving validate
```

**The DAG:** 10 pytest tests, run inside the same Airflow image as the VM. No Google Cloud project is needed:

```powershell
docker run --rm -e AIRFLOW__CORE__LOAD_EXAMPLES=false -e PYTHONDONTWRITEBYTECODE=1 -v "${PWD}:/lab" -w /lab `
  apache/airflow:3.3.2-python3.12 bash -c "pip install -q pytest==9.1.1 && python -m pytest -v -p no:cacheprovider tests"
```

[tests/test_penguin_daily.py](tests/test_penguin_daily.py) checks:
- **DAG integrity.**
  - The file loads the way Airflow loads it, with no import errors.
  - It has three tasks, in order.
  - It runs at 18:00 New York time, and the cron can be changed from the VM's metadata.
  - It is switched on at creation, runs only the latest missed day rather than every one, runs one at a time, and retries twice.
  - It skips, rather than fails, while the API isn't deployed.
- **Logic.**
  - The sample requests follow the API's contract.
  - Merging the files keeps every penguin, in order.
  - The predictions file has the right shape.
  - A short answer from the API is refused.

**The deployed system:** every check in [What a successful run looks like](#what-a-successful-run-looks-like):
- the `403`s;
- the denied writes;
- the login with the secret;
- `plan` showing `No changes`.

## Stop and clean up

| Goal | Command |
|------|---------|
| Remove everything the lab built: serving first, then data. Asks before each | `.\scripts\teardown.ps1` |
| The same, without the questions | `.\scripts\teardown.ps1 -AutoApprove` |
| Also delete the two projects (after the teardown) | `gcloud projects delete lab6-serving-123456` and `gcloud projects delete lab6-123456` |
| Stop the VM until its next scheduled start | `gcloud compute instances stop airflow-vm --zone us-east1-b --project $data` |

The teardown keeps:
- the two projects, with their APIs on;
- their billing link;
- the two state buckets, which keep every version of the state.

None of this costs anything. Running the five steps of [Run the lab](#run-the-lab) builds the lab again.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `terraform` (or `gcloud`) is not recognized | The terminal was opened before the install. Open a new one, or run `$env:Path += ';' + [Environment]::GetEnvironmentVariable('Path','User')` |
| The bootstrap says the active profile is not `lab6` | `gcloud config configurations activate lab6` |
| `gcloud config set compute/region` asks for a project | The lab doesn't need it: every command names its zone. Set the project first if you want it |
| On Windows, the first SSH asks you to trust the VM's host key | Compare plink's fingerprint with the keys the VM published: `gcloud compute instances get-guest-attributes airflow-vm --zone us-east1-b --project $data --query-path=hostkeys/`. Type `y` if they match |
| The DAG's runs are `skipped`, saying `PENGUIN_API_URL is empty` | Step 5 hasn't run yet, or the VM hasn't synced. Run step 5, then wait 15 minutes or run `sudo systemctl start penguin-sync.service` on the VM |
| Step 4 fails: the Cloud Run revision isn't ready | The model isn't in the bucket. Run `.\scripts\push_image.ps1` (step 3), then step 4 again |
| `Error acquiring the state lock` | Another Terraform command is still running on that project. Wait for it to finish; if it crashed, run `terraform force-unlock` with the lock ID shown |
| `Invalid CRON expression` | A cron has 5 fields, like `30 17 * * *`. Look for hidden characters if you built it in a script |
| Port 8080 is already in use on your computer | Open the tunnel on another port: `--local-host-port=localhost:8081` |
| Cost alerts by email | Check the [Billing reports](https://console.cloud.google.com/billing). Run the teardown when you are done |

## Project structure

```
Terraform_Labs/GCP/
├── README.md
├── .gitignore              # state, plans, *.tfvars and the copied model stay out of git
├── .gitattributes          # keeps vm/startup.sh in Linux line endings
├── scripts/
│   ├── bootstrap.ps1       # projects, billing, starting APIs, default network removal, state buckets
│   ├── push_image.ps1      # builds and pushes the API image, uploads its model to the bucket
│   └── teardown.ps1        # terraform destroy: serving, then data
├── terraform/
│   ├── data/               # the data project (state prefix "data")
│   │   ├── versions.tf     # Terraform ~> 1.17, google ~> 8.12, random ~> 3.9; GCS backend
│   │   ├── providers.tf    # billing project, default labels
│   │   ├── variables.tf    # projects, region and zone, machine type, schedule, budget
│   │   ├── apis.tf         # the APIs this project needs
│   │   ├── network.tf      # VPC, subnet with Private Google Access, IAP-only firewall, Cloud NAT
│   │   ├── bucket.tf       # data bucket; uploads airflow/ and requests/
│   │   ├── iam.tf          # airflow-vm-sa and its grants, incl. the predictions/-only condition
│   │   ├── secrets.tf      # the admin password: ephemeral, write-only, in Secret Manager
│   │   ├── vm.tf           # the VM; its metadata carries the settings and the startup script
│   │   ├── schedule.tf     # instance schedule: on 17:30, off 19:00 (New York)
│   │   ├── budget.tf       # $10 budget over both projects, before credits
│   │   ├── outputs.tf      # read by the serving project; ready-made SSH and tunnel commands
│   │   ├── terraform.tfvars.example
│   │   └── .terraform.lock.hcl
│   └── serving/            # the serving project (state prefix "serving")
│       ├── versions.tf, providers.tf, variables.tf, apis.tf
│       ├── data_project.tf # reads the data project's outputs from its state
│       ├── registry.tf     # Artifact Registry; untagged images are deleted after 30 days
│       ├── iam.tf          # penguin-api-sa, its read access to the data bucket, the VM's invoker role
│       ├── cloud_run.tf    # the private API: bucket mounted read-only, probes, scale to zero
│       ├── outputs.tf      # api_url (read by the data project), image
│       ├── terraform.tfvars.example
│       └── .terraform.lock.hcl
├── airflow/                # uploaded to gs://<data bucket>/airflow/, copied to the VM
│   ├── docker-compose.yaml # PostgreSQL 16 + one Airflow 3.3.2 container (airflow standalone)
│   └── dags/
│       └── penguin_daily.py
├── vm/
│   └── startup.sh          # the VM's startup script, also run every 15 minutes by a timer
├── requests/               # sample penguins, uploaded to gs://<data bucket>/requests/
│   ├── field-notes-01.json
│   └── field-notes-02.json
├── diagrams/               # the pictures in this README
│   ├── 01_architecture.png
│   ├── 02_network.png
│   └── 03_daily_timeline.png
├── screenshots/            # Airflow and the API, taken on a rebuild of the lab
│   ├── 01_airflow_runs.png
│   ├── 02_airflow_graph.png
│   ├── 03_airflow_graph_skipped.png
│   ├── 04_api_forbidden.png
│   └── 05_api_prediction.png
└── tests/
    └── test_penguin_daily.py
```

## My changes

Compared with the [original lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Terraform_Labs/GCP/Lab1_Beginner), where hand-run Terraform with a downloaded Editor key creates one VM and one bucket, then destroys them:

**What it builds**
- **A system that runs itself instead of two idle resources.** A private VM runs Airflow, which every evening sends the penguins waiting in the bucket to the FastAPI lab's model on Cloud Run and saves the predictions.
- **Two projects, one for data and one for serving,** each with its own Terraform state. They hand each other only what they need (the bucket, the VM's identity, the API's URL) through their state files.
- **Cloud Run serves the model from the bucket.** The bucket is mounted read-only into the API, so a new model doesn't need a new image. Cloud Run probes `/ready` before sending traffic and `/health` while running, and scales to zero.

**Security**
- **No key files.**
  - The original has you download a service-account key with the Editor role, which can change almost anything in the project.
  - Here, Terraform uses your own login, and the VM gets its identity from the metadata server.
  - Even the API calls use short-lived ID tokens.
- **Nothing reachable from the internet.**
  - The VM has no public IP; SSH and the UI go through IAP, with OS Login.
  - The firewall admits only IAP's range, on ports 22 and 8080. The bootstrap deletes the default network and its rule that lets the whole internet try SSH.
  - The API refuses calls without an allowed identity.
- **One service account per job, with only what that job needs.**
  - The VM's account can write only under `predictions/`, enforced by an IAM condition.
  - It is the only service account allowed to call the API (you can too, as the project's owner).
  - The API's account can only read the bucket.
- **A password that never touches the state file.** It is generated as an ephemeral value and sent to Secret Manager through a write-only argument. The VM reads it at boot, and it never appears in a log or on a command line.
- **Checked SSH host keys.** The VM publishes its keys, so gcloud verifies them on Mac and Linux. The README shows how to compare them on Windows.

**Infrastructure as code**
- **Remote, versioned, private state** in a bucket per project, instead of a `terraform.tfstate` file in the lab folder.
- **Pinned versions:** Terraform `~> 1.17`, providers in lock files covering Windows, Linux and macOS. The original pins nothing.
- **Variables, validation and outputs** instead of values written into the resources. The outputs include ready-made SSH and tunnel commands.
- **APIs switched on in code,** and a bootstrap script for the few steps Terraform can't do for itself.
- **Every plan after an apply shows `No changes`**, and the drift check catches and reverts a change made by hand.

**Delivering the software**
- **Terraform ships Airflow:** the compose file and the DAG go to the bucket as objects. A startup script and a 15-minute systemd timer keep the VM in step with the bucket and the VM's metadata.
- **The VM is rebuilt from code alone.** A replaced VM came back on its own in about 3 minutes, with Docker, Airflow, its password and its keys.
- **A DAG built for unattended runs:**
  - a `CronTriggerTimetable` in New York time;
  - switched on at creation;
  - no backfill storm after a night switched off;
  - retries for the API's cold start;
  - a clean skip while the API isn't deployed;
  - one predictions file per day, overwritten on a rerun.

**Operations**
- **An instance schedule** runs the VM 1.5 hours a day instead of 24, and **a budget** covers both projects, counting the cost before credits.
- **Labels on everything** (`lab = lab6`, `managed-by = terraform`), logs in Cloud Logging, and small rotating container logs.
- **A teardown script** that destroys in the right order.

**Fixes to the original**
- **f1-micro is not a free-tier machine type,** whatever the original README says; the free one is e2-micro. This lab sizes the VM for Airflow and keeps it off most of the day.
- **Debian 11 is past its end of life.** The VM runs Ubuntu 24.04 LTS.
- **The bucket name is hard-coded** (`terraform-lab-bucket-unique-12345`). Bucket names are global, so the original fails for everyone but the first person to run it. Here the name comes from the project ID.
- **The Compute Engine API is never switched on,** so the original's first `terraform apply` fails on a new project.
- **Part 3's code doesn't work.**
  - It is missing a quote (`zone = "us-central1-a`).
  - It changes a running VM's machine type without `allow_stopping_for_update`, which Terraform refuses.
- **The key setup only works in bash** (`export GOOGLE_APPLICATION_CREDENTIALS=...`). This lab uses `gcloud` logins and PowerShell scripts that were all run on Windows.

## Dataset credit

Horst, A. M., Hill, A. P. and Gorman, K. B. (2020). [palmerpenguins: Palmer Archipelago (Antarctica) penguin data](https://allisonhorst.github.io/palmerpenguins/). R package version 0.1.0. [doi:10.5281/zenodo.3960218](https://doi.org/10.5281/zenodo.3960218). Released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The data were collected and made available by Dr. Kristen Gorman and the Palmer Station, Antarctica LTER, a member of the Long Term Ecological Research Network.
