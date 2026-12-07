#!/bin/bash
# Sets up the Airflow VM and keeps it in step with the data bucket and the VM's metadata.
#
# Terraform puts this file in the VM's metadata as its startup-script, so it runs as root on every boot.
# A systemd timer (step 1) runs it again every 15 minutes: a new DAG in the bucket, or a new API URL or
# schedule in the metadata, reaches the VM without a restart. Every step is safe to repeat.
#
#   1. The timer that runs this script again every 15 minutes
#   2. Docker and Docker Compose (first boot only)
#   3. The settings, from the VM's metadata
#   4. The Airflow files: gs://<data bucket>/airflow/ -> /opt/penguin/airflow
#   5. The admin password from Secret Manager, and the two keys Airflow signs and encrypts with
#   6. docker compose up -d: starts Airflow, or recreates only what changed
#
# It never prints the password. Its output goes to Cloud Logging (and the serial console).
set -euo pipefail
export PATH="$PATH:/snap/bin"  # gcloud comes as a snap on Ubuntu images

APP=/opt/penguin
RUN=$APP/run      # made on the VM: .env, the keys and secrets/passwords.json
AIRFLOW_UID=50000 # the user inside the official Airflow image

log() { echo "penguin-startup: $*"; }

# A boot and the timer can overlap: one run at a time
exec 9>/var/lock/penguin-startup.lock
flock 9

metadata() {
  curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1" || true
}

# retry DESCRIPTION COMMAND...: up to 10 tries, 15 s apart. Permissions Terraform has just granted can take a
# minute or two to apply.
retry() {
  local what=$1 attempt
  shift
  for attempt in $(seq 1 10); do
    if "$@"; then return 0; fi
    log "$what failed (try $attempt of 10), trying again in 15 s"
    sleep 15
  done
  log "$what failed 10 times"
  return 1
}

# 1. The sync timer, first, so that a failure further down is retried 15 minutes later
cat > /etc/systemd/system/penguin-sync.service <<'EOF'
[Unit]
Description=Run the startup script again: sync Airflow with the data bucket and the VM metadata
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/bin/google_metadata_script_runner startup
EOF
cat > /etc/systemd/system/penguin-sync.timer <<'EOF'
[Unit]
Description=Sync Airflow with the data bucket and the VM metadata every 15 minutes

[Timer]
OnBootSec=15min
OnUnitActiveSec=15min

[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now penguin-sync.timer >/dev/null 2>&1

# 2. Docker and Docker Compose, with small rotating container logs
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  log "installing Docker and Docker Compose"
  export DEBIAN_FRONTEND=noninteractive
  mkdir -p /etc/docker
  echo '{"log-driver": "json-file", "log-opts": {"max-size": "10m", "max-file": "3"}}' > /etc/docker/daemon.json
  retry "apt-get update" apt-get update -q
  retry "installing Docker" apt-get install -y -q docker.io docker-compose-v2
  systemctl enable --now docker
fi
command -v gcloud >/dev/null || retry "installing the gcloud CLI" snap install google-cloud-cli --classic

# 3. The settings Terraform put in the VM's metadata
PROJECT=$(metadata project/project-id)
DATA_BUCKET=$(metadata instance/attributes/data-bucket)
API_URL=$(metadata instance/attributes/penguin-api-url)
DAG_CRON=$(metadata instance/attributes/dag-cron)
SECRET=$(metadata instance/attributes/admin-password-secret)
if [ -z "$DATA_BUCKET" ] || [ -z "$SECRET" ]; then
  log "data-bucket or admin-password-secret is missing from the VM's metadata"
  exit 1
fi
log "project $PROJECT, bucket $DATA_BUCKET, schedule '${DAG_CRON:-default}', API ${API_URL:-not deployed yet}"

# 4. The Airflow files (docker-compose.yaml and dags/). Files deleted from the bucket are deleted here too.
mkdir -p "$APP/airflow" "$RUN/secrets"
retry "copying the Airflow files" gcloud storage rsync --recursive --delete-unmatched-destination-objects \
  --quiet "gs://$DATA_BUCKET/airflow" "$APP/airflow"

# 5. The admin password, straight from Secret Manager into passwords.json (never on a command line or in a log)
write_passwords() {
  gcloud secrets versions access latest --secret="$SECRET" --project="$PROJECT" \
    | python3 -c 'import json, sys; json.dump({"admin": sys.stdin.read()}, sys.stdout)' > "$RUN/secrets/passwords.json.new"
}
retry "reading the admin password from Secret Manager" write_passwords
mv "$RUN/secrets/passwords.json.new" "$RUN/secrets/passwords.json"
# Airflow opens the file for writing too, so it must belong to the Airflow user
chown -R "$AIRFLOW_UID:0" "$RUN/secrets"
chmod 700 "$RUN/secrets"
chmod 600 "$RUN/secrets/passwords.json"

# The keys every Airflow process must share: made on the first boot, then kept on the disk
if [ ! -s "$RUN/jwt_secret" ]; then
  (umask 077 && openssl rand -base64 32 | tr -d '\n' > "$RUN/jwt_secret")
fi
if [ ! -s "$RUN/fernet_key" ]; then
  (umask 077 && python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode(), end="")' \
    > "$RUN/fernet_key")
fi

(umask 077 && cat > "$RUN/.env.new" <<EOF
DATA_BUCKET=$DATA_BUCKET
PENGUIN_API_URL=$API_URL
PENGUIN_CRON="$DAG_CRON"
AIRFLOW_JWT_SECRET=$(cat "$RUN/jwt_secret")
AIRFLOW_FERNET_KEY=$(cat "$RUN/fernet_key")
AIRFLOW_SECRETS_DIR=$RUN/secrets
EOF
)
mv "$RUN/.env.new" "$RUN/.env"

# 6. Start Airflow. A container whose settings changed (say, a new API URL) is recreated; the rest keep running.
cd "$APP/airflow"
retry "starting Airflow" docker compose --env-file "$RUN/.env" up -d --remove-orphans --quiet-pull
log "Airflow is up: the UI listens on port 8080, reachable only through an IAP tunnel"
