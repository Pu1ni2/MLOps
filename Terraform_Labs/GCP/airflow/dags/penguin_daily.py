"""
penguin_daily: every evening, predict the species of the penguins waiting in the data bucket.

    read_requests       reads every JSON file under requests/ in the data bucket
    predict             sends all those penguins in one call to the private Cloud Run API (/v1/predict/batch),
                        proving who it is with an ID token from the VM's metadata server
    write_predictions   saves each penguin with its prediction to predictions/<date>.json, together with
                        the version of the model that answered

Settings, from the VM's metadata (Terraform sets them; vm/startup.sh passes them to the container):
    DATA_BUCKET       the data bucket's name
    PENGUIN_API_URL   the API's URL. Empty until the serving project is deployed: the run is then skipped.
    PENGUIN_CRON      when to run, in New York time (default 18:00 every day)
"""
import json
import os
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from airflow.sdk import CronTriggerTimetable, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowSkipException

TIMEZONE = "America/New_York"
REQUESTS_PREFIX = "requests/"
PREDICTIONS_PREFIX = "predictions/"
# The metadata server signs an ID token for the VM's service account, for any audience we name
IDENTITY_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"

DATA_BUCKET = os.environ.get("DATA_BUCKET", "")
API_URL = os.environ.get("PENGUIN_API_URL", "").rstrip("/")
CRON = os.environ.get("PENGUIN_CRON") or "0 18 * * *"


def merge_requests(files):
    """All the penguins from {file name: request}, in file-name order (each request is {"penguins": [...]})."""
    penguins = []
    for name in sorted(files):
        penguins.extend(files[name]["penguins"])
    return penguins


def predictions_document(day, run_id, run_type, files, penguins, answer):
    """What predictions/<day>.json holds: each penguin next to its prediction, and which model answered."""
    predictions = answer["predictions"]
    if len(predictions) != len(penguins):
        raise ValueError(f"Sent {len(penguins)} penguins but got {len(predictions)} predictions back")
    return {
        "date": day,
        "run_id": run_id,
        "run_type": run_type,
        "model_version": answer["model_version"],
        "request_id": answer["request_id"],
        "request_files": files,
        "count": len(penguins),
        "species_counts": dict(Counter(prediction["species"] for prediction in predictions)),
        "predictions": [{"penguin": penguin, **prediction} for penguin, prediction in zip(penguins, predictions)],
    }


@dag(
    dag_id="penguin_daily",
    description="Predicts the species of the penguins in requests/ and saves them to predictions/",
    schedule=CronTriggerTimetable(CRON, timezone=TIMEZONE),
    start_date=datetime(2026, 12, 1, tzinfo=ZoneInfo(TIMEZONE)),
    catchup=False,
    max_active_runs=1,
    # Nobody opens the UI to switch it on: the VM is unattended
    is_paused_upon_creation=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["lab6", "penguins"],
)
def penguin_daily():
    @task
    def read_requests():
        if not API_URL:
            raise AirflowSkipException("PENGUIN_API_URL is empty: the serving project isn't deployed yet")
        from google.cloud import storage

        bucket = storage.Client().bucket(DATA_BUCKET)
        files = {blob.name: json.loads(blob.download_as_bytes())
                 for blob in bucket.list_blobs(prefix=REQUESTS_PREFIX) if blob.name.endswith(".json")}
        if not files:
            raise AirflowSkipException(f"No request files under gs://{DATA_BUCKET}/{REQUESTS_PREFIX}")
        return {"files": sorted(files), "penguins": merge_requests(files)}

    @task
    def predict(batch):
        import requests

        token = requests.get(IDENTITY_URL, params={"audience": API_URL, "format": "full"},
                             headers={"Metadata-Flavor": "Google"}, timeout=10)
        token.raise_for_status()
        # Generous timeout: the first call after a quiet spell starts an instance, which loads the model
        response = requests.post(f"{API_URL}/v1/predict/batch", json={"penguins": batch["penguins"]},
                                 headers={"Authorization": f"Bearer {token.text}"}, timeout=120)
        response.raise_for_status()
        return response.json()

    @task
    def write_predictions(batch, answer):
        from google.cloud import storage

        run = get_current_context()["dag_run"]
        # The day this run is for, in New York time: the cron tick for a scheduled run, the click for a manual one
        day = run.run_after.astimezone(ZoneInfo(TIMEZONE)).date().isoformat()
        document = predictions_document(day, run.run_id, getattr(run.run_type, "value", str(run.run_type)),
                                        batch["files"], batch["penguins"], answer)
        name = f"{PREDICTIONS_PREFIX}{day}.json"
        storage.Client().bucket(DATA_BUCKET).blob(name).upload_from_string(
            json.dumps(document, indent=2) + "\n", content_type="application/json")
        print(f"Saved {document['count']} predictions from model {document['model_version']} "
              f"to gs://{DATA_BUCKET}/{name}: {document['species_counts']}")
        return f"gs://{DATA_BUCKET}/{name}"

    batch = read_requests()
    write_predictions(batch, predict(batch))


penguin_daily()
