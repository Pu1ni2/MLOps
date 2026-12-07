"""
Tests for the penguin_daily DAG, run inside the same Airflow image as the VM (the README's Tests section has the
command). They need no Google Cloud project:

    DAG integrity   the file loads the way Airflow loads it, with the right tasks, order, schedule and settings
    Logic           merging the request files and building predictions/<date>.json
"""
import importlib.util
import json
from pathlib import Path

import pytest
from airflow.dag_processing.dagbag import DagBag
from airflow.sdk.exceptions import AirflowSkipException

LAB_DIR = Path(__file__).resolve().parent.parent
DAG_FILE = LAB_DIR / "airflow" / "dags" / "penguin_daily.py"
REQUESTS_DIR = LAB_DIR / "requests"
PENGUIN_FIELDS = {"bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "island", "sex"}


def load_dagbag():
    return DagBag(dag_folder=str(DAG_FILE.parent))


@pytest.fixture(scope="module")
def dag():
    return load_dagbag().dags["penguin_daily"]


@pytest.fixture(scope="module")
def daily():
    """The DAG file as a plain Python module, to call its helper functions."""
    spec = importlib.util.spec_from_file_location("penguin_daily_module", DAG_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def request_files():
    """The sample request files that Terraform uploads to requests/ in the data bucket."""
    return {f"requests/{path.name}": json.loads(path.read_text()) for path in sorted(REQUESTS_DIR.glob("*.json"))}


def fake_answer(count):
    """What /v1/predict/batch returns for `count` penguins (the FastAPI lab's BatchResponse)."""
    species = ["Adelie", "Chinstrap", "Gentoo"]
    return {
        "predictions": [{"species": species[i % 3], "probabilities": {"Adelie": 0.8, "Chinstrap": 0.1, "Gentoo": 0.1},
                         "warnings": []} for i in range(count)],
        "model_version": "abc123def456",
        "request_id": "req-1",
    }


# DAG integrity

def test_dag_loads_without_import_errors():
    dagbag = load_dagbag()
    assert dagbag.import_errors == {}
    assert list(dagbag.dags) == ["penguin_daily"]


def test_tasks_run_in_order(dag):
    assert set(dag.task_ids) == {"read_requests", "predict", "write_predictions"}
    assert dag.get_task("read_requests").downstream_task_ids == {"predict", "write_predictions"}
    assert dag.get_task("predict").downstream_task_ids == {"write_predictions"}
    assert dag.get_task("write_predictions").downstream_task_ids == set()


def test_runs_at_six_pm_new_york_time(dag):
    assert type(dag.timetable).__name__ == "CronTriggerTimetable"
    assert dag.timetable.expression == "0 18 * * *"
    assert str(dag.timetable.timezone) == "America/New_York"


def test_the_schedule_comes_from_the_vm_metadata(monkeypatch):
    # vm/startup.sh passes the VM's dag-cron metadata to the container as PENGUIN_CRON
    monkeypatch.setenv("PENGUIN_CRON", "30 19 * * *")
    assert load_dagbag().dags["penguin_daily"].timetable.expression == "30 19 * * *"


def test_unattended_settings(dag):
    assert dag.is_paused_upon_creation is False  # nobody opens the UI to switch it on
    assert dag.catchup is False  # a VM that was off runs only the latest missed day, not every one
    assert dag.max_active_runs == 1
    assert dag.default_args["retries"] == 2  # a cold start of the API gets another try


def test_skips_until_the_api_is_deployed(dag):
    # No PENGUIN_API_URL here, as on the VM before the serving project exists
    with pytest.raises(AirflowSkipException, match="PENGUIN_API_URL"):
        dag.get_task("read_requests").python_callable()


# Logic

def test_sample_requests_follow_the_api_contract(request_files):
    assert len(request_files) == 2
    for request in request_files.values():
        assert set(request) == {"penguins"}
        for penguin in request["penguins"]:
            assert set(penguin) <= PENGUIN_FIELDS
            assert PENGUIN_FIELDS - {"sex"} <= set(penguin)  # sex may be left out


def test_merge_keeps_every_penguin_in_file_order(daily, request_files):
    penguins = daily.merge_requests(request_files)
    assert len(penguins) == 7
    assert penguins[0] == request_files["requests/field-notes-01.json"]["penguins"][0]
    assert penguins[-1] == request_files["requests/field-notes-02.json"]["penguins"][-1]


def test_predictions_document_shape(daily, request_files):
    penguins = daily.merge_requests(request_files)
    document = daily.predictions_document("2026-12-06", "scheduled__2026-12-06T23:00:00+00:00", "scheduled",
                                          sorted(request_files), penguins, fake_answer(len(penguins)))
    assert set(document) == {"date", "run_id", "run_type", "model_version", "request_id", "request_files", "count",
                             "species_counts", "predictions"}
    assert document["count"] == 7
    assert document["model_version"] == "abc123def456"
    assert document["species_counts"] == {"Adelie": 3, "Chinstrap": 2, "Gentoo": 2}
    first = document["predictions"][0]
    assert first["penguin"] == penguins[0]
    assert set(first) == {"penguin", "species", "probabilities", "warnings"}
    json.dumps(document)  # it must be saveable as JSON


def test_a_short_answer_is_refused(daily):
    penguins = [{"island": "Dream"}] * 3
    with pytest.raises(ValueError, match="Sent 3 penguins but got 2"):
        daily.predictions_document("2026-12-06", "run", "manual", [], penguins, fake_answer(2))
