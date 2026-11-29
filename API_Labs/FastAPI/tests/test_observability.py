"""Metrics, log lines and settings."""
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from penguin_api.artifacts import load
from penguin_api.main import create_app
from penguin_api.settings import Settings

from conftest import GENTOO, metric


def test_metrics_count_requests_predictions_and_warnings(client, model_dir):
    client.post("/v1/predict", json=GENTOO)
    client.post("/v1/predict", json={key: value for key, value in GENTOO.items() if key != "sex"} | {"body_mass_g": 6800})
    client.post("/v1/predict", json={**GENTOO, "island": "Mars"})
    client.get("/no-such-page")
    text = client.get("/metrics").text
    assert metric(text, 'http_requests_total{method="POST",route="/v1/predict",status="200"}') == 2
    assert metric(text, 'http_requests_total{method="POST",route="/v1/predict",status="422"}') == 1
    assert metric(text, 'http_requests_total{method="GET",route="unmatched",status="404"}') == 1
    assert metric(text, 'penguin_predictions_total{species="Gentoo"}') == 2
    assert metric(text, 'penguin_input_warnings_total{field="body_mass_g",kind="out_of_range"}') == 1
    assert metric(text, 'penguin_input_warnings_total{field="sex",kind="missing"}') == 1
    assert metric(text, 'penguin_batch_size_sum{batcher="main"}') == 2
    assert metric(text, f'penguin_model_info{{version="{load(model_dir)[1]["version"]}"}}') == 1
    assert metric(text, "penguin_model_load_seconds") > 0


def test_one_json_log_line_per_request(settings, capsys):
    with TestClient(create_app(settings)) as client:
        client.post("/v1/predict", json=GENTOO, headers={"X-Request-ID": "log-test"})
        client.get("/health")  # health checks aren't logged
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    [request] = [line for line in lines if line["logger"] == "penguin_api.access"]
    assert {key: request[key] for key in ("request_id", "method", "route", "status")} == {
        "request_id": "log-test", "method": "POST", "route": "/v1/predict", "status": 200}
    assert request["duration_ms"] > 0 and request["model_version"]
    assert any(line["message"].startswith("Model ") for line in lines)  # the startup line


@pytest.mark.parametrize("field, value", [("max_batch_size", 0), ("max_wait_ms", -1), ("log_level", "loud")])
def test_bad_settings_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_settings_come_from_environment_variables(monkeypatch):
    monkeypatch.setenv("MAX_WAIT_MS", "2")
    monkeypatch.setenv("MAX_BATCH_SIZE", "16")
    assert (Settings().max_wait_ms, Settings().max_batch_size) == (2, 16)
