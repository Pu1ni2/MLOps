"""The API's contract: valid and invalid requests, warnings, the error shape, request IDs, batches and health."""
import pytest
from fastapi.testclient import TestClient

from penguin_api.artifacts import load
from penguin_api.main import create_app
from penguin_api.model import PenguinModel

from conftest import GENTOO

PROBLEM_FIELDS = {"type", "title", "status", "detail", "request_id"}


def test_predict(client, model_dir):
    response = client.post("/v1/predict", json=GENTOO)
    body = response.json()
    assert response.status_code == 200
    assert body["species"] == "Gentoo"
    assert set(body["probabilities"]) == {"Adelie", "Chinstrap", "Gentoo"}
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    assert body["warnings"] == []
    assert body["model_version"] == response.headers["X-Model-Version"] == load(model_dir)[1]["version"]
    assert body["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.parametrize("sent, kept", [("my-id-123", True), ("order.42_retry-1", True), ("has spaces", False),
                                        ("x" * 65, False), ("fake\nlog line", False)])
def test_request_id(client, sent, kept):
    returned = client.post("/v1/predict", json=GENTOO, headers={"X-Request-ID": sent}).headers["X-Request-ID"]
    if kept:
        assert returned == sent
    else:
        assert returned != sent and len(returned) == 32  # a new ID


@pytest.mark.parametrize("field, value", [("body_mass_g", -4700), ("body_mass_g", 0), ("body_mass_g", 20000),
                                          ("bill_length_mm", 1000), ("flipper_length_mm", "long"),
                                          ("island", "Mars"), ("sex", "unknown")])
def test_impossible_values_are_rejected(client, field, value):
    response = client.post("/v1/predict", json={**GENTOO, field: value})
    assert response.status_code == 422
    assert response.headers["Content-Type"] == "application/problem+json"
    assert [error["field"] for error in response.json()["errors"]] == [field]


def test_misspelled_field_is_rejected(client):
    sent = {**GENTOO, "flipper_lenght_mm": 216}
    del sent["flipper_length_mm"]
    errors = {error["field"]: error["message"] for error in client.post("/v1/predict", json=sent).json()["errors"]}
    assert errors == {"flipper_length_mm": "Field required", "flipper_lenght_mm": "Extra inputs are not permitted"}


def test_unusual_values_are_answered_with_a_warning(client):
    response = client.post("/v1/predict", json={**GENTOO, "body_mass_g": 6800})
    assert response.status_code == 200
    [warning] = response.json()["warnings"]
    assert warning.startswith("body_mass_g 6800 is outside the range the model was trained on (2700 to 6300)")


def test_missing_sex_is_treated_as_unknown(client, model_dir):
    without_sex = {key: value for key, value in GENTOO.items() if key != "sex"}
    body = client.post("/v1/predict", json=without_sex).json()
    assert body["warnings"] == ["sex was not given, so the model treated it as unknown"]
    # The same answer as the model gives for a missing sex (how it is encoded is checked in test_batching.py)
    model = PenguinModel(*load(model_dir))
    assert body["probabilities"] == model.predict([without_sex | {"sex": None}])[0]["probabilities"]


def test_error_shape(client):
    missing = client.get("/no-such-page")
    assert missing.status_code == 404
    assert missing.headers["Content-Type"] == "application/problem+json"
    assert set(missing.json()) == PROBLEM_FIELDS
    assert missing.json()["request_id"] == missing.headers["X-Request-ID"]

    broken = client.post("/v1/predict", content=b'{"bill_length_mm": 46.4,', headers={"Content-Type": "application/json"})
    assert broken.status_code == 422
    assert broken.json()["detail"] == "The request body isn't valid JSON."
    assert broken.json()["errors"][0]["field"] == "body"


def test_batch_matches_the_model(client, model_dir, penguins):
    response = client.post("/v1/predict/batch", json={"penguins": penguins})
    expected = PenguinModel(*load(model_dir)).predict(penguins)
    assert response.status_code == 200
    assert [p["probabilities"] for p in response.json()["predictions"]] == [e["probabilities"] for e in expected]
    assert sum(bool(p["warnings"]) for p in response.json()["predictions"]) >= 9  # at least the 9 without sex


@pytest.mark.parametrize("count", [0, 1001])
def test_batch_size_limits(client, count):
    response = client.post("/v1/predict/batch", json={"penguins": [GENTOO] * count})
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "penguins"


def test_model_card_health_and_ready(client, model_dir):
    card = load(model_dir)[1]
    assert client.get("/v1/model").json() == card
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready", "model_version": card["version"]}


def test_ready_is_503_until_the_model_is_loaded(settings):
    client = TestClient(create_app(settings))  # not started: the model isn't loaded
    assert client.get("/health").status_code == 200
    not_ready = client.get("/ready")
    assert not_ready.status_code == 503
    assert set(not_ready.json()) == PROBLEM_FIELDS
    assert client.post("/v1/predict", json=GENTOO).status_code == 503


def test_docs(client):
    schema = client.get("/openapi.json").json()
    examples = schema["paths"]["/v1/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert {"gentoo", "unusual", "invalid", "misspelled"} <= set(examples)
    assert not [path for path in schema["paths"] if path.startswith("/study")]  # the study's routes are hidden
    assert client.get("/docs").status_code == 200
