"""
Shared test setup. The tests train their own small model into a temporary folder (20 trees instead of 300: the same
pipeline, trained in a second), so they don't depend on the model inside the Docker image.

    docker compose --profile tools run --rm tests
"""
import pytest
from fastapi.testclient import TestClient

from penguin_api.data import FEATURES, load_penguins
from penguin_api.main import create_app
from penguin_api.settings import Settings
from penguin_api.train import train

TREES = 20
GENTOO = {"bill_length_mm": 46.4, "bill_depth_mm": 15.0, "flipper_length_mm": 216, "body_mass_g": 4700,
          "island": "Biscoe", "sex": "female"}


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    train(folder, trees=TREES)
    return folder


@pytest.fixture(scope="session")
def penguins():
    """All 342 penguins as API requests (sex left out when it isn't known)."""
    rows = []
    for record in load_penguins()[FEATURES].to_dict("records"):
        if not isinstance(record["sex"], str):
            record.pop("sex")
        rows.append(record)
    return rows


@pytest.fixture
def settings(model_dir):
    return Settings(model_dir=model_dir)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client


def metric(text, sample):
    """A value from Prometheus text, e.g. metric(text, 'penguin_predictions_total{species="Gentoo"}')."""
    for line in text.splitlines():
        if line.startswith(sample + " "):
            return float(line.rsplit(" ", 1)[1])
    return 0.0
