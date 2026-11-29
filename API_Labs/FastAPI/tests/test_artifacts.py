"""Loading a model safely: the checksum check, skops's trusted types, and an API that refuses to start without them."""
import json
import shutil

import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from penguin_api import artifacts
from penguin_api.artifacts import ModelFileError
from penguin_api.data import NUMERIC, TARGET, load_penguins
from penguin_api.main import create_app
from penguin_api.settings import Settings


class Sneaky(BaseEstimator, TransformerMixin):
    """A transformer skops has never heard of: a stand-in for anything a model file shouldn't contain."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def sneaky_model():
    penguins = load_penguins()
    return Pipeline([("sneaky", Sneaky()), ("forest", RandomForestClassifier(n_estimators=2, random_state=0))]).fit(
        penguins[NUMERIC], penguins[TARGET])


@pytest.fixture
def copy_of_model(model_dir, tmp_path):
    return shutil.copytree(model_dir, tmp_path / "model")


def test_tampered_model_is_refused(copy_of_model):
    with open(copy_of_model / artifacts.MODEL_FILE, "ab") as file:
        file.write(b"x")
    with pytest.raises(ModelFileError, match="doesn't match its model card"):
        artifacts.load(copy_of_model)


def test_missing_model_is_refused(tmp_path):
    with pytest.raises(ModelFileError, match="No model"):
        artifacts.load(tmp_path)


def test_saving_refuses_untrusted_types(tmp_path):
    with pytest.raises(ModelFileError, match="TRUSTED_TYPES"):
        artifacts.save(sneaky_model(), {}, tmp_path)


def test_loading_refuses_untrusted_types(tmp_path):
    """Even with a card whose checksum matches, a file with an untrusted type is refused."""
    sio.dump(sneaky_model(), tmp_path / artifacts.MODEL_FILE)
    card = {"version": "test", "sha256": artifacts.sha256_of(tmp_path / artifacts.MODEL_FILE)}
    (tmp_path / artifacts.CARD_FILE).write_text(json.dumps(card))
    with pytest.raises(ModelFileError, match="Sneaky"):
        artifacts.load(tmp_path)


def test_api_refuses_to_start_with_a_tampered_model(copy_of_model):
    with open(copy_of_model / artifacts.MODEL_FILE, "ab") as file:
        file.write(b"x")
    with pytest.raises(ModelFileError):
        with TestClient(create_app(Settings(model_dir=copy_of_model))):
            pass
