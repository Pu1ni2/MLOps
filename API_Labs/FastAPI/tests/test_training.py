"""The data, the split and the training run: counts, determinism and the model card."""
import numpy as np
import pandas as pd

from penguin_api.artifacts import load, sha256_of
from penguin_api.data import DATA_PATH, FEATURES, NUMERIC, TARGET, load_penguins, split
from penguin_api.train import SEED, TEST_SHARE, data_fingerprint, train

from conftest import TREES


def test_data_counts():
    assert len(pd.read_csv(DATA_PATH)) == 344
    penguins = load_penguins()
    assert len(penguins) == 342  # 2 penguins have no measurements
    assert penguins["sex"].isna().sum() == 9
    assert penguins[NUMERIC].notna().all().all()


def test_split_keeps_the_species_mix():
    penguins = load_penguins()
    train_part, test_part = split(penguins, TEST_SHARE, SEED)
    assert (len(train_part), len(test_part)) == (273, 69)
    shares = penguins[TARGET].value_counts(normalize=True)
    assert (test_part[TARGET].value_counts(normalize=True) - shares).abs().max() < 0.01


def test_training_is_deterministic(tmp_path):
    first, second = train(tmp_path / "a", trees=TREES), train(tmp_path / "b", trees=TREES)
    assert first["version"] == second["version"]
    assert first["metrics"] == second["metrics"]
    rows = load_penguins()[FEATURES]
    np.testing.assert_array_equal(load(tmp_path / "a")[0].predict_proba(rows), load(tmp_path / "b")[0].predict_proba(rows))


def test_model_card(model_dir):
    model, card = load(model_dir)
    assert card["sha256"] == sha256_of(model_dir / "model.skops")
    assert card["classes"] == ["Adelie", "Chinstrap", "Gentoo"] == list(model.classes_)
    assert {key: card["data"][key] for key in ("penguins", "train", "test")} == {"penguins": 342, "train": 273,
                                                                                "test": 69}
    train_part, _ = split(load_penguins(), TEST_SHARE, SEED)
    assert card["features"]["numeric"]["body_mass_g"] == {"min": train_part["body_mass_g"].min(),
                                                         "max": train_part["body_mass_g"].max()}
    assert card["features"]["categorical"]["island"] == ["Biscoe", "Dream", "Torgersen"]


def test_version_ignores_line_endings(tmp_path):
    """A Windows checkout turns the CSV's line endings into CRLF: the model version must not change because of it."""
    text = DATA_PATH.read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "lf.csv").write_bytes(text)
    (tmp_path / "crlf.csv").write_bytes(text.replace(b"\n", b"\r\n"))
    assert data_fingerprint(load_penguins(tmp_path / "lf.csv")) == data_fingerprint(load_penguins(tmp_path / "crlf.csv"))
