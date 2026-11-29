"""
Trains the penguin-species model and saves it with its model card:

    python -m penguin_api.train --out models

The Docker image runs this during its build, so the image holds the code and the model it serves.
Training is deterministic: the same data, settings and scikit-learn version give the same model and the same version.
"""
import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime

import sklearn
import skops
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from penguin_api.artifacts import save
from penguin_api.data import CATEGORICAL, DATA_PATH, FEATURES, LAB_DIR, NUMERIC, TARGET, load_penguins, split

SEED = 42
TEST_SHARE = 0.2
TREES = 300


def build_model(trees=TREES, seed=SEED):
    """
    A missing sex becomes its own category, "unknown". Islands and sexes are one-hot encoded, and the measurements
    are used as they are: a random forest doesn't need them scaled.
    """
    categories = make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                               OneHotEncoder(handle_unknown="ignore"))
    features = ColumnTransformer([("numbers", "passthrough", NUMERIC), ("categories", categories, CATEGORICAL)])
    return Pipeline([("features", features),
                     ("forest", RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=1))])


def data_fingerprint(penguins):
    """SHA-256 of the data's content. Written out with "\\n" line endings, so a Windows checkout gives the same value."""
    return hashlib.sha256(penguins.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def train(out, trees=TREES, seed=SEED, test_share=TEST_SHARE, path=DATA_PATH):
    """Trains on the train part, scores on the test part and saves the model with its card. Returns the card."""
    penguins = load_penguins(path)
    train_part, test_part = split(penguins, test_share, seed)
    model = build_model(trees, seed).fit(train_part[FEATURES], train_part[TARGET])

    chances = model.predict_proba(test_part[FEATURES])
    predicted = model.classes_[chances.argmax(axis=1)]
    truth = test_part[TARGET]
    settings = {"model": "RandomForestClassifier", "trees": trees, "seed": seed, "test_share": test_share}
    # The version changes only when something that shapes the model changes: the data, the settings or scikit-learn
    lineage = {"data": data_fingerprint(penguins), "settings": settings, "scikit-learn": sklearn.__version__}
    card = {
        "name": "penguin-species",
        "version": hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()[:12],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "classes": [str(name) for name in model.classes_],
        "features": {
            # The range of each measurement in the training data: the API warns about values outside it
            "numeric": {column: {"min": float(train_part[column].min()), "max": float(train_part[column].max())}
                        for column in NUMERIC},
            "categorical": {column: sorted(train_part[column].dropna().unique().tolist()) for column in CATEGORICAL},
        },
        "data": {"source": "palmerpenguins (Horst, Hill & Gorman 2020), CC0", "penguins": len(penguins),
                 "train": len(train_part), "test": len(test_part), "fingerprint": lineage["data"]},
        "settings": settings,
        "metrics": {"test_accuracy": round(accuracy_score(truth, predicted), 4),
                    "test_macro_f1": round(f1_score(truth, predicted, average="macro"), 4),
                    "test_log_loss": round(log_loss(truth, chances, labels=model.classes_), 4)},
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                      "skops": skops.__version__},
    }
    return save(model, card, out)


def main():
    parser = argparse.ArgumentParser(description="Train the penguin-species model and save it with its model card.")
    parser.add_argument("--out", default=LAB_DIR / "models", help="folder for model.skops and model_card.json")
    card = train(parser.parse_args().out)
    print(f"Model {card['version']}: {card['data']['train']} penguins to train, {card['data']['test']} to test")
    print("Test scores: " + ", ".join(f"{name.removeprefix('test_')} {value}" for name, value in card["metrics"].items()))


if __name__ == "__main__":
    main()
