"""
How a trained model is stored: one folder with the model file and its model card.

    model.skops       the fitted scikit-learn pipeline, saved with skops
    model_card.json   what the API needs to know about the model (written by train.py), including the file's SHA-256

Loading checks two things before anything is served:
  - The file's SHA-256 must match the card. A model file that doesn't belong to its card (swapped, corrupted,
    half-copied) is refused.
  - skops may only rebuild the types listed in TRUSTED_TYPES. Unlike pickle, it never runs code from the file.
"""
import hashlib
import json
from pathlib import Path

import skops.io as sio
from skops.io.exceptions import UntrustedTypesFoundException

MODEL_FILE = "model.skops"
CARD_FILE = "model_card.json"

# The types in our model that skops doesn't trust by default. Anything else in a model file is refused.
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",  # each tree of the random forest
    "numpy.dtype",  # the data type the imputer for missing sex records for its column
]


class ModelFileError(RuntimeError):
    """The model folder can't be served: files missing, a checksum that doesn't match, or types we don't trust."""


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(model, card, folder):
    """Saves the model and its card (with the file's SHA-256 added) and returns the card."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sio.dump(model, folder / MODEL_FILE)
    untrusted = sorted(set(sio.get_untrusted_types(file=folder / MODEL_FILE)) - set(TRUSTED_TYPES))
    if untrusted:
        raise ModelFileError(f"The model contains types that aren't in TRUSTED_TYPES: {untrusted}")
    card = {**card, "file": MODEL_FILE, "sha256": sha256_of(folder / MODEL_FILE)}
    (folder / CARD_FILE).write_text(json.dumps(card, indent=2) + "\n")
    return card


def load(folder):
    """Returns (model, card), after checking the file against its card and loading only trusted types."""
    folder = Path(folder)
    model_path, card_path = folder / MODEL_FILE, folder / CARD_FILE
    if not (model_path.exists() and card_path.exists()):
        raise ModelFileError(f"No model in {folder}: expected {MODEL_FILE} and {CARD_FILE} (run python -m penguin_api.train)")
    card = json.loads(card_path.read_text())
    actual = sha256_of(model_path)
    if actual != card.get("sha256"):
        raise ModelFileError(f"{MODEL_FILE} doesn't match its model card: its SHA-256 starts {actual[:12]}, "
                             f"the card says {str(card.get('sha256'))[:12]}. Refusing to load it.")
    try:
        model = sio.load(model_path, trusted=TRUSTED_TYPES)
    except UntrustedTypesFoundException as error:
        raise ModelFileError(f"{MODEL_FILE} contains types that aren't trusted: {error}") from error
    return model, card
