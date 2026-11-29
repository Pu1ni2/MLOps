"""
The data: Palmer penguins (Horst, Hill & Gorman 2020, CC0). 344 penguins of three species (Adelie, Chinstrap,
Gentoo) from three islands in Antarctica, with their bill, flipper and body measurements and their sex.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LAB_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = LAB_DIR / "data" / "penguins.csv"

TARGET = "species"
NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["island", "sex"]
FEATURES = NUMERIC + CATEGORICAL


def load_penguins(path=DATA_PATH):
    """The penguins with all four measurements (2 of the 344 have none). Sex may still be missing."""
    penguins = pd.read_csv(path)
    return penguins.dropna(subset=NUMERIC)[FEATURES + [TARGET]].reset_index(drop=True)


def split(penguins, test_share, seed):
    """Train and test parts with the same mix of species (stratified)."""
    train, test = train_test_split(penguins, test_size=test_share, stratify=penguins[TARGET], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)
