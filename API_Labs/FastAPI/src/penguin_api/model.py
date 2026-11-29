"""
The model behind the API. It is loaded once when the API starts (artifacts.load checks the file first),
then used for every request: one call to the model can answer one penguin or a thousand.
"""
import pandas as pd

from penguin_api import artifacts
from penguin_api.data import FEATURES, NUMERIC

# The column types the model was trained with. Without them, a missing sex sent alone arrives as None, which the model
# doesn't recognise as missing, while the same penguin in a batch arrives as NaN, which it does. The answer for a
# penguin would then depend on the other requests in its batch.
COLUMN_TYPES = {**{column: "float64" for column in NUMERIC}, "island": "str", "sex": "str"}


class PenguinModel:
    def __init__(self, model, card):
        self.model = model
        self.card = card
        self.version = card["version"]
        self.classes = card["classes"]
        self.ranges = card["features"]["numeric"]

    @classmethod
    def load(cls, folder):
        return cls(*artifacts.load(folder))

    @staticmethod
    def table(penguins):
        """The penguins (dicts with the FEATURES) as the table the model expects, with its training column types."""
        return pd.DataFrame(penguins, columns=FEATURES).astype(COLUMN_TYPES)

    def predict(self, penguins):
        """The most likely species and the chance of each species, for each penguin (dicts with the FEATURES)."""
        chances = self.model.predict_proba(self.table(penguins))
        return [{"species": self.classes[row.argmax()],
                 "probabilities": {name: float(chance) for name, chance in zip(self.classes, row)}}
                for row in chances]

    def warnings(self, penguin):
        """
        Notes about a penguin's inputs: measurements outside the range the model was trained on, and a missing sex.
        Each is {"field", "kind", "message"}: the response shows the message, the metrics count the field and kind.
        """
        notes = []
        for column in NUMERIC:
            low, high = self.ranges[column]["min"], self.ranges[column]["max"]
            if not low <= penguin[column] <= high:
                notes.append({"field": column, "kind": "out_of_range",
                              "message": f"{column} {penguin[column]:g} is outside the range the model was trained "
                                         f"on ({low:g} to {high:g}), so this prediction is less reliable"})
        if penguin.get("sex") is None:
            notes.append({"field": "sex", "kind": "missing",
                          "message": "sex was not given, so the model treated it as unknown"})
        return notes
