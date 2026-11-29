"""
The API's contract: what a request must contain and what a response contains. FastAPI checks every request
against these classes (a request that breaks a rule gets a 422 error naming the field) and builds /docs from them.

The measurements get two levels of checks:
  - Impossible values (zero, negative, or far beyond any penguin of these species) are rejected here, with a 422 error.
  - Unusual values (possible, but outside the range the model was trained on) are answered, and the response carries
    a warning (see model.py). The model card (GET /v1/model) shows the training ranges.
"""
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_PENGUINS_PER_REQUEST = 1000


class Island(str, Enum):
    Biscoe = "Biscoe"
    Dream = "Dream"
    Torgersen = "Torgersen"


class Sex(str, Enum):
    female = "female"
    male = "male"


class Species(str, Enum):
    Adelie = "Adelie"
    Chinstrap = "Chinstrap"
    Gentoo = "Gentoo"


def measurement(description, limit):
    """A measurement in a request: a number above 0 and at most `limit` (no penguin of these species comes close)."""
    return Field(gt=0, le=limit, allow_inf_nan=False, description=f"{description}. Above 0 and at most {limit:,}.")


GENTOO = {"bill_length_mm": 46.4, "bill_depth_mm": 15.0, "flipper_length_mm": 216, "body_mass_g": 4700,
          "island": "Biscoe", "sex": "female"}


class Penguin(BaseModel):
    """One penguin's measurements. Unknown fields are rejected, so a misspelled field name can't be silently ignored."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [GENTOO]})

    bill_length_mm: Annotated[float, measurement("Bill (culmen) length, in millimetres", 100)]
    bill_depth_mm: Annotated[float, measurement("Bill (culmen) depth, in millimetres", 50)]
    flipper_length_mm: Annotated[float, measurement("Flipper length, in millimetres", 300)]
    body_mass_g: Annotated[float, measurement("Body mass, in grams", 10_000)]
    island: Island = Field(description="The island where the penguin was seen")
    sex: Sex | None = Field(None, description="Leave it out (or send null) if it isn't known: "
                                              "the model then treats it as unknown")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    penguins: list[Penguin] = Field(min_length=1, max_length=MAX_PENGUINS_PER_REQUEST,
                                    description=f"1 to {MAX_PENGUINS_PER_REQUEST:,} penguins")


class Prediction(BaseModel):
    species: Species = Field(description="The most likely species")
    probabilities: dict[Species, float] = Field(description="The chance of each species (they add up to 1)")
    warnings: list[str] = Field(description="Anything to know about this prediction, e.g. a measurement outside "
                                            "the training range. Empty when there is nothing to report.")


class PredictResponse(Prediction):
    model_version: str = Field(description="The version of the model that answered (also in the X-Model-Version header)")
    request_id: str = Field(description="This request's ID (also in the X-Request-ID header)")


class BatchResponse(BaseModel):
    predictions: list[Prediction] = Field(description="One prediction per penguin, in the order they were sent")
    model_version: str
    request_id: str


class Health(BaseModel):
    status: Literal["ok"]


class Ready(BaseModel):
    status: Literal["ready"]
    model_version: str


class FieldError(BaseModel):
    field: str = Field(description="Where the problem is, e.g. body_mass_g or penguins.2.island")
    message: str


class Problem(BaseModel):
    """Every error has this shape (RFC 9457 problem details), sent as application/problem+json."""
    type: str = Field("about:blank", description="about:blank: the title is the HTTP status's name")
    title: str = Field(description="The HTTP status's name, e.g. Unprocessable Content")
    status: int
    detail: str = Field(description="What went wrong, in plain words")
    request_id: str = Field(description="Quote it when reporting a problem: it finds the request in the logs")
    errors: list[FieldError] | None = Field(None, description="For an invalid request: each field that broke a rule")


# Examples for the /docs page, where "Try it out" can send them
PREDICT_EXAMPLES = {
    "gentoo": {"summary": "A Gentoo penguin", "value": GENTOO},
    "adelie": {"summary": "An Adelie penguin",
               "value": {"bill_length_mm": 41.5, "bill_depth_mm": 18.5, "flipper_length_mm": 201,
                         "body_mass_g": 4000, "island": "Dream", "sex": "male"}},
    "chinstrap": {"summary": "A Chinstrap penguin",
                  "value": {"bill_length_mm": 49.5, "bill_depth_mm": 19.0, "flipper_length_mm": 200,
                            "body_mass_g": 3800, "island": "Dream", "sex": "male"}},
    "sex_unknown": {"summary": "Sex not recorded (answered, with a note)",
                    "value": {"bill_length_mm": 44.5, "bill_depth_mm": 15.7, "flipper_length_mm": 217,
                              "body_mass_g": 4875, "island": "Biscoe"}},
    "unusual": {"summary": "An unusually heavy penguin (answered, with a warning)",
                "value": {**GENTOO, "body_mass_g": 6800}},
    "invalid": {"summary": "Invalid: a negative weight and an unknown island (rejected with 422)",
                "value": {**GENTOO, "body_mass_g": -4700, "island": "Mars"}},
    "misspelled": {"summary": "Invalid: a misspelled field name (rejected with 422)",
                   "value": {"bill_length_mm": 46.4, "bill_depth_mm": 15.0, "flipper_lenght_mm": 216,
                             "body_mass_g": 4700, "island": "Biscoe", "sex": "female"}},
}

BATCH_EXAMPLES = {
    "three": {"summary": "Three penguins, one without its sex",
              "value": {"penguins": [PREDICT_EXAMPLES[name]["value"] for name in ("adelie", "chinstrap", "sex_unknown")]}},
}
