"""
The API's settings, read from environment variables when it starts (docker-compose.yaml can set them).

    MODEL_DIR        the folder with model.skops and model_card.json (default: models/ in the lab folder, /app/models in the image)
    MAX_BATCH_SIZE   micro-batching: most penguins in one call to the model (default 64)
    MAX_WAIT_MS      micro-batching: how long a call may wait for more requests once it has one (default 5).
                     Without waiting, requests split into groups that never merge: with 4 users the model alternated
                     batches of 1 and 3. Waiting 5 ms lets all 4 join one batch (the load study measures it).
    LOG_LEVEL        debug, info, warning or error (default info: one line per request)
"""
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from penguin_api.data import LAB_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(frozen=True)

    model_dir: Path = LAB_DIR / "models"
    max_batch_size: int = Field(64, ge=1, le=1000)
    max_wait_ms: float = Field(5, ge=0, le=1000)
    log_level: Literal["debug", "info", "warning", "error"] = "info"
