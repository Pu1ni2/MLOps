"""
The API's settings, read from environment variables when it starts (docker-compose.yaml can set them).

    MODEL_DIR   the folder with model.skops and model_card.json (default: models/ in the lab folder, /app/models in the image)
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from penguin_api.data import LAB_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(frozen=True)

    model_dir: Path = LAB_DIR / "models"
