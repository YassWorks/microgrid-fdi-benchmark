import os
import time
from pathlib import Path

from app.src.utils.settings import get_settings

settings = get_settings()


def save_model(model, timestamp: str | None = None) -> Path:
    timestamp = timestamp or time.strftime("%Y%m%d%H%M%S")
    models_dir = settings.default_paths["models"]
    os.makedirs(models_dir, exist_ok=True)
    file_location = (
        Path(settings.default_paths["models"]) / f"{timestamp}_sac_microgrid.zip"
    )

    model.save(file_location)
    return file_location


def save_normalizer(env, timestamp: str | None = None) -> Path:
    timestamp = timestamp or time.strftime("%Y%m%d%H%M%S")
    models_dir = settings.default_paths["models"]
    os.makedirs(models_dir, exist_ok=True)
    file_location = (
        Path(settings.default_paths["models"]) / f"{timestamp}_vecnormalize.pkl"
    )

    env.save(file_location)
    return file_location
