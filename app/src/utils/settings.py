from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings management."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"

    cache_dir: str = ".cache"
    models_dir: str = "models"

    default_paths: dict[str, str] = {
        "logs": f"{cache_dir}/logs",
        "models": models_dir,
        "tensorboard": f"{cache_dir}/tensorboard",
    }

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in ("prod", "production")

    default_total_timesteps: int = 100000
    default_smoothing_alpha: float = 0.7


@lru_cache
def get_settings() -> Settings:
    return Settings()
