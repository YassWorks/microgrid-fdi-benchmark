import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings management."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = os.getenv("ENV", "development").lower()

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

    redis_password: str | None = None
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    
    default_total_timesteps: int = 100000
    default_smoothing_alpha: float = 0.7

    @property
    def redis_url(self) -> str:
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
