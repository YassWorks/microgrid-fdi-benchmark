from functools import lru_cache
from pathlib import Path
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings management."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    
    app_env: str = os.getenv("ENV", "development").lower()

    prefix: str = "/app/.cache/microgrid"

    default_paths: dict[str, str] = {
        "logs": str(Path(f"{prefix}/logs").expanduser()),
    }

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in ("prod", "production")

    redis_password: str | None = None
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0

    redis_url: str = f"redis://{redis_password}@{redis_host}:{redis_port}/{redis_db}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
