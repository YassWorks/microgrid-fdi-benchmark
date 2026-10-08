import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from app.src.utils.settings import get_settings

settings = get_settings()


class Logger:
    """Centralized logger management for the application."""

    _loggers: ClassVar[dict[str, logging.Logger]] = {}
    _log_dir = None

    @classmethod
    def _get_log_dir(cls) -> Path:
        """Get or create the logs directory from settings.default_paths["logs"]."""
        if cls._log_dir is None:
            cls._log_dir = Path(settings.default_paths["logs"])
            os.makedirs(cls._log_dir, exist_ok=True)
        return cls._log_dir

    @classmethod
    def _get_log_file(cls) -> Path:
        """Get today's log file path."""
        log_dir = cls._get_log_dir()
        today = datetime.now().astimezone().strftime("%Y-%m-%d")
        os.makedirs(log_dir, exist_ok=True)
        return log_dir / f"{today}.log"

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger with the specified name.

        Args:
            name: Logger name (typically module name)

        Returns:
            Configured logger instance
        """
        if name in cls._loggers:
            return cls._loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)

        logger.handlers.clear()

        # timestamp - [LEVEL] => message
        formatter = logging.Formatter(
            fmt="%(asctime)s - [%(levelname)s] => %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if settings.is_production:
            try:
                log_file = cls._get_log_file()
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
                file_handler.setLevel(logging.DEBUG)
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Could not create file handler: {e}")

        logger.propagate = False

        cls._loggers[name] = logger
        return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Logger name (use __name__ for automatic module naming)

    Returns:
        Configured logger instance
    """
    return Logger.get_logger(name)
