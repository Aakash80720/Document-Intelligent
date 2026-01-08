"""
Centralized logging configuration.
"""

import logging
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ai_agent.config.settings import get_settings


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for console."""

    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors."""
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


class Logger:
    """Centralized logger for the application."""

    _instances: dict = {}

    def __new__(cls, name: str = "document_intelligence"):
        """Singleton pattern per logger name."""
        if name not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[name] = instance
        return cls._instances[name]

    def __init__(self, name: str = "document_intelligence"):
        """Initialize logger."""
        if hasattr(self, "_initialized"):
            return
        
        self._initialized = True
        self.name = name
        self.settings = get_settings()
        self.logger = logging.getLogger(name)
        self._setup_logger()

    def _setup_logger(self) -> None:
        """Configure the logger."""
        self.logger.setLevel(getattr(logging, self.settings.log_level.upper()))
        self.logger.handlers.clear()

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        
        console_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        if self.settings.debug:
            console_handler.setFormatter(ColoredFormatter(console_format))
        else:
            console_handler.setFormatter(logging.Formatter(console_format))
        
        self.logger.addHandler(console_handler)

        # File handler (for production)
        if self.settings.app_env == "production":
            self._add_file_handler()

    def _add_file_handler(self) -> None:
        """Add file handler for production logging."""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"{self.name}_{datetime.now().strftime('%Y%m%d')}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_format = "%(asctime)s | %(levelname)s | %(name)s | %(module)s:%(lineno)d | %(message)s"
        file_handler.setFormatter(logging.Formatter(file_format))
        
        self.logger.addHandler(file_handler)

    def debug(self, message: str, **kwargs) -> None:
        """Log debug message."""
        self.logger.debug(message, extra=kwargs)

    def info(self, message: str, **kwargs) -> None:
        """Log info message."""
        self.logger.info(message, extra=kwargs)

    def warning(self, message: str, **kwargs) -> None:
        """Log warning message."""
        self.logger.warning(message, extra=kwargs)

    def error(self, message: str, exc_info: bool = False, **kwargs) -> None:
        """Log error message."""
        self.logger.error(message, exc_info=exc_info, extra=kwargs)

    def critical(self, message: str, exc_info: bool = True, **kwargs) -> None:
        """Log critical message."""
        self.logger.critical(message, exc_info=exc_info, extra=kwargs)

    def exception(self, message: str, **kwargs) -> None:
        """Log exception with traceback."""
        self.logger.exception(message, extra=kwargs)


@lru_cache
def get_logger(name: str = "document_intelligence") -> Logger:
    """Get cached logger instance."""
    return Logger(name)


# Convenience function for quick access
def log() -> Logger:
    """Get default logger instance."""
    return get_logger()
