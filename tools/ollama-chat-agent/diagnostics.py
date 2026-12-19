"""Non-sensitive rotating diagnostics for a project agent runtime."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class ClosingRotatingFileHandler(RotatingFileHandler):
    """Release the Windows file handle after every record."""

    def emit(self, record):
        try:
            super().emit(record)
        finally:
            self.close()


def project_logger(project: Path) -> logging.Logger:
    resolved = project.resolve()
    name = f"ollama_agent.{hash(str(resolved).casefold())}"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        log_directory = resolved / ".ollama-agent" / "logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        handler = ClosingRotatingFileHandler(
            log_directory / "app.log",
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
            delay=True,
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger
