"""The log of the api and of the worker: one line for one message."""
from __future__ import annotations

import logging


def log_lines() -> None:
    """Does nothing when somebody has set up the log already, as pytest does."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
