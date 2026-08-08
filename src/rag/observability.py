import datetime
import json
import logging
import os
import time
from contextlib import contextmanager

from rag.config import get_settings
from rag.generation import llm


def get_logger(name: str = "rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    return logger


class Tracer:
    def __init__(self, log_file: str | None = None, enabled: bool = True):
        settings = get_settings()
        self.log_file = log_file or settings.log_file
        self.enabled = enabled
        self.events: list[dict] = []
        self.logger = get_logger()
        if self.enabled:
            os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)

    @contextmanager
    def span(self, name: str):
        start = time.perf_counter()
        yield
        duration = round((time.perf_counter() - start) * 1000, 2)
        event = {"stage": name, "duration_ms": duration, "ts": datetime.datetime.now().isoformat()}
        if self.enabled:
            self.events.append(event)
            self.flush([event])
        self.logger.info(f"[{name}] {duration:.1f}ms")

    def note(self, **fields) -> None:
        event = {"stage": "note", "ts": datetime.datetime.now().isoformat(), **fields}
        if self.enabled:
            self.events.append(event)

    def summary(self) -> list[dict]:
        total = sum(event.get("duration_ms", 0) for event in self.events)
        self.logger.info(f"Total pipeline: {total:.1f}ms")
        return self.events

    def flush(self, events: list[dict]) -> None:
        with open(self.log_file, "a") as f:
            for event in events:
                f.write(json.dumps(event) + "\n")