"""Append-only JSONL log of user feedback on generated answers."""

import json
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import FeedbackRequest


def append_feedback(log_path: Path, feedback: FeedbackRequest) -> None:
    record = {"timestamp": datetime.now(UTC).isoformat(), **feedback.model_dump()}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
