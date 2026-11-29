"""Завантаження датасету повідомлень з CSV."""

import csv
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

Label = Literal["scam", "legit"]

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "data" / "messages.csv"


class Message(BaseModel):
    """Один рядок датасету."""

    text: str
    label: Label
    source: str

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("текст повідомлення порожній")
        return value


def load_messages(path: Path | str = DEFAULT_DATASET) -> list[Message]:
    """Читає CSV з колонками text,label,source і валідує кожен рядок."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = ["text", "label", "source"]
        if reader.fieldnames != expected:
            raise ValueError(f"очікувані колонки {expected}, отримано {reader.fieldnames}")
        return [Message(**row) for row in reader]
