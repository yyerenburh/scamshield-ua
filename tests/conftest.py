"""Спільні фікстури: фейковий клієнт Ollama, щоб тести не залежали від моделі."""

import json
from types import SimpleNamespace

import pytest


class FakeClient:
    """Повертає заздалегідь задані відповіді та запам'ятовує виклики."""

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        content = self.responder(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=content))


def answer(label, confidence=0.9, reason="тест"):
    return json.dumps({"label": label, "confidence": confidence, "reason": reason}, ensure_ascii=False)


@pytest.fixture
def make_client():
    return FakeClient


@pytest.fixture
def tmp_csv(tmp_path):
    def _write(content: str):
        path = tmp_path / "messages.csv"
        path.write_text(content, encoding="utf-8")
        return path
    return _write
