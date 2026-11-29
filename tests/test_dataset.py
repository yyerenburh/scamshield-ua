from collections import Counter

import pytest
from pydantic import ValidationError

from dataset import DEFAULT_DATASET, load_messages


def test_load_messages_parses_rows(tmp_csv):
    path = tmp_csv('text,label,source\n"Привіт, як справи?",legit,synthetic\n"Введіть CVV: x.com",scam,reported\n')
    messages = load_messages(path)
    assert [m.label for m in messages] == ["legit", "scam"]
    assert messages[0].text == "Привіт, як справи?"
    assert messages[1].source == "reported"


def test_load_messages_rejects_unknown_label(tmp_csv):
    path = tmp_csv('text,label,source\n"Текст",spam,synthetic\n')
    with pytest.raises(ValidationError):
        load_messages(path)


def test_load_messages_rejects_empty_text(tmp_csv):
    path = tmp_csv('text,label,source\n"   ",legit,synthetic\n')
    with pytest.raises(ValidationError):
        load_messages(path)


def test_load_messages_rejects_wrong_header(tmp_csv):
    path = tmp_csv('message,label\n"Текст",legit\n')
    with pytest.raises(ValueError, match="колонки"):
        load_messages(path)


def test_real_dataset_is_balanced():
    messages = load_messages(DEFAULT_DATASET)
    assert Counter(m.label for m in messages) == {"scam": 15, "legit": 15}
    assert sum(m.source == "reported" for m in messages) == 5
    assert len({m.text for m in messages}) == len(messages)
