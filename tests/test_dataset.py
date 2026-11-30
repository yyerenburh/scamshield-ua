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


def test_hard_cases_dataset_is_balanced_and_separate():
    hard = load_messages(DEFAULT_DATASET.parent / "hard_cases.csv")
    assert Counter(m.label for m in hard) == {"scam": 22, "legit": 22}
    assert len({m.text for m in hard}) == len(hard)
    main_texts = {m.text for m in load_messages(DEFAULT_DATASET)}
    assert not main_texts & {m.text for m in hard}


def test_holdout_dataset_is_balanced_and_separate():
    holdout = load_messages(DEFAULT_DATASET.parent / "holdout.csv")
    assert Counter(m.label for m in holdout) == {"scam": 17, "legit": 17}
    assert len({m.text for m in holdout}) == len(holdout)
    other = {m.text for name in ("messages.csv", "hard_cases.csv")
             for m in load_messages(DEFAULT_DATASET.parent / name)}
    assert not other & {m.text for m in holdout}


def test_holdout2_dataset_is_balanced_and_separate():
    holdout2 = load_messages(DEFAULT_DATASET.parent / "holdout2.csv")
    assert Counter(m.label for m in holdout2) == {"scam": 16, "legit": 16}
    assert len({m.text for m in holdout2}) == len(holdout2)
    other = {m.text for name in ("messages.csv", "hard_cases.csv", "holdout.csv")
             for m in load_messages(DEFAULT_DATASET.parent / name)}
    assert not other & {m.text for m in holdout2}


def test_holdout3_dataset_is_balanced_and_separate():
    holdout3 = load_messages(DEFAULT_DATASET.parent / "holdout3.csv")
    assert Counter(m.label for m in holdout3) == {"scam": 16, "legit": 16}
    assert len({m.text for m in holdout3}) == len(holdout3)
    other = {m.text for name in ("messages.csv", "hard_cases.csv", "holdout.csv", "holdout2.csv")
             for m in load_messages(DEFAULT_DATASET.parent / name)}
    assert not other & {m.text for m in holdout3}
