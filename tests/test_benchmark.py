import json

import pytest

from benchmark import compute_metrics, run_benchmark, save_report
from classifier import PROMPTS
from conftest import answer


def test_compute_metrics_perfect():
    m = compute_metrics(["scam", "legit"], ["scam", "legit"])
    assert m["accuracy"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert m["confusion"] == {"tp": 1, "tn": 1, "fp": 0, "fn": 0, "scam_verify": 0, "legit_verify": 0}


def test_compute_metrics_mixed_with_error():
    y_true = ["scam", "scam", "legit", "legit", "scam"]
    y_pred = ["scam", "legit", "scam", "legit", None]
    m = compute_metrics(y_true, y_pred)
    assert m["confusion"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1, "scam_verify": 0, "legit_verify": 0}
    assert m["errors"] == 1
    assert m["accuracy"] == pytest.approx(2 / 5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_compute_metrics_no_positive_predictions():
    m = compute_metrics(["legit"], ["legit"])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_compute_metrics_length_mismatch():
    with pytest.raises(ValueError):
        compute_metrics(["scam"], [])


def test_run_benchmark_with_fake_client(tmp_csv, make_client):
    path = tmp_csv(
        'text,label,source\n'
        '"Введіть CVV: x.com",scam,synthetic\n'
        '"Привіт",legit,synthetic\n'
        '"Зламана відповідь",legit,synthetic\n'
    )

    def responder(kwargs):
        text = kwargs["messages"][1]["content"]
        if "CVV" in text:
            return answer("scam")
        if "Привіт" in text:
            return answer("legit")
        return "не json"

    client = make_client(responder)
    report = run_benchmark(path, client=client, model="fake", prompt_version="v2")
    assert report["model"] == "fake"
    assert report["prompt_version"] == "v2"
    assert all(call["messages"][0]["content"] == PROMPTS["v2"] for call in client.calls)
    assert [i["predicted"] for i in report["items"]] == ["scam", "legit", None]
    assert report["metrics"]["errors"] == 1
    assert report["metrics"]["confusion"]["tp"] == 1


def test_save_report_writes_json(tmp_path):
    report = {"model": "qwen3.5:9b", "prompt_version": "v2", "dataset": "data/hard_cases.csv",
              "timestamp": "2026-11-29T12:00:00", "metrics": {}, "items": []}
    path = save_report(report, results_dir=tmp_path)
    assert path.name == "benchmark_qwen3.5_9b_v2_hard_cases_20261129T120000.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_compute_metrics_with_verify():
    y_true = ["scam", "scam", "scam", "scam", "legit", "legit", "legit", "legit"]
    y_pred = ["scam", "scam", "verify", "legit", "legit", "legit", "verify", "scam"]
    m = compute_metrics(y_true, y_pred)
    assert m["confusion"] == {"tp": 2, "tn": 2, "fp": 1, "fn": 1, "scam_verify": 1, "legit_verify": 1}
    assert m["recall"] == pytest.approx(2 / 4)
    assert m["warned_recall"] == pytest.approx(3 / 4)
    assert m["false_alarm_rate"] == pytest.approx(1 / 4)
    assert m["verify_rate"] == pytest.approx(2 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 8)


def test_rescore_report_applies_rules_without_model():
    from benchmark import rescore_report
    report = {
        "model": "m", "prompt_version": "v3", "dataset": "d.csv", "timestamp": "2026-11-30T10:00:00",
        "items": [
            {"text": "Укрпошта: 1000 грн «Зимової підтримки» зараховано", "label": "legit",
             "predicted": "scam", "confidence": 0.9, "reason": "r"},
            {"text": "Зимова підтримка: оформіть на zymova.site", "label": "scam",
             "predicted": "scam", "confidence": 0.9, "reason": "r"},
            {"text": "Зламана відповідь", "label": "legit", "predicted": None, "confidence": None, "reason": "e"},
        ],
    }
    rescored = rescore_report(report)
    assert [i["predicted"] for i in rescored["items"]] == ["verify", "scam", None]
    assert rescored["rules"] == "r2" and rescored["rescored_from"] == "2026-11-30T10:00:00"
    assert rescored["metrics"]["confusion"]["legit_verify"] == 1
    assert report["items"][0]["predicted"] == "scam"  # оригінал не змінено
    with pytest.raises(ValueError):
        rescore_report(rescored)


def test_run_benchmark_with_rules(tmp_csv, make_client):
    path = tmp_csv('text,label,source\n"Дія: «Зимову підтримку» зараховано",legit,synthetic\n')
    report = run_benchmark(path, client=make_client(lambda kwargs: answer("scam")), rules=True)
    assert report["rules"] == "r2"
    assert report["items"][0]["predicted"] == "verify"


def test_save_report_marks_rules(tmp_path):
    report = {"model": "m", "prompt_version": "v3", "rules": True, "dataset": "x/holdout.csv",
              "timestamp": "2026-11-30T10:00:00", "metrics": {}, "items": []}
    assert save_report(report, results_dir=tmp_path).name == "benchmark_m_v3-rules_holdout_20261130T100000.json"


def test_save_report_rules_versions(tmp_path):
    base = {"model": "m", "prompt_version": "v3", "dataset": "x/h.csv",
            "timestamp": "2026-11-30T10:00:00", "metrics": {}, "items": []}
    assert save_report({**base, "rules": "r2+check"}, results_dir=tmp_path).name.startswith("benchmark_m_v3-rules-r2-check_h_")
    assert save_report({**base, "rules": False}, results_dir=tmp_path).name.startswith("benchmark_m_v3_h_")


def _action_answer(asks):
    return json.dumps({"asks_action": asks, "action": ""})


def test_run_benchmark_with_action_check(tmp_csv, make_client):
    path = tmp_csv('text,label,source\n"Дія: «Зимову підтримку» зараховано",legit,synthetic\n'
                   '"Привіт, як справи?",legit,synthetic\n')

    def responder(kwargs):
        if "asks_action" in json.dumps(kwargs["format"]):
            return _action_answer(True)
        return answer("scam")

    client = make_client(responder)
    report = run_benchmark(path, client=client, rules=True, action_check=True)
    assert report["rules"] == "r2+check"
    assert report["action_checks"] == 1  # лише кандидат на verify
    assert [i["predicted"] for i in report["items"]] == ["scam", "scam"]


def test_rescore_with_action_check(make_client):
    from benchmark import rescore_report
    report = {"model": "m", "prompt_version": "v3", "dataset": "d.csv", "timestamp": "2026-11-30T10:00:00",
              "items": [{"text": "Дія: «Зимову підтримку» зараховано", "label": "legit",
                         "predicted": "scam", "confidence": 0.9, "reason": "r"}]}
    client = make_client(lambda kwargs: _action_answer(False))
    rescored = rescore_report(report, action_check=True, client=client)
    assert rescored["rules"] == "r2+check" and rescored["action_checks"] == 1
    assert rescored["items"][0]["predicted"] == "verify"


def test_action_checker_is_conservative_on_bad_answer(make_client):
    from benchmark import ActionChecker
    checker = ActionChecker(make_client(lambda kwargs: "не json"), "m")
    assert checker("текст") is True
    assert checker.calls == 1
