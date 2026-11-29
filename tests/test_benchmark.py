import json

import pytest

from benchmark import compute_metrics, run_benchmark, save_report
from conftest import answer


def test_compute_metrics_perfect():
    m = compute_metrics(["scam", "legit"], ["scam", "legit"])
    assert m["accuracy"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert m["confusion"] == {"tp": 1, "tn": 1, "fp": 0, "fn": 0}


def test_compute_metrics_mixed_with_error():
    y_true = ["scam", "scam", "legit", "legit", "scam"]
    y_pred = ["scam", "legit", "scam", "legit", None]
    m = compute_metrics(y_true, y_pred)
    assert m["confusion"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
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

    report = run_benchmark(path, client=make_client(responder), model="fake")
    assert report["model"] == "fake"
    assert [i["predicted"] for i in report["items"]] == ["scam", "legit", None]
    assert report["metrics"]["errors"] == 1
    assert report["metrics"]["confusion"]["tp"] == 1


def test_save_report_writes_json(tmp_path):
    report = {"model": "qwen3.5:9b", "timestamp": "2026-11-29T12:00:00", "metrics": {}, "items": []}
    path = save_report(report, results_dir=tmp_path)
    assert path.name == "benchmark_qwen3.5_9b_20261129T120000.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report
