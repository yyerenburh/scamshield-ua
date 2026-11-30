"""Бенчмарк класифікатора на датасеті; результати зберігаються в results/."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from classifier import DEFAULT_MODEL, DEFAULT_PROMPT_VERSION, ChatClient, Classification, ClassificationError, classify
from dataset import DEFAULT_DATASET, load_messages
from resources import load_resources
from rules import apply_rules

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def compute_metrics(y_true: list[str], y_pred: list[str | None]) -> dict:
    """Рахує метрики; клас scam вважається позитивним. None — помилка класифікації.

    verify рахується окремо: для шахрайського повідомлення це м'яке попередження
    (scam_verify), для легітимного — зайва перевірка (legit_verify), а не хибна тривога.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("списки різної довжини")
    pairs = list(zip(y_true, y_pred))
    tp = pairs.count(("scam", "scam"))
    fn = pairs.count(("scam", "legit"))
    scam_verify = pairs.count(("scam", "verify"))
    tn = pairs.count(("legit", "legit"))
    fp = pairs.count(("legit", "scam"))
    legit_verify = pairs.count(("legit", "verify"))
    errors = sum(p is None for p in y_pred)
    total = len(y_true)
    scam_total = tp + fn + scam_verify
    legit_total = tn + fp + legit_verify
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / scam_total if scam_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        # Частка шахрайських, щодо яких користувача попереджено (scam або verify).
        "warned_recall": (tp + scam_verify) / scam_total if scam_total else 0.0,
        # Частка легітимних, позначених як scam.
        "false_alarm_rate": fp / legit_total if legit_total else 0.0,
        "verify_rate": (scam_verify + legit_verify) / total if total else 0.0,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
                      "scam_verify": scam_verify, "legit_verify": legit_verify},
        "errors": errors,
    }


def run_benchmark(
    dataset_path: Path | str,
    client: ChatClient | None = None,
    model: str = DEFAULT_MODEL,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    rules: bool = False,
) -> dict:
    """Класифікує всі повідомлення датасету і повертає звіт; rules — застосувати шар правил."""
    messages = load_messages(dataset_path)
    items = []
    start = time.perf_counter()
    for msg in messages:
        t0 = time.perf_counter()
        try:
            result = classify(msg.text, client=client, model=model, prompt_version=prompt_version)
            if rules:
                result = apply_rules(msg.text, result, load_resources())
            pred, confidence, reason = result.label, result.confidence, result.reason
        except ClassificationError as exc:
            pred, confidence, reason = None, None, str(exc)
        items.append({
            "text": msg.text,
            "source": msg.source,
            "label": msg.label,
            "predicted": pred,
            "confidence": confidence,
            "reason": reason,
            "seconds": round(time.perf_counter() - t0, 3),
        })
    return {
        "model": model,
        "prompt_version": prompt_version,
        "rules": rules,
        "dataset": str(dataset_path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seconds_total": round(time.perf_counter() - start, 2),
        "metrics": compute_metrics([i["label"] for i in items], [i["predicted"] for i in items]),
        "items": items,
    }


def rescore_report(report: dict) -> dict:
    """Застосовує шар правил до збереженого звіту без повторного запуску моделі."""
    if report.get("rules"):
        raise ValueError("правила до цього звіту вже застосовано")
    resources = load_resources()
    items = []
    for item in report["items"]:
        new = dict(item)
        if item["predicted"] is not None:
            result = Classification(label=item["predicted"], confidence=item["confidence"], reason=item["reason"])
            result = apply_rules(item["text"], result, resources)
            new.update(predicted=result.label, reason=result.reason)
        items.append(new)
    rescored = {**report, "rules": True, "rescored_from": report["timestamp"], "items": items}
    rescored["metrics"] = compute_metrics([i["label"] for i in items], [i["predicted"] for i in items])
    return rescored


def save_report(report: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Зберігає звіт у JSON; назва містить модель і час запуску."""
    results_dir.mkdir(parents=True, exist_ok=True)
    safe_model = report["model"].replace(":", "_").replace("/", "_")
    stamp = report["timestamp"].replace(":", "").replace("-", "")
    dataset = Path(report.get("dataset", "data")).stem
    prompt = report.get("prompt_version", "unknown") + ("-rules" if report.get("rules") else "")
    path = results_dir / f"benchmark_{safe_model}_{prompt}_{dataset}_{stamp}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк ScamShield UA")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, help="версія промпту (v1–v5)")
    parser.add_argument("--rules", action="store_true", help="застосувати шар правил (src/rules.py)")
    parser.add_argument("--rescore", metavar="REPORT", help="застосувати правила до збереженого звіту без моделі")
    args = parser.parse_args()

    if args.rescore:
        report = rescore_report(json.loads(Path(args.rescore).read_text(encoding="utf-8")))
    else:
        report = run_benchmark(args.dataset, model=args.model, prompt_version=args.prompt, rules=args.rules)
    path = save_report(report)
    m = report["metrics"]
    rules_note = " + правила" if report.get("rules") else ""
    print(f"Модель: {report['model']}, промпт: {report['prompt_version']}{rules_note}, час: {report['seconds_total']} с")
    print(f"accuracy={m['accuracy']:.3f} precision={m['precision']:.3f} "
          f"recall={m['recall']:.3f} f1={m['f1']:.3f} errors={m['errors']}")
    print(f"warned_recall={m['warned_recall']:.3f} false_alarm_rate={m['false_alarm_rate']:.3f} "
          f"verify_rate={m['verify_rate']:.3f}")
    print(f"confusion: {m['confusion']}")
    for item in report["items"]:
        if item["predicted"] != item["label"]:
            mark = "~" if item["predicted"] == "verify" else "✗"
            print(f"  {mark} [{item['label']}→{item['predicted']}] {item['text'][:80]}")
    print(f"Звіт: {path}")


if __name__ == "__main__":
    main()
