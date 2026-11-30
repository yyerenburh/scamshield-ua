"""Детермінований шар правил поверх відповіді моделі.

Правило лише знижує `scam` до `verify` і лише тоді, коли в повідомленні немає жодної ознаки
ризику. Будь-який сумнів залишає `scam`: пропустити шахрайство гірше, ніж зайва тривога.
Посилання не відкриваються: домени тільки витягуються з тексту.
"""

import re

from classifier import Classification
from resources import OfficialResources, extract_domains, find_programs, official_owner

# 16 цифр картки групами (з пробілами чи дефісами) або підряд; IBAN України.
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
IBAN_RE = re.compile(r"\bUA\d{27}\b", re.IGNORECASE)
# Українські мобільні номери (+380…, 0XX…) і USSD-коди на кшталт *#21#.
PHONE_RE = re.compile(r"(?<![\d+])(?:\+?38\s?)?\(?0\s?\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
USSD_RE = re.compile(r"[*#]\d+[*#\d]*#")
HANDLE_RE = re.compile(r"(?<!\w)@\w{3,}")
# Основи слів, що означають прохання заплатити, переказати чи передати дані.
RISKY_STEMS = (
    "сплат", "оплат", "оплач", "переказ", "перекаж", "перевед", "переведі", "скин", "кинь", "киньте",
    "внес", "комісі", "збір", "депозит", "податок", "мито", "штраф",
    "код", "cvv", "cvc", "пароль", "реквізит", "дані картк", "номер картк", "даних картк",
    "посилан", "перейд", "переход", "зателефон", "подзвон", "авториз", "увійд", "завантаж",
)


def risk_signals(text: str, resources: OfficialResources) -> list[str]:
    """Перелік ознак ризику в повідомленні (порожній — ризику не знайдено)."""
    signals = []
    lowered = text.lower()
    for domain in extract_domains(text):
        if official_owner(domain, resources) is None:
            signals.append(f"неофіційний домен {domain}")
    if CARD_RE.search(text) or IBAN_RE.search(text):
        signals.append("номер картки або рахунку")
    if PHONE_RE.search(text) or USSD_RE.search(text):
        signals.append("номер телефону або USSD-код")
    if HANDLE_RE.search(text):
        signals.append("контакт у месенджері")
    stems = [stem for stem in RISKY_STEMS if stem in lowered]
    if stems:
        signals.append("прохання/дія: " + ", ".join(stems))
    return signals


def apply_rules(text: str, result: Classification, resources: OfficialResources) -> Classification:
    """Знижує scam до verify для повідомлень про справжні програми без ознак ризику."""
    if result.label != "scam":
        return result
    programs = find_programs(text, resources)
    if not programs or risk_signals(text, resources):
        return result
    reason = (
        f"{result.reason} [Правило: згадано справжню програму ({', '.join(programs)}), "
        "немає посилань, реквізитів чи прохань — перевірте в офіційному застосунку.]"
    )
    return Classification(label="verify", confidence=result.confidence, reason=reason)
