"""Детермінований шар правил поверх відповіді моделі.

Правило лише знижує `scam` до `verify`. Будь-який сумнів залишає `scam`: пропустити
шахрайство гірше, ніж зайва тривога. Посилання не відкриваються: домени тільки
витягуються з тексту.

Версії:
- r1: знижувало, якщо згадано справжню програму і не знайдено жодного ризикового слова
  (чорний список). На holdout3 пропускало шахрайство з новими формулюваннями
  («Очікуйте дзвінка», «Відповідайте на це SMS»).
- r2: додатково вимагає ознак безпечного повідомлення (білий список): подія вже сталася
  («зараховано», «доставлено») і немає жодного дієслова в наказовому способі. Чорний
  список лишився як додатковий фільтр. Опційно — друге питання до моделі (asks_action).
"""

import re
from collections.abc import Callable

from classifier import Classification
from resources import OfficialResources, extract_domains, find_programs, official_owner

RULES_VERSION = "r2"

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

# Наказовий спосіб, множина: «оплатіть», «очікуйте», «відповідайте», «перевірте», «візьміть».
IMPERATIVE_PLURAL_RE = re.compile(
    r"(?<!\w)\w{3,}(?:йте|іть|ьте|[бвгґджзклмнпрстфхцчшщ]те)(?!\w)", re.IGNORECASE
)
# Наказовий спосіб, однина: «очікуй», «відповідай» і поширені короткі форми.
IMPERATIVE_SINGULAR_RE = re.compile(
    r"(?<!\w)(?:\w{3,}(?:уй|ай)|скинь|кинь|глянь|перевір|збережи|напиши|подзвони|віддай|оплати|"
    r"сплати|заплати|переведи|натисни|перейди|зайди|введи|надішли|підтверди|чекай)(?!\w)",
    re.IGNORECASE,
)
# Ознаки суто інформаційного повідомлення: подія вже сталася або йдеться про статус.
INFO_STEMS = (
    "зарахован", "нарахован", "призначен", "прийнят", "доставлен", "оновлен", "розглянут",
    "розглядає", "виконан", "вручен", "надійд", "нагадуємо", "доступн", "готов",
)

SCAM_ADVICE = (
    "Не виконуйте жодних дій з повідомлення: не переходьте за посиланнями, не телефонуйте, "
    "не переказуйте гроші й нікому не повідомляйте коди та дані картки."
)
VERIFY_ADVICE = (
    "Не телефонуйте за номерами з повідомлення, не відповідайте на нього й не переходьте за "
    "посиланнями. Перевірте інформацію самостійно: відкрийте Дію чи застосунок банку або "
    "зверніться за номером з офіційного сайту."
)


def user_advice(label: str) -> str:
    """Безпечна дія для користувача залежно від мітки (для legit — порожньо)."""
    return {"scam": SCAM_ADVICE, "verify": VERIFY_ADVICE}.get(label, "")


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


def imperatives(text: str) -> list[str]:
    """Слова в наказовому способі (будь-яке прохання щось зробити)."""
    return [m.group(0) for m in IMPERATIVE_PLURAL_RE.finditer(text)] + [
        m.group(0) for m in IMPERATIVE_SINGULAR_RE.finditer(text)
    ]


def is_informational(text: str) -> bool:
    """Повідомлення лише інформує: є ознака події чи статусу і немає наказового способу."""
    lowered = text.lower()
    return any(stem in lowered for stem in INFO_STEMS) and not imperatives(text)


def _with_advice(result: Classification) -> Classification:
    advice = user_advice(result.label)
    if result.label != "verify" or advice in result.reason:
        return result
    return Classification(label="verify", confidence=result.confidence, reason=f"{result.reason} {advice}")


def apply_rules(
    text: str,
    result: Classification,
    resources: OfficialResources,
    asks_action: Callable[[str], bool] | None = None,
) -> Classification:
    """Знижує scam до verify лише для суто інформаційних повідомлень про справжні програми.

    asks_action — необов'язкова друга перевірка (наприклад, вузьке питання до моделі):
    якщо вона вважає, що повідомлення просить щось зробити, мітка лишається scam.
    До кожного verify додається порада безпечної дії.
    """
    if result.label != "scam":
        return _with_advice(result)
    programs = find_programs(text, resources)
    if not programs or risk_signals(text, resources) or not is_informational(text):
        return result
    if asks_action is not None and asks_action(text):
        return result
    reason = (
        f"{result.reason} [Правило {RULES_VERSION}: згадано справжню програму ({', '.join(programs)}), "
        "повідомлення лише інформує й нічого не просить.]"
    )
    return _with_advice(Classification(label="verify", confidence=result.confidence, reason=reason))
