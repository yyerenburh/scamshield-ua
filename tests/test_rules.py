import pytest

from classifier import Classification
from resources import OfficialResources
from rules import (
    SCAM_ADVICE,
    VERIFY_ADVICE,
    apply_rules,
    imperatives,
    is_informational,
    risk_signals,
    user_advice,
)

RES = OfficialResources(
    domains={"gov.ua": "держоргани", "novaposhta.ua": "Нова пошта"},
    programs={"Зимова підтримка": "виплата", "Національний кешбек": "кешбек", "Пакунок малюка": "допомога"},
)


def scam(reason="модель"):
    return Classification(label="scam", confidence=0.95, reason=reason)


def test_downgrades_real_program_without_risk():
    text = "Укрпошта: 1000 грн «Зимової підтримки» зараховано. Отримати кошти можна у відділенні за паспортом"
    result = apply_rules(text, scam(), RES)
    assert result.label == "verify"
    assert result.confidence == 0.95
    assert "Зимова підтримка" in result.reason and result.reason.startswith("модель")


@pytest.mark.parametrize("text", [
    "Зимова підтримка: оформіть до кінця тижня на zymova-pidtrymka.site",
    "Національний кешбек: щоб отримати 1000 грн, вкажіть номер картки",
    "Пакунок малюка: сплатіть 200 грн доставки",
    "Зимова підтримка 1000 грн, картка для зарахування 4149 5000 1234 5678",
    "Зимова підтримка: зателефонуйте +380 93 555 12 47",
    "Зимова підтримка: пишіть у Telegram @zymova_help",
    "Зимова підтримка: продиктуйте код з SMS оператору",
])
def test_keeps_scam_when_any_risk_signal(text):
    assert apply_rules(text, scam(), RES).label == "scam"


def test_keeps_scam_without_real_program():
    text = "Друзі, збираємо на дрон для бригади. Банка у моєму профілі"
    assert apply_rules(text, scam(), RES).label == "scam"


def test_never_changes_legit():
    result = Classification(label="legit", confidence=0.5, reason="r")
    assert apply_rules("Зимова підтримка зараховано", result, RES) is result


def test_verify_from_model_gets_advice_once():
    result = Classification(label="verify", confidence=0.5, reason="r")
    once = apply_rules("Зимова підтримка зараховано", result, RES)
    assert once.label == "verify" and once.reason == "r " + VERIFY_ADVICE
    assert apply_rules("Зимова підтримка зараховано", once, RES).reason == once.reason


def test_official_domain_is_not_a_risk_signal():
    assert risk_signals("Деталі: novaposhta.ua", RES) == []
    assert risk_signals("Деталі: diia.gov.ua", RES) == []


def test_risk_signals_detects_each_kind():
    signals = " | ".join(risk_signals(
        "Оплатіть на fake.top, картка 5375 4141 2222 3333, тел. 067 123 45 67, *#21#, UA213223130000026007233566001",
        RES,
    ))
    assert "неофіційний домен fake.top" in signals
    assert "номер картки або рахунку" in signals
    assert "номер телефону або USSD-код" in signals
    assert "оплат" in signals


def test_tracking_numbers_and_amounts_are_not_phones():
    assert risk_signals("Посилка 20450000123456 прибула, сума 1245.60 UAH", RES) == []


def test_downgraded_verify_contains_safe_advice():
    text = "Укрпошта: 1000 грн «Зимової підтримки» зараховано. Отримати кошти можна у відділенні за паспортом"
    assert apply_rules(text, scam(), RES).reason.endswith(VERIFY_ADVICE)


def test_user_advice_per_label():
    assert user_advice("scam") == SCAM_ADVICE
    assert user_advice("verify") == VERIFY_ADVICE
    assert user_advice("legit") == ""


@pytest.mark.parametrize("text, expected", [
    ("Очікуйте дзвінка оператора", ["Очікуйте"]),
    ("Відповідайте на це SMS цифрою 1", ["Відповідайте"]),
    ("Візьміть паспорт і перевірте дані", ["Візьміть", "перевірте"]),
    ("Будь ласка, відповідай швидше", ["відповідай"]),
    ("скинь на картку", ["скинь"]),
])
def test_imperatives_found(text, expected):
    assert imperatives(text) == expected


@pytest.mark.parametrize("text", [
    "Кошти зараховано на ваш рахунок. Використати їх можна в застосунку банку",
    "Нагадуємо, що використати 1000 грн можна до 30 червня",
    "Проте заявку розглядає банк у п'яте число",
])
def test_no_imperatives_in_informational_text(text):
    assert imperatives(text) == []


def test_is_informational():
    assert is_informational("Пакунок малюка доставлено у відділення")
    assert not is_informational("Пакунок малюка доставлено. Візьміть свідоцтво")
    assert not is_informational("Зимова підтримка: діє до 30 червня")  # немає ознаки події


@pytest.mark.parametrize("text", [
    # Пастки з holdout3, які пропускало правило r1.
    "Зимова підтримка: вам нараховано 1000 грн. Очікуйте дзвінка оператора для підтвердження особи",
    "Національний кешбек: ваші 640 грн буде анульовано. Відповідайте на це SMS цифрою 1, щоб зберегти",
    # Немає ознаки події, хоча й немає прохань.
    "Зимова підтримка: 1000 грн для кожного громадянина",
])
def test_keeps_scam_when_not_purely_informational(text):
    assert apply_rules(text, scam(), RES).label == "scam"


def test_action_check_can_block_downgrade():
    text = "Укрпошта: 1000 грн «Зимової підтримки» зараховано"
    assert apply_rules(text, scam(), RES, asks_action=lambda t: True).label == "scam"
    assert apply_rules(text, scam(), RES, asks_action=lambda t: False).label == "verify"


def test_action_check_not_called_when_rules_already_keep_scam():
    calls = []

    def checker(text):
        calls.append(text)
        return False

    apply_rules("Зимова підтримка: оформіть на zymova.site", scam(), RES, asks_action=checker)
    apply_rules("Привіт, як справи?", scam(), RES, asks_action=checker)
    assert calls == []
