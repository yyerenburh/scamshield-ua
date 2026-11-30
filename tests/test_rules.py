import pytest

from classifier import Classification
from resources import OfficialResources
from rules import apply_rules, risk_signals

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


@pytest.mark.parametrize("label", ["legit", "verify"])
def test_never_changes_non_scam(label):
    result = Classification(label=label, confidence=0.5, reason="r")
    assert apply_rules("Зимова підтримка зараховано", result, RES) is result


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
