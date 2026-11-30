import json

import pytest

from resources import (
    DEFAULT_RESOURCES,
    OfficialResources,
    build_context,
    extract_domains,
    find_programs,
    load_resources,
    official_owner,
)

RES = OfficialResources(
    domains={"gov.ua": "держоргани", "novaposhta.ua": "Нова пошта", "rozetka.com.ua": "Rozetka"},
    programs={"Зимова підтримка": "виплата 1000 грн", "Резерв+": "застосунок", "Національний кешбек": "кешбек"},
)


def test_extract_domains_finds_links_and_ignores_numbers():
    text = "Сума 1245.60 грн, баланс 3.5. Деталі: https://Rozetka.com.ua/orders та nova-dostavka-ua.com."
    assert extract_domains(text) == ["rozetka.com.ua", "nova-dostavka-ua.com"]


def test_extract_domains_unique_and_empty():
    assert extract_domains("x.com і X.COM") == ["x.com"]
    assert extract_domains("Привіт, як справи?") == []


def test_extract_domains_ignores_email_parts_and_handles():
    assert extract_domains("Пишіть у Telegram @likes_job_ua") == []
    assert extract_domains("лист з info@bank.gov.ua") == []


@pytest.mark.parametrize("domain, owner", [
    ("novaposhta.ua", "Нова пошта"),
    ("my.novaposhta.ua", "Нова пошта"),
    ("diia.gov.ua", "держоргани"),
    ("ROZETKA.COM.UA", "Rozetka"),
    ("novaposhta.ua-pay.com", None),
    ("fakenovaposhta.ua", None),
    ("gov.ua.example.com", None),
])
def test_official_owner(domain, owner):
    assert official_owner(domain, RES) == owner


def test_find_programs_handles_inflection():
    assert find_programs("1000 грн «Зимової підтримки» зараховано", RES) == ["Зимова підтримка"]
    assert find_programs("на картку «Національний кешбек»", RES) == ["Національний кешбек"]
    assert find_programs("Резерв+: дані оновлено", RES) == ["Резерв+"]


def test_find_programs_no_false_matches():
    assert find_programs("Зимова куртка зі знижкою, резервний акумулятор", RES) == []


def test_build_context_lists_facts():
    ctx = build_context("Зимова підтримка: оформіть на zymova.site або diia.gov.ua", RES)
    assert "zymova.site: NOT in the list of official domains" in ctx
    assert "diia.gov.ua: official domain of держоргани" in ctx
    assert '"Зимова підтримка" is a real program' in ctx


def test_build_context_without_links():
    assert build_context("Привіт", RES) == "- The message contains no links or domains."


def test_load_resources_real_file(tmp_path):
    real = load_resources(DEFAULT_RESOURCES)
    assert official_owner("diia.gov.ua", real)
    assert "Зимова підтримка" in real.programs
    path = tmp_path / "res.json"
    path.write_text(json.dumps({"_comment": "x", "domains": {"a.ua": "A"}, "programs": {}}), encoding="utf-8")
    assert load_resources(path).domains == {"a.ua": "A"}
