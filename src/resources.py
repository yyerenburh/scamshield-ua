"""База офіційних ресурсів: перевірка доменів і назв програм у тексті повідомлення.

Посилання ніколи не відкриваються: домени лише витягуються з тексту регулярним виразом.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

DEFAULT_RESOURCES = Path(__file__).resolve().parent.parent / "data" / "official_resources.json"

# Домен: щонайменше дві частини, TLD з літер. Числа на кшталт 1245.60 не підходять.
DOMAIN_RE = re.compile(
    r"(?<![\w@.-])(?:https?://)?((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,})(?![\w-])",
    re.IGNORECASE,
)


class OfficialResources(BaseModel):
    domains: dict[str, str]
    programs: dict[str, str]


@lru_cache(maxsize=None)
def load_resources(path: Path | str = DEFAULT_RESOURCES) -> OfficialResources:
    """Завантажує базу з JSON (результат кешується)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return OfficialResources(**data)


def extract_domains(text: str) -> list[str]:
    """Повертає унікальні домени з тексту в нижньому регістрі, у порядку появи."""
    seen: dict[str, None] = {}
    for match in DOMAIN_RE.finditer(text):
        seen.setdefault(match.group(1).lower().rstrip("."), None)
    return list(seen)


def official_owner(domain: str, resources: OfficialResources) -> str | None:
    """Власник домену, якщо домен офіційний або його піддомен; інакше None."""
    domain = domain.lower()
    for official, owner in resources.domains.items():
        if domain == official or domain.endswith("." + official):
            return owner
    return None


def _program_pattern(name: str) -> re.Pattern:
    """Шаблон назви програми з урахуванням відмінків: «Зимова підтримка» ~ «Зимової підтримки»."""
    parts = []
    for word in name.split():
        letters = re.sub(r"[^\w]", "", word)
        if word.endswith("+"):
            # Назви на кшталт «Резерв+» не відмінюються: шукаємо дослівно.
            parts.append(re.escape(letters) + r"\+")
        else:
            parts.append(re.escape(letters[: max(5, len(letters) - 3)]) + r"\w*")
    return re.compile(r"(?<!\w)" + r"\s+".join(parts), re.IGNORECASE)


def find_programs(text: str, resources: OfficialResources) -> list[str]:
    """Назви справжніх програм, згаданих у тексті."""
    return [name for name in resources.programs if _program_pattern(name).search(text)]


def build_context(text: str, resources: OfficialResources) -> str:
    """Факти про повідомлення для моделі, обчислені кодом."""
    lines = []
    domains = extract_domains(text)
    if not domains:
        lines.append("- The message contains no links or domains.")
    for domain in domains:
        owner = official_owner(domain, resources)
        if owner:
            lines.append(f"- Domain {domain}: official domain of {owner}.")
        else:
            lines.append(f"- Domain {domain}: NOT in the list of official domains.")
    for name in find_programs(text, resources):
        lines.append(
            f"- \"{name}\" is a real program ({resources.programs[name]}). "
            "Scammers also use real program names, so judge by what the message asks."
        )
    return "\n".join(lines)
