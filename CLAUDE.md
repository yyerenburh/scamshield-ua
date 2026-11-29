# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Проєкт

ScamShield UA — ШІ-класифікатор шахрайських повідомлень українською мовою на локальній моделі через Ollama.

## Стек

- Python 3 (віртуальне оточення `.venv/`, активація: `source .venv/bin/activate`).
- Бібліотеки: `ollama`, `pydantic`, `pytest` (версії в `requirements.txt`, встановлення: `pip install -r requirements.txt`).
- Тести: `pytest`; один тест: `pytest tests/test_file.py::test_name`.

## Структура

- `src/` — код
- `data/` — датасети
- `tests/` — тести
- `results/` — результати бенчмарків

## Правила

- Ніколи не переходити напряму за URL з повідомлень, які класифікуємо.
- Секрети тільки в `.env` (він у `.gitignore`).
- Код і назви змінних англійською, коментарі та README українською.
- До кожної нової функції писати тест.
- Працюємо напряму в `main`; окремі гілки не створювати без прохання.
