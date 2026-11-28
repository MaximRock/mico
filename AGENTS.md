# AGENTS — mico

## Как мы общаемся и учимся

- Объясняемся простыми словами.
- Сложное делаем просто и объясняем просто.
- Идём от простого к сложному: сначала понятный маленький пример,
  потом на нём — сложная идея.
- Новое слово объясняем сразу, одной фразой.
- Если решение можно упростить — упрощаем.
- Код без лишних абстракций: функции и dataclass, без иерархий классов.
- Сообщения пользователю в CLI — по-русски. Схемы инструментов — по-английски.

## Что это за проект

mico — терминальный кодинг-агент для малых локальных моделей (7–35B)
на слабом железе. Цель: короткий системный промпт, не больше семи
инструментов, жёсткий бюджет контекста и защита от циклов кодом.

## Стек

- Python 3, `requests`, стандартная библиотека.
- NixOS, flake devShell.
- llama-server, OpenAI-совместимый API.
- Текущая модель: Ornith-1.5-35B Q4_K_M. Ранее: Qwen3.5-9B и Qwen3-Coder-30B-A3B.

## Где что лежит

- `PLAN.md` — зачем проект и как он устроен.
- `STATUS.md` — текущий этап и чек-боксы.
- `docs/llama-server.md` — что выяснили про сервер.
- `scripts/probe.py` — проверка llama-server.
- `tests/fixtures/llama/` — сырые ответы сервера для тестов.
- `src/mico/` — код агента.

## Команды

```bash
nix develop
python -m mico -p "привет"
python -m mico
python -m unittest discover -s tests -v
python scripts/probe.py
```

## Правила работы

1. В начале сессии прочитать `PLAN.md`, `STATUS.md` и `git log --oneline -5`.
2. Одна задача — один маленький шаг. Сделал — проверил — отметил в `STATUS.md`.
3. После этапа: тесты, smoke, запись итога в `STATUS.md`, предложение коммита.
4. Коммитить только по явной просьбе пользователя.
5. Никаких секретов в коде, логах и сессиях.
6. Запись файлов и `bash` — только с подтверждением `y/N`.
7. Чтение и запись — только внутри папки проекта, если не указан отдельный флаг.
8. Не добавлять зависимости без необходимости. Сначала стандартная библиотека.

## Проверка

- Тесты не ходят в сеть: модель подменяется фейком.
- `--smoke` — ручная проверка после смены модели или кванта.
- `scripts/probe.py` — проверка сервера до кода и после смены модели.

## Чего не делаем в v0.1

RAG, эмбеддинги, стриминг, `rich`, плагины, мультиагентность, GUI.
Сначала стабильный P4.

<!-- graft:start -->
## Graft — repo context graph

This repo is indexed in `graft/`: small linked markdown nodes that explain each
system and carry exact file:line spans, kept in sync with the code through git.

For ANY task here — understanding how something works, finding where code lives,
or scoping a change — get context from the graph before grepping or opening
source files. Re-ask freely (it's cheap) and reuse literal identifiers you
already have (symbol, error string, file name) as the query. New to this repo?
Run `graft map` first — a token-budgeted orientation (dir clusters, hubs,
hotspots), no LLM, no key.

- Run `graft ask "<your question>" --source` → ranked nodes with the relevant
  code spans inlined (each hit's ≤8-line crux by default; `--full` for whole
  definitions when the crux isn't enough). Match the tool to the task shape:
  for understanding or editing, the top node IS the answer — cite its
  `covers:` file:line spans and edit straight from `--source`. For
  exhaustive tasks ("every occurrence / every caller of this pattern"), ranked
  results are top-N, not complete — run `graft grep "<literal>"` instead
  (exhaustive over indexed files, grouped by enclosing symbol), falling back
  to raw `grep -rn` only for unindexed files.
- `graft skeleton <file>` → every definition's signature + span, ~10× cheaper
  than reading the file; use it to skim an API surface.
- `graft callers <symbol>` gives precomputed, exact edges — who calls this.
  Add `--direction out` for what it calls, or `--depth N` to walk
  transitively for the full blast radius. For structural questions, skip
  ranking and use this directly.
- Or browse: `graft/INDEX.md` lists every node; follow the links.
- Monorepos and folders of multiple repos rank fairly across sub-projects —
  hits carry `[scope/]` labels naming which one they're from. Narrow with
  `graft ask "<task>" --in <scope>/` once you know where you're working.

If a returned span is truncated ("+N more lines"), open the file at that exact
range before finalizing. Only open source files when a node genuinely lacks a
needed detail, and then at the exact file:line the node points to — never
re-read whole files.

After big code changes, refresh the graph with `graft build` (deterministic,
no API key, $0).
<!-- graft:end -->
