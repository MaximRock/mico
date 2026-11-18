# mico

Терминальный кодинг-агент для малых локальных моделей (7–30B) на слабом железе.
Короткий системный промпт, пять инструментов, жёсткий бюджет контекста и
защита от циклов. Стек: Python 3, `requests`, стандартная библиотека.

## Запуск

Нужна локальная модель через `llama-server` с OpenAI-совместимым API:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 llama-server \
  --model /home/max/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 16384 --parallel 1 --n-gpu-layers 99 \
  --flash-attn auto --jinja --reasoning off --metrics \
  -ctk q8_0 -ctv q8_0
```

Разработка:

```bash
nix develop
mico -p "привет"      # обёртка devShell, работает с кодом из src
python -m mico        # то же самое вручную, если обёртка не нужна
python -m unittest discover -s tests -v
python scripts/probe.py
python scripts/smoke.py
```

Внутри `nix develop` команда `mico` — это обёртка над `python -m mico`,
которая берёт исходники из `src`. Она не заменяет установленный `mico`
вне devShell.

Установка и запуск через flake:

```bash
nix build
nix run . -- -p "привет"
```

## Использование

- `python -m mico -p "вопрос"` — один запрос и выход.
- `python -m mico` — REPL. Команды: `/help`, `/new`, `/resume [номер]`, `/tokens`, `/exit`.
- `--profile`, `--base-url`, `--model` — выбор модели и сервера.
- `-y`, `--yes` — подтверждать запись файлов и `bash` без запроса.
- `--verbose` — показывать настройки, токены и шаги агента.

В REPL запись файла и запуск команды всегда спрашивают подтверждение `y/N`.
В режиме `-p` без `--yes` такие действия отклоняются.

## Настройки

Порядок: встроенные профили → JSON-файл → переменные окружения → флаги CLI.

Файл конфига: `$MICO_CONFIG` или `~/.config/mico/config.json`.

```json
{
  "default_profile": "qwen35-9b",
  "profiles": {
    "qwen35-9b": {
      "base_url": "http://127.0.0.1:8080/v1",
      "model": "auto",
      "context": 16384,
      "input_budget": 11000,
      "max_tokens": 1024
    }
  }
}
```

Переменные окружения: `MICO_CONFIG`, `MICO_PROFILE`, `MICO_BASE_URL`, `MICO_MODEL`.
Сессии пишутся в `$XDG_STATE_HOME/mico/sessions` (по умолчанию `~/.local/state/mico/sessions`).

## Инструменты

- `read_file(path, start, end)` — чтение с нумерацией строк.
- `list_files(path, depth)` — список файлов, глубина до 3.
- `grep(pattern, path, include)` — поиск через `rg`, запасной вариант на Python.
- `write_file(path, content)` — diff + подтверждение + атомарная запись.
- `bash(command)` — подтверждение, таймаут 60 с, обрезанный вывод.

Пути проверяются: всё должно быть внутри папки проекта (`--cwd`).
Если результатов инструментов слишком много, mico сжимает самые большие,
чтобы уложиться в бюджет контекста.

## Терминал

В REPL mico включает `IUTF8`, чтобы backspace правильно удалял кириллицу,
и восстанавливает настройки терминала при выходе. Если backspace ломает
кириллицу в других программах, можно добавить `stty iutf8` в настройки shell.

## Home Manager

Флак отдаёт модуль `homeManagerModules.default`:

```nix
{
  programs.mico = {
    enable = true;
    settings.profiles.qwen35-9b.context = 16384;
  };
}
```

## Документы

- `PLAN.md` — цель, архитектура, фазы.
- `STATUS.md` — текущий этап и чек-боксы.
- `AGENTS.md` — правила работы.
- `docs/llama-server.md` — что выяснили про сервер.
- `docs/benchmark.md` — токены, скорость, smoke.
- `docs/comparison.md` — сравнение с opencode.
