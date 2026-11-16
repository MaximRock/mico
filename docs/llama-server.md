# llama-server — проверка

Результаты P0.5. Проверяли механику на Qwen3.5-9B, потому что 30B ещё
не скачана. После подключения 30B probe нужно повторить.

После P0.5 сервер перезапущен с `--ctx-size 16384` и `-ctk q8_0 -ctv q8_0`;
примеры и замеры ниже сняты на контексте 8k.

## Сервер

- `llama-server` 0.8.0, build `b11960-8642541`.
- Модель: `/home/max/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf`.
- Контекст: `8192` токенов, один слот.
- Адрес: `http://127.0.0.1:8080/v1`.

Команда запуска:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 llama-server \
  --model /home/max/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 8192 \
  --parallel 1 \
  --n-gpu-layers 99 \
  --flash-attn auto \
  --jinja \
  --reasoning off \
  --metrics
```

Если не хватает видеопамяти: добавить `-ctk q8_0 -ctv q8_0` или уменьшить
`--n-gpu-layers`.

## Что проверено

- `/health` отвечает `{"status":"ok"}`.
- `/v1/models` отдаёт полный путь к модели, а не короткое имя.
- `/props` показывает `n_ctx`, шаблон чата и возможности сервера.
- Обычный ответ работает: `finish_reason: "stop"`.
- Tool-calls работают: `finish_reason: "tool_calls"`.
- Аргументы инструмента приходят строкой JSON: `'{"path":"/etc/hostname"}'`.
- У tool-call есть случайный `id`; `content` у сообщения пустой.
- `parallel_tool_calls: false` — один вызов в ответе.
- `parallel_tool_calls: true` — сервер вернул два вызова в одном ответе.
- `tool_choice: "none"` не запрещает текстовый вызов: модель пишет
  `<tool_call>...</tool_call>` прямо в `content`.
- Запрос без `tools` не содержит текстового вызова: модель отвечает словами.
- `chat_template_kwargs: {"enable_thinking": true}` включает размышления:
  они приходят в `reasoning_content`.
- `chat_template_kwargs: {"enable_thinking": false}` выключает размышления:
  ответ короткий, `reasoning_content` нет.
- Переполнение контекста: HTTP 400, `type: "exceed_context_size_error"`.
  В ответе есть `n_prompt_tokens` и `n_ctx`.
- Кэш промпта работает: в `usage` есть `prompt_tokens_details.cached_tokens`,
  в `timings` — `cache_n`.

## Что это значит для mico

1. В каждом запросе явно передавать
   `chat_template_kwargs: {"enable_thinking": false}`.
   Флага `--reasoning off` недостаточно: запрос может включить thinking обратно.
2. `parallel_tool_calls` ставить `false`. Если сервер всё же вернул несколько
   вызовов — выполнять их по порядку, иначе останутся «сироты» `tool_call_id`.
3. Финальный ответ на лимите шагов делать без `tools` и с прямой просьбой
   ответить словами. `tool_choice: "none"` для этого не подходит.
4. Аргументы разбирать как JSON-строку, но поддерживать и готовый словарь.
5. Ошибку 400 `exceed_context_size_error` ловить отдельно и повторять запрос
   с более сильной обрезкой.
6. Модель в запросе: `"auto"` — брать id из `/v1/models`, потому что сервер
   отдаёт полный путь.

## Скорость на 8 ГБ VRAM

Замеры на Qwen3.5-9B, контекст 8k:

- генерация: примерно 33 токена в секунду;
- обработка промпта на ~300 токенов: около 0.6 секунды;
- thinking выключен: ответ на простой вопрос — 0.2 секунды;
- thinking включён: тот же вопрос — 8.3 секунды и 278 токенов.

Вывод: thinking нужно держать выключенным, иначе агент тратит время и токены.

## Как перепроверить

```bash
nix develop --command python scripts/probe.py
```

Примеры ответов сохраняются в `tests/fixtures/llama/`, сводка — в
`tests/fixtures/llama/summary.json`.

После скачивания Qwen3-Coder-30B-A3B:

1. Запустить сервер на 30B с контекстом 16k.
2. Повторить `scripts/probe.py`.
3. Сравнить формат tool-calls, thinking и скорость.
