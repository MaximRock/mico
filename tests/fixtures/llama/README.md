# Примеры ответов llama-server

Сырые ответы для тестов без сети. Собраны `scripts/probe.py` на
Qwen3.5-9B, контекст 8192.

## Формат

Каждый файл — обёртка:

```json
{
  "status": 200,
  "elapsed_seconds": 0.24,
  "response": { "...ответ сервера..." }
}
```

`summary.json` — короткая сводка всех проверок.

## Что где

- `health.json` — проверка `/health`.
- `models.json` — список моделей.
- `props.json` — свойства сервера и шаблон чата.
- `chat_plain.json` — обычный ответ.
- `chat_tool_forced.json` — принудительный вызов инструмента.
- `chat_tool_natural.json` — естественный вызов при `parallel_tool_calls: false`.
- `chat_tool_parallel.json` — два вызова при `parallel_tool_calls: true`.
- `chat_no_tools.json` — запрос вообще без `tools`.
- `chat_tool_choice_none.json` — `tool_choice: "none"`; модель пишет
  `<tool_call>` текстом, а не настоящим вызовом.
- `chat_direct.json` — короткий прямой ответ.
- `chat_thinking_on.json` — `enable_thinking: true`, есть `reasoning_content`.
- `chat_thinking_off.json` — `enable_thinking: false`, размышлений нет.
- `chat_thinking_off_alt.json` — неправильный ключ `thinking`; размышлений нет.
- `chat_final_no_tools.json` — финальный ответ после tool-call, но без `tools`.
- `chat_overflow.json` — HTTP 400 `exceed_context_size_error`.

## Как пересобрать

```bash
nix develop --command python scripts/probe.py
```

После смены модели или кванта примеры нужно обновить.
