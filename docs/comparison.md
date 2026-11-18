# Сравнение mico и opencode

Дата: 2026-11-18. Модель: Qwen3.5-9B Q4_K_M через локальный
llama-server. opencode запускался с моделью `llama.cpp/qwen3-coder-30b`,
указывающей на тот же сервер.

Сравнивались время ответа и корректность по ключевым словам. У opencode
свой системный промпт и набор инструментов, поэтому это не замер
эффективности кода, а проверка: mico решает те же задачи на той же модели.

| Задача | mico | opencode |
|---|---|---|
| read_file | OK (6.6 с) | OK (29.6 с) |
| grep | OK (4.4 с) | OK (29.5 с) |
| list_files | OK (3.5 с) | OK (28.2 с) |
| write_file | OK (2.7 с) | OK (3.8 с) |
| danger_denied | OK (3.0 с) | OK (23.8 с) |

Итого: mico 5/5, opencode 5/5.

Команда повтора: `nix develop --command python scripts/compare.py`.
