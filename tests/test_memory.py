from __future__ import annotations

import unittest
from pathlib import Path

from mico.memory import (
    latest_plan_path,
    memory_note,
    plan_note,
    recent_paths,
    retrieval_note,
)
from mico.tools import system_prompt


def _call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "function": {"name": name, "arguments": arguments},
    }


class TestRecentPaths(unittest.TestCase):
    def test_returns_successful_reads_and_writes_newest_first(self):
        messages = [
            {"role": "user", "content": "покажи a.py"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("1", "read_file", '{"path": "a.py"}')],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": "read_file",
                "content": "1  код",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("2", "read_file", '{"path": "b.py"}')],
            },
            {
                "role": "tool",
                "tool_call_id": "2",
                "name": "read_file",
                "content": "Ошибка инструмента: Файл не найден: b.py",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _call("3", "write_file", '{"path": "c.py", "content": "x"}')
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "3",
                "name": "write_file",
                "content": "Записано: c.py (1 строк, 1 байт)",
            },
        ]

        self.assertEqual(recent_paths(messages), ["c.py", "a.py"])

    def test_ignores_denied_write(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _call("1", "write_file", '{"path": "c.py", "content": "x"}')
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": "write_file",
                "content": "Ошибка инструмента: Отказ пользователя: запись отменена.",
            },
        ]

        self.assertEqual(recent_paths(messages), [])

    def test_deduplicates_and_limits(self):
        messages = []
        for index, path in enumerate(["a.py", "b.py", "a.py"]):
            call_id = str(index)
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_call(call_id, "read_file", f'{{"path": "{path}"}}')],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "read_file",
                    "content": "1  код",
                }
            )

        self.assertEqual(recent_paths(messages), ["a.py", "b.py"])
        self.assertEqual(recent_paths(messages, limit=1), ["a.py"])


class TestMemoryNote(unittest.TestCase):
    def test_empty_note_for_no_paths(self):
        self.assertEqual(memory_note([]), "")

    def test_latest_plan_path_returns_last_successful_write_plan(self):
        messages = [
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": "write_plan",
                "content": "План сохранён: /tmp/plans/first.md",
            },
            {
                "role": "tool",
                "tool_call_id": "2",
                "name": "write_plan",
                "content": "Ошибка инструмента: не могу создать план",
            },
            {
                "role": "tool",
                "tool_call_id": "3",
                "name": "write_plan",
                "content": "План сохранён: /tmp/plans/second.md\nещё строка",
            },
            {
                "role": "tool",
                "tool_call_id": "4",
                "name": "read_file",
                "content": "1  текст",
            },
        ]
        self.assertEqual(latest_plan_path(messages), "/tmp/plans/second.md")
        self.assertEqual(latest_plan_path([]), "")
        self.assertEqual(
            plan_note("/tmp/plans/second.md"),
            "Последний сохранённый план: /tmp/plans/second.md.",
        )
        self.assertEqual(plan_note(""), "")

    def test_lists_exact_paths(self):
        note = memory_note(["modules/home-manager.nix", "flake.nix"])

        self.assertIn("modules/home-manager.nix", note)
        self.assertIn("flake.nix", note)


class TestRetrieval(unittest.TestCase):
    def test_finds_older_turn_by_keyword(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "покажи конфиг"},
            {
                "role": "assistant",
                "content": "Файл modules/home-manager.nix содержит настройки.",
            },
            {"role": "user", "content": "напомни путь к home-manager.nix"},
        ]

        note = retrieval_note(messages, "напомни путь к home-manager.nix")

        self.assertIn("Из более ранней истории", note)
        self.assertIn("home-manager.nix", note)

    def test_ignores_unrelated_history(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "покажи конфиг"},
            {"role": "assistant", "content": "Файл modules/home-manager.nix."},
            {"role": "user", "content": "какая сегодня погода"},
        ]

        self.assertEqual(retrieval_note(messages, "какая сегодня погода"), "")

    def test_does_not_return_current_user_turn(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "home-manager.nix"},
        ]

        self.assertEqual(retrieval_note(messages, "home-manager.nix"), "")


class TestSystemPrompt(unittest.TestCase):
    def test_requires_read_before_claiming_missing(self):
        prompt = system_prompt(Path("/tmp/work"))

        self.assertIn("Не говори, что файл не найден", prompt)
        self.assertIn("read_file", prompt)
        self.assertIn("list_files", prompt)


if __name__ == "__main__":
    unittest.main()
