from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.tools import (
    ToolContext,
    ToolError,
    _grep_python,
    default_tools,
    run_tool,
    system_prompt,
    tool_schemas,
)
from mico.web import SearchResult, WebError


class TestTools(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "src" / "mico").mkdir(parents=True)
        (self.root / ".git").mkdir()
        (self.root / "STATUS.md").write_text("# STATUS\n\nЭтап 2\n", encoding="utf-8")
        (self.root / "flake.nix").write_text("pkgs.ripgrep\n", encoding="utf-8")
        (self.root / "src" / "mico" / "agent.py").write_text(
            "def run_agent(): pass\n", encoding="utf-8"
        )
        (self.root / "src" / "mico" / "config.py").write_text(
            "NAME = 'x'\n", encoding="utf-8"
        )
        (self.root / ".git" / "config").write_text("secret\n", encoding="utf-8")
        self.context = ToolContext(workspace=self.root)
        self.yes_context = ToolContext(workspace=self.root, confirm=lambda _: True)
        self.no_context = ToolContext(workspace=self.root, confirm=lambda _: False)
        self.registry = default_tools()

    def tearDown(self):
        self.temp.cleanup()

    def call(self, name: str, arguments: dict, context=None) -> str:
        return run_tool(self.registry, context or self.context, name, arguments)

    def test_schemas(self):
        names = {
            schema["function"]["name"]
            for schema in tool_schemas(self.registry)
        }
        self.assertEqual(
            names,
            {
                "read_file",
                "list_files",
                "grep",
                "write_file",
                "bash",
                "web_search",
                "fetch_url",
            },
        )

    def test_plan_mode_has_only_read_tools(self):
        plan = default_tools("plan")
        self.assertEqual(
            set(plan),
            {"read_file", "list_files", "grep", "web_search", "fetch_url"},
        )
        self.assertEqual(
            {schema["function"]["name"] for schema in tool_schemas(plan)},
            {"read_file", "list_files", "grep", "web_search", "fetch_url"},
        )

    def test_web_off_removes_web_tools(self):
        registry = default_tools("build", web=False)
        self.assertEqual(
            set(registry),
            {"read_file", "list_files", "grep", "write_file", "bash"},
        )
        plan = default_tools("plan", web=False)
        self.assertEqual(set(plan), {"read_file", "list_files", "grep"})

    def test_plan_mode_rejects_write_tool(self):
        with self.assertRaisesRegex(ToolError, "Неизвестный инструмент"):
            run_tool(
                default_tools("plan"),
                self.yes_context,
                "write_file",
                {"path": "x.txt", "content": "x"},
            )

    def test_system_prompt_describes_mode(self):
        plan_prompt = system_prompt(self.root, "plan")
        build_prompt = system_prompt(self.root, "build")
        self.assertIn("режиме plan", plan_prompt)
        self.assertIn("/mode build", plan_prompt)
        self.assertNotIn("сразу вызывай инструмент", plan_prompt)
        self.assertIn("режиме build", build_prompt)
        self.assertIn("сразу вызывай инструмент", build_prompt)

    def test_system_prompt_describes_web(self):
        build_prompt = system_prompt(self.root, "build")
        self.assertIn("web_search", build_prompt)
        self.assertIn("fetch_url", build_prompt)
        no_web = system_prompt(self.root, "build", web=False)
        self.assertNotIn("web_search", no_web)

    def test_read_file_numbered_and_range(self):
        result = self.call("read_file", {"path": "STATUS.md"})
        self.assertIn("1  # STATUS", result)
        self.assertIn("3  Этап 2", result)
        limited = self.call("read_file", {"path": "STATUS.md", "start": "2", "end": "2"})
        self.assertIn("2  ", limited)
        self.assertNotIn("1  # STATUS", limited)

    def test_read_file_rejects_escape(self):
        with self.assertRaisesRegex(ToolError, "вне рабочей"):
            self.call("read_file", {"path": "../outside.txt"})

    def test_read_file_requires_path(self):
        with self.assertRaisesRegex(ToolError, "path"):
            self.call("read_file", {})

    def test_list_files_depth_and_hidden(self):
        shallow = self.call("list_files", {"depth": "1"})
        self.assertIn("STATUS.md", shallow)
        self.assertIn("src/", shallow)
        self.assertNotIn(".git/", shallow)
        deep = self.call("list_files", {"path": "src", "depth": 3})
        self.assertIn("agent.py", deep)
        self.assertIn("config.py", deep)

    def test_grep_with_rg(self):
        result = self.call("grep", {"pattern": "ripgrep", "include": "*.nix"})
        self.assertIn("flake.nix:1: pkgs.ripgrep", result)

    def test_grep_fallback(self):
        result = _grep_python(self.context, "Этап", self.root, "*.md")
        self.assertTrue(any("STATUS.md:3:" in line for line in result))

    def test_grep_bad_regex(self):
        with self.assertRaisesRegex(ToolError, "невалидный regex"):
            self.call("grep", {"pattern": "["})

    def test_unknown_tool_and_extra_args(self):
        with self.assertRaisesRegex(ToolError, "Неизвестный инструмент"):
            self.call("unknown", {})
        with self.assertRaisesRegex(ToolError, "Лишние аргументы"):
            self.call("read_file", {"path": "STATUS.md", "foo": 1})

    def test_write_file_with_confirm(self):
        result = self.call(
            "write_file",
            {"path": "notes.txt", "content": "привет\nмир\n"},
            self.yes_context,
        )
        self.assertEqual((self.root / "notes.txt").read_text(), "привет\nмир\n")
        self.assertIn("Записано: notes.txt", result)
        self.assertIn("+привет", result)
        self.assertEqual(list(self.root.glob(".mico-*.tmp")), [])

    def test_write_file_denied(self):
        with self.assertRaisesRegex(ToolError, "Отказ"):
            self.call(
                "write_file", {"path": "notes.txt", "content": "x"}, self.no_context
            )
        self.assertFalse((self.root / "notes.txt").exists())

    def test_write_file_rejects_escape(self):
        with self.assertRaisesRegex(ToolError, "вне рабочей"):
            self.call(
                "write_file",
                {"path": "../notes.txt", "content": "x"},
                self.yes_context,
            )

    def test_bash_with_confirm(self):
        result = self.call("bash", {"command": "printf pong"}, self.yes_context)
        self.assertIn("код: 0", result)
        self.assertIn("pong", result)

    def test_bash_denied_does_not_run(self):
        with self.assertRaisesRegex(ToolError, "Отказ"):
            self.call("bash", {"command": "printf bad > bad.txt"}, self.no_context)
        self.assertFalse((self.root / "bad.txt").exists())

    def test_bash_timeout(self):
        with patch(
            "mico.tools.subprocess.run",
            side_effect=subprocess.TimeoutExpired("cmd", 60),
        ):
            with self.assertRaisesRegex(ToolError, "таймаут"):
                self.call("bash", {"command": "sleep 999"}, self.yes_context)


class TestWebTools(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.context = ToolContext(workspace=self.root)
        self.no_web = ToolContext(workspace=self.root, web=False)
        self.registry = default_tools()

    def tearDown(self):
        self.temp.cleanup()

    def call(self, name: str, arguments: dict, context=None) -> str:
        return run_tool(self.registry, context or self.context, name, arguments)

    def test_web_search_formats_results(self):
        results = [SearchResult("Asyncio guide", "https://docs.python.org", "About asyncio.")]
        with (
            patch("mico.tools.search_web", return_value=results) as search,
            patch(
                "mico.tools.format_results",
                return_value="Результаты поиска «asyncio»:",
            ) as fmt,
        ):
            out = self.call("web_search", {"query": "asyncio", "limit": "3"})
        self.assertEqual(out, "Результаты поиска «asyncio»:")
        search.assert_called_once_with("asyncio", 3)
        fmt.assert_called_once()

    def test_web_search_defaults(self):
        with patch("mico.tools.search_web", return_value=[]) as search:
            out = self.call("web_search", {"query": "  asyncio  "})
        self.assertIn("нет результатов", out)
        search.assert_called_once_with("asyncio", 5)

    def test_web_search_requires_query(self):
        with self.assertRaisesRegex(ToolError, "query"):
            self.call("web_search", {})

    def test_web_search_disabled(self):
        with self.assertRaisesRegex(ToolError, "отключён"):
            self.call("web_search", {"query": "asyncio"}, self.no_web)

    def test_web_search_wraps_web_error(self):
        with patch(
            "mico.tools.search_web",
            side_effect=WebError("Поиск не удался. Bing: HTTP 500"),
        ):
            with self.assertRaisesRegex(ToolError, "Поиск не удался"):
                self.call("web_search", {"query": "asyncio"})

    def test_fetch_url_returns_page(self):
        with (
            patch(
                "mico.tools.fetch_page",
                return_value="URL: https://example.com\n\nПример страницы",
            ) as fetch,
        ):
            out = self.call("fetch_url", {"url": " https://example.com ", "limit": 2000})
        self.assertIn("Пример страницы", out)
        fetch.assert_called_once_with("https://example.com", 2000)

    def test_fetch_url_requires_url(self):
        with self.assertRaisesRegex(ToolError, "url"):
            self.call("fetch_url", {})

    def test_fetch_url_disabled(self):
        with self.assertRaisesRegex(ToolError, "отключена"):
            self.call("fetch_url", {"url": "https://example.com"}, self.no_web)

    def test_fetch_url_wraps_web_error(self):
        with patch(
            "mico.tools.fetch_page",
            side_effect=WebError("Запрещён внутренний или служебный адрес: http://127.0.0.1"),
        ):
            with self.assertRaisesRegex(ToolError, "служебный адрес"):
                self.call("fetch_url", {"url": "http://127.0.0.1"})


if __name__ == "__main__":
    unittest.main()
