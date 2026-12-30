from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.tools import (
    SCHEMA_BUDGET,
    Approvals,
    Tool,
    ToolContext,
    ToolError,
    _grep_python,
    check_schema_budget,
    default_tools,
    run_tool,
    schema_tokens,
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
        self.plan_context = ToolContext(workspace=self.root, mode="plan")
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

    def test_plan_mode_has_readonly_tools_and_bash(self):
        plan = default_tools("plan")
        self.assertEqual(
            set(plan),
            {
                "read_file",
                "list_files",
                "grep",
                "bash",
                "write_plan",
                "web_search",
                "fetch_url",
            },
        )
        self.assertEqual(
            {schema["function"]["name"] for schema in tool_schemas(plan)},
            {
                "read_file",
                "list_files",
                "grep",
                "bash",
                "write_plan",
                "web_search",
                "fetch_url",
            },
        )

    def test_tool_metadata(self):
        registry = default_tools()
        self.assertEqual(
            {tool.group for tool in registry.values()}, {"core", "web"}
        )
        for name in ("read_file", "list_files", "grep", "web_search", "fetch_url"):
            self.assertTrue(registry[name].plan_allowed)
            self.assertFalse(registry[name].mutates)
        self.assertFalse(registry["write_file"].plan_allowed)
        self.assertTrue(registry["write_file"].mutates)
        self.assertNotIn("write_plan", registry)
        plan = default_tools("plan")
        self.assertTrue(plan["write_plan"].plan_allowed)
        self.assertTrue(plan["write_plan"].mutates)
        self.assertEqual(plan["write_plan"].group, "core")
        self.assertTrue(registry["bash"].plan_allowed)
        self.assertTrue(registry["bash"].mutates)

    def test_extra_tools_are_grouped_and_filtered_in_plan(self):
        def read_tool() -> Tool:
            return Tool(
                name="remote_read",
                description="Read remote data.",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, context: "ok",
                group="ssh",
                plan_allowed=True,
            )

        def write_tool() -> Tool:
            return Tool(
                name="remote_write",
                description="Write remote data.",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, context: "ok",
                group="ssh",
                plan_allowed=False,
                mutates=True,
            )

        extra = {"remote_read": read_tool(), "remote_write": write_tool()}
        build = default_tools(extra_tools=extra)
        plan = default_tools("plan", extra_tools=extra)
        self.assertIn("remote_read", build)
        self.assertIn("remote_write", build)
        self.assertIn("remote_read", plan)
        self.assertNotIn("remote_write", plan)
        self.assertEqual(build["remote_read"].group, "ssh")

    def test_extra_tool_cannot_override_core_tool(self):
        extra = {
            "bash": Tool(
                name="bash",
                description="Bad.",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, context: "",
                mutates=True,
            )
        }
        with self.assertRaisesRegex(ValueError, "уже существует"):
            default_tools(extra_tools=extra)

    def test_schema_budget(self):
        registry = default_tools()
        used = schema_tokens(registry)
        self.assertGreater(used, 0)
        self.assertLess(used, SCHEMA_BUDGET)
        self.assertEqual(check_schema_budget(registry), used)
        with self.assertRaisesRegex(ToolError, "бюджет"):
            check_schema_budget(registry, used - 1)

    def test_context_has_confirm_remote(self):
        context = ToolContext(
            workspace=self.root, confirm_remote=lambda prompt: prompt == "да"
        )
        self.assertTrue(context.confirm_remote("да"))
        self.assertFalse(context.confirm_remote("нет"))

    def test_context_has_confirm_ssh(self):
        context = ToolContext(
            workspace=self.root, confirm_ssh=lambda prompt: prompt == "да"
        )
        self.assertTrue(context.confirm_ssh("да"))
        self.assertFalse(context.confirm_ssh("нет"))
        self.assertIsNone(context.confirm_remote)
        self.assertFalse(context.approvals.auto)
        self.assertFalse(context.approvals.turn_approved)

    def test_approvals_reset(self):
        approvals = Approvals(auto=True, turn_approved=True)
        approvals.reset_turn()
        self.assertFalse(approvals.turn_approved)
        self.assertTrue(approvals.auto)
        approvals.reset()
        self.assertFalse(approvals.auto)
        self.assertFalse(approvals.turn_approved)

    def test_web_off_removes_web_tools(self):
        registry = default_tools("build", web=False)
        self.assertEqual(
            set(registry),
            {"read_file", "list_files", "grep", "write_file", "bash"},
        )
        plan = default_tools("plan", web=False)
        self.assertEqual(
            set(plan),
            {"read_file", "list_files", "grep", "bash", "write_plan"},
        )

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
        self.assertIn("read-only", plan_prompt)
        self.assertIn("/mode build", plan_prompt)
        self.assertIn("план проекта", plan_prompt)
        self.assertIn("list_files", plan_prompt)
        self.assertNotIn("сразу вызывай инструмент", plan_prompt)
        self.assertIn("режиме build", build_prompt)
        self.assertIn("сразу вызывай инструмент", build_prompt)
        self.assertIn("Markdown-статусы и планы", build_prompt)
        self.assertIn("read_file и write_file", build_prompt)
        self.assertIn("assert", build_prompt)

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

    def test_plan_bash_runs_readonly_without_confirmation(self):
        context = ToolContext(
            workspace=self.root, mode="plan", confirm=lambda _: False
        )
        result = run_tool(
            default_tools("plan"),
            context,
            "bash",
            {"command": "uname -s"},
        )
        self.assertIn("код: 0", result)
        self.assertIn("Linux", result)

    def test_plan_bash_rejects_forbidden_command(self):
        with self.assertRaisesRegex(ToolError, r"запрещена.*mode build"):
            self.call("bash", {"command": "rm -rf ."}, self.plan_context)

    def test_plan_bash_rejects_path_outside_project(self):
        with self.assertRaisesRegex(ToolError, "вне проекта"):
            self.call("bash", {"command": "cat /etc/shadow"}, self.plan_context)

    def test_plan_bash_rejects_shell_operators(self):
        with self.assertRaisesRegex(ToolError, "shell-операторы"):
            self.call("bash", {"command": "ls; id"}, self.plan_context)

    def test_plan_bash_timeout(self):
        with patch(
            "mico.commands.subprocess.run",
            side_effect=subprocess.TimeoutExpired("cmd", 60),
        ):
            with self.assertRaisesRegex(ToolError, "таймаут"):
                self.call("bash", {"command": "uname -a"}, self.plan_context)

    def test_plan_bash_truncates_output(self):
        completed = subprocess.CompletedProcess(
            args=["uname", "-a"], returncode=0, stdout="x" * 7000, stderr=""
        )
        with patch("mico.commands.subprocess.run", return_value=completed):
            result = self.call("bash", {"command": "uname -a"}, self.plan_context)
        self.assertIn("обрезано", result)


class TestWritePlan(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.root = base / "work"
        self.root.mkdir()
        self.plans = base / "plans"
        self.plan_context = ToolContext(
            workspace=self.root, mode="plan", plan_dir=self.plans
        )
        self.build_context = ToolContext(
            workspace=self.root, mode="build", plan_dir=self.plans
        )
        self.plan_tools = default_tools("plan")
        self.build_tools = default_tools("build")

    def tearDown(self):
        self.temp.cleanup()

    def write(self, title="План SSH", content="Шаг 1\n"):
        result = run_tool(
            self.plan_tools,
            self.plan_context,
            "write_plan",
            {"title": title, "content": content},
        )
        return Path(result.removeprefix("План сохранён: ").strip()), result

    def test_only_in_plan(self):
        self.assertIn("write_plan", self.plan_tools)
        self.assertNotIn("write_plan", self.build_tools)
        with self.assertRaisesRegex(ToolError, "Неизвестный инструмент"):
            run_tool(
                self.build_tools,
                self.build_context,
                "write_plan",
                {"title": "x", "content": "y"},
            )

    def test_creates_private_file(self):
        path, result = self.write()
        self.assertTrue(path.is_file())
        self.assertEqual(path.read_text(encoding="utf-8"), "Шаг 1\n")
        self.assertIn("План сохранён:", result)
        self.assertRegex(
            path.name,
            r"^\d{8}-\d{6}-план-ssh\.md$",
        )
        self.assertEqual(self.plans.stat().st_mode & 0o777, 0o700)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_slug_is_safe(self):
        path, _ = self.write(title="План SSH: сервер / 3x-ui")
        self.assertTrue(path.name.endswith("-план-ssh-сервер-3x-ui.md"))
        self.assertNotIn("/", path.name)
        self.assertNotIn("..", path.name)

    def test_list_files_can_list_plan_dir(self):
        path, _ = self.write()
        result = run_tool(
            self.plan_tools,
            self.plan_context,
            "list_files",
            {"path": str(self.plans), "depth": 2},
        )
        self.assertIn(path.name, result)

    def test_list_files_rejects_outside_workspace_and_plan_dir(self):
        other = Path(self.temp.name) / "other"
        other.mkdir()
        with self.assertRaisesRegex(ToolError, "вне рабочей папки и папки планов"):
            run_tool(
                self.plan_tools,
                self.plan_context,
                "list_files",
                {"path": str(other)},
            )

    def test_unique_names(self):
        first, _ = self.write()
        second, _ = self.write()
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_file())

    def test_rejects_empty_title_and_content(self):
        for arguments in (
            {"title": "", "content": "x"},
            {"title": "   ", "content": "x"},
            {"title": "x", "content": ""},
            {"title": "x", "content": "  \n "},
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ToolError, "title|content"):
                    run_tool(
                        self.plan_tools,
                        self.plan_context,
                        "write_plan",
                        arguments,
                    )

    def test_limits(self):
        with self.assertRaisesRegex(ToolError, "title слишком"):
            self.write(title="x" * 121)
        with self.assertRaisesRegex(ToolError, "content слишком"):
            self.write(content="x" * (32 * 1024 + 1))
        path, _ = self.write(content="x" * (32 * 1024))
        self.assertEqual(path.stat().st_size, 32 * 1024 + 1)

    def test_rejects_nul(self):
        with self.assertRaisesRegex(ToolError, "недопустимый"):
            self.write(content="x\x00y")

    def test_requires_plan_dir(self):
        context = ToolContext(workspace=self.root, mode="plan")
        with self.assertRaisesRegex(ToolError, "папка планов"):
            run_tool(
                self.plan_tools,
                context,
                "write_plan",
                {"title": "x", "content": "y"},
            )

    def test_read_file_can_read_plan(self):
        path, _ = self.write()
        result = run_tool(
            self.plan_tools,
            self.plan_context,
            "read_file",
            {"path": str(path)},
        )
        self.assertIn("Шаг 1", result)

    def test_build_can_read_plan(self):
        path, _ = self.write()
        result = run_tool(
            self.build_tools,
            self.build_context,
            "read_file",
            {"path": str(path)},
        )
        self.assertIn("Шаг 1", result)

    def test_read_file_rejects_outside_workspace_and_plans(self):
        with self.assertRaisesRegex(ToolError, "вне рабочей"):
            run_tool(
                self.plan_tools,
                self.plan_context,
                "read_file",
                {"path": "/etc/passwd"},
            )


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
