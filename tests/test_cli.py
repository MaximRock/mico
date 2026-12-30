from __future__ import annotations

import io
import json
import os
import pty
import threading
import termios
import tty
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mico.agent import AgentResult, run_agent as agent_run_agent
from mico.__main__ import (
    _ask,
    _build_parser,
    _enable_utf8_input,
    _model_name_for_header,
    _normalize_paste,
    _print_answer,
    _read_line,
    _read_line_interactive,
    _run_once,
    _run_repl,
    _restore_terminal,
    _selected_width,
)
from mico.config import Config, ConfigError, Profile
from mico.llm import LLMError
from mico.session import (
    append_message,
    create_session,
    list_sessions,
    load_session,
    rename_session,
)
from mico.themes import get_theme
from mico.tools import ToolContext, ToolError, default_tools, system_prompt, tool_schemas
from mico.ui import UI, make_ui


class TestReadLine(unittest.TestCase):
    def test_returns_text(self):
        with patch("builtins.input", return_value="привет"):
            self.assertEqual(_read_line("mico> "), "привет")

    def test_unicode_error_returns_none(self):
        error = UnicodeDecodeError("utf-8", b"\xd0", 0, 1, "invalid continuation byte")
        output = io.StringIO()
        with patch("builtins.input", side_effect=error), redirect_stderr(output):
            self.assertIsNone(_read_line("mico> "))
        self.assertIn("кодировк", output.getvalue())


class TestPrintAnswer(unittest.TestCase):
    def test_pipe_keeps_old_format(self):
        output = io.StringIO()
        ui = make_ui("terminal", "auto", stream=output, env={})
        _print_answer({"content": "ответ\n"}, {}, False, ui)
        self.assertEqual(output.getvalue(), "ответ\n")

    def test_empty_answer_marker(self):
        output = io.StringIO()
        ui = make_ui("terminal", "auto", stream=output, env={})
        _print_answer({}, {}, False, ui)
        self.assertEqual(output.getvalue(), "[пустой ответ]\n")

    def test_truncated_answer_warns(self):
        output = io.StringIO()
        errors = io.StringIO()
        ui = make_ui(
            "terminal",
            "auto",
            stream=output,
            err_stream=errors,
            env={},
        )
        _print_answer(
            {"content": "обрезанный ответ\n", "truncated": True},
            {},
            False,
            ui,
        )
        self.assertEqual(output.getvalue(), "обрезанный ответ\n")
        self.assertIn("обрезан лимитом max_tokens", errors.getvalue())

    def test_verbose_shows_tokens_per_second(self):
        output = io.StringIO()
        errors = io.StringIO()
        ui = make_ui(
            "terminal",
            "auto",
            stream=output,
            err_stream=errors,
            env={},
        )
        _print_answer(
            {"content": "ответ\n"},
            {"prompt_tokens": 10, "completion_tokens": 50, "predicted_ms": 1000.0},
            True,
            ui,
        )
        self.assertIn("токены: вход 10, ответ 50", errors.getvalue())
        self.assertIn("скорость 50.0 ток/с", errors.getvalue())

    def test_verbose_without_timings_has_no_speed(self):
        output = io.StringIO()
        errors = io.StringIO()
        ui = make_ui(
            "terminal",
            "auto",
            stream=output,
            err_stream=errors,
            env={},
        )
        _print_answer(
            {"content": "ответ\n"},
            {"prompt_tokens": 10, "completion_tokens": 50},
            True,
            ui,
        )
        self.assertIn("[токены: вход 10, ответ 50]", errors.getvalue())
        self.assertNotIn("ток/с", errors.getvalue())


class TestWidth(unittest.TestCase):
    def test_auto(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_selected_width(None))

    def test_env(self):
        with patch.dict(os.environ, {"MICO_WIDTH": "100"}, clear=False):
            self.assertEqual(_selected_width(None), 100)

    def test_cli_overrides_env(self):
        with patch.dict(os.environ, {"MICO_WIDTH": "100"}, clear=False):
            self.assertEqual(_selected_width("90"), 90)

    def test_invalid(self):
        with self.assertRaises(ConfigError):
            _selected_width("ноль")

    def test_zero(self):
        with self.assertRaises(ConfigError):
            _selected_width("0")


class TestWebFlag(unittest.TestCase):
    def test_default_is_none(self):
        args = _build_parser().parse_args([])
        self.assertIsNone(args.web)

    def test_web_on(self):
        args = _build_parser().parse_args(["--web"])
        self.assertIs(args.web, True)

    def test_web_off(self):
        args = _build_parser().parse_args(["--no-web"])
        self.assertIs(args.web, False)


class TestFeatureFlags(unittest.TestCase):
    def test_defaults_are_none(self):
        args = _build_parser().parse_args([])
        self.assertIsNone(args.agents)
        self.assertIsNone(args.ssh)
        self.assertIsNone(args.mcp)
        self.assertFalse(args.yes_remote)

    def test_agents_flags(self):
        self.assertIs(
            _build_parser().parse_args(["--agents"]).agents, True
        )
        self.assertIs(
            _build_parser().parse_args(["--no-agents"]).agents, False
        )

    def test_ssh_flags(self):
        self.assertIs(_build_parser().parse_args(["--ssh"]).ssh, True)
        self.assertIs(_build_parser().parse_args(["--no-ssh"]).ssh, False)

    def test_mcp_flags(self):
        self.assertIs(_build_parser().parse_args(["--mcp"]).mcp, True)
        self.assertIs(_build_parser().parse_args(["--no-mcp"]).mcp, False)

    def test_yes_remote(self):
        self.assertTrue(_build_parser().parse_args(["--yes-remote"]).yes_remote)


class TestHeaderModel(unittest.TestCase):
    @patch("mico.__main__.resolve_model")
    def test_resolves_auto_to_server_model(self, resolve_model):
        resolve_model.return_value = (
            "/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
        )
        profile = Profile(name="qwen3-coder-30b", model="auto")

        self.assertEqual(
            _model_name_for_header(profile),
            "/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        )
        resolve_model.assert_called_once_with(profile)

    @patch("mico.__main__.resolve_model", side_effect=LLMError("server is down"))
    def test_falls_back_to_profile_when_server_is_unavailable(self, resolve_model):
        profile = Profile(name="qwen3-coder-30b", model="auto")

        self.assertEqual(_model_name_for_header(profile), "qwen3-coder-30b")
        resolve_model.assert_called_once_with(profile)


class TestTerminalInput(unittest.TestCase):
    @patch("mico.__main__.termios.tcsetattr")
    @patch("mico.__main__.termios.tcgetattr")
    @patch("mico.__main__.sys.stdin")
    def test_enables_iutf8(self, stdin, tcgetattr, tcsetattr):
        stdin.isatty.return_value = True
        stdin.fileno.return_value = 0
        attrs = [0, 0, 0, 0, 0, 0]
        tcgetattr.return_value = attrs

        self.assertEqual(_enable_utf8_input(), attrs)

        updated = tcsetattr.call_args.args[2]
        self.assertTrue(updated[0] & termios.IUTF8)
        self.assertFalse(attrs[0] & termios.IUTF8)

    @patch("mico.__main__.sys.stdin")
    def test_skips_non_tty(self, stdin):
        stdin.isatty.return_value = False

        self.assertIsNone(_enable_utf8_input())

    @patch("mico.__main__.termios.tcsetattr")
    @patch("mico.__main__.sys.stdin")
    def test_restores_terminal(self, stdin, tcsetattr):
        stdin.fileno.return_value = 0
        attrs = [0, 0, 0, 0, 0, 0]

        _restore_terminal(attrs)

        tcsetattr.assert_called_once_with(0, termios.TCSANOW, attrs)


class TestLineInteractiveInput(unittest.TestCase):
    def test_paste_is_read_as_one_multiline_text(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        text, _ = self._read_from_pty(
            ui, False, b"\x1b[200~def f():\n    return 1\n\x1b[201~"
        )
        self.assertEqual(text, "def f():\n    return 1\n")

    def test_backspace_inside_paste_is_literal(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        text, _ = self._read_from_pty(ui, False, b"\x1b[200~ab\x7fc\x1b[201~")
        self.assertEqual(text, "abc")

    def _read_from_pty(
        self, ui, line_style: bool, text: bytes, mode: str | None = None
    ) -> tuple[str, str]:
        master, slave = pty.openpty()
        ready = threading.Event()
        result: list[str] = []
        real_setcbreak = tty.setcbreak

        class Stdin:
            def fileno(self) -> int:
                return slave

            def isatty(self) -> bool:
                return True

        def set_cbreak(fd: int, when: int) -> None:
            real_setcbreak(fd, when)
            ready.set()

        def read_input() -> None:
            result.append(
                _read_line_interactive(ui, line_style=line_style, mode=mode)
            )

        try:
            with patch("mico.__main__.sys.stdin", Stdin()), patch(
                "mico.__main__.tty.setcbreak", side_effect=set_cbreak
            ):
                reader = threading.Thread(target=read_input)
                reader.start()
                if not ready.wait(2):
                    os.write(master, b"\n")
                    reader.join(2)
                    self.fail("line input did not enter cbreak mode")
                os.write(master, text + b"\r")
                reader.join(2)
                self.assertFalse(reader.is_alive(), "line input did not finish")
        finally:
            os.close(master)
            os.close(slave)

        return result[0], ui.stream.getvalue()

    def test_line_wrapped_input_is_redrawn_and_cleared(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=20)
        text, rendered = self._read_from_pty(
            ui, True, b"abcdefghijklmnopq"
        )
        self.assertEqual(text, "abcdefghijklmnopq")
        self.assertIn("Ваш запрос…", rendered)
        self.assertIn("▌ › abcdefghijklmnop", rendered)
        self.assertIn("▌   q", rendered)
        self.assertIn("\x1b[2K", rendered)

    def test_mode_label_renders_in_terminal_input(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        text, rendered = self._read_from_pty(
            ui, False, "привет".encode(), mode="build"
        )
        self.assertEqual(text, "привет")
        self.assertIn("│ build › ", rendered)
        self.assertIn("│ build › привет", rendered)

    def test_mode_label_renders_in_line_input(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=30)
        text, rendered = self._read_from_pty(ui, True, b"abc", mode="plan")
        self.assertEqual(text, "abc")
        self.assertIn("▌ plan › abc", rendered)

    def test_boxed_input_is_redrawn_and_cleared(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=20)
        text, rendered = self._read_from_pty(ui, False, b"abcdefghijklmnopq")
        self.assertEqual(text, "abcdefghijklmnopq")
        self.assertIn("Введите", rendered)
        self.assertIn("│ › abcdefghijklmn", rendered)
        self.assertIn("│   opq", rendered)
        self.assertIn("\x1b[2K", rendered)


class TestNormalizePaste(unittest.TestCase):
    def test_newlines_are_unified(self):
        self.assertEqual(_normalize_paste("a\r\nb\rc"), "a\nb\nc")

    def test_tabs_expand_and_controls_drop(self):
        self.assertEqual(_normalize_paste("a\tb"), "a   b")
        self.assertEqual(_normalize_paste("a\x03b\x00c"), "abc")


class TestReplInterrupt(unittest.TestCase):
    def test_interrupt_rolls_back_and_does_not_persist_partial_turn(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(name="test")
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            errors = io.StringIO()
            ui = UI(
                get_theme("terminal"),
                color=False,
                plain=True,
                stream=io.StringIO(),
                err_stream=errors,
            )
            read_inputs = iter(
                [("первый вопрос", None), ("прервать", None), ("/exit", None)]
            )
            seen_messages: list[list[dict]] = []
            calls = 0

            def fake_ask(
                profile, messages, schemas, context, registry, ui, **kwargs
            ):
                nonlocal calls
                seen_messages.append(messages)
                if calls == 0:
                    calls += 1
                    answer = {"role": "assistant", "content": "завершённый ответ"}
                    messages.append(answer)
                    return AgentResult(messages, "завершённый ответ", 1, 0, {}, "final")
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "partial", "function": {"name": "read_file"}}],
                    }
                )
                messages.append(
                    {"role": "tool", "tool_call_id": "partial", "content": "обрывок"}
                )
                raise KeyboardInterrupt

            with patch("mico.__main__._enable_utf8_input", return_value=None), patch(
                "mico.__main__._read_line_for_ui",
                side_effect=lambda *args: next(read_inputs),
            ), patch("mico.__main__._ask", side_effect=fake_ask), redirect_stdout(io.StringIO()):
                result = _run_repl(
                    profile,
                    config,
                    workspace,
                    False,
                    [],
                    ToolContext(workspace),
                    {},
                    ui,
                )

            self.assertEqual(result, 0)
            self.assertIn("Ход прерван и не сохранён", errors.getvalue())
            self.assertEqual(
                [message.get("role") for message in seen_messages[-1]],
                ["system", "user", "assistant"],
            )
            sessions = list(config.session_dir.glob("*.jsonl"))
            self.assertEqual(len(sessions), 1)
            loaded = load_session(sessions[0])
            self.assertEqual(
                [message.get("role") for message in loaded.messages],
                ["user", "assistant"],
            )
            self.assertNotIn("прервать", [message.get("content") for message in loaded.messages])

    def test_ctrl_c_at_input_cancels_input_but_keeps_repl_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(name="test")
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            errors = io.StringIO()
            ui = UI(
                get_theme("terminal"),
                color=False,
                plain=True,
                stream=io.StringIO(),
                err_stream=errors,
            )
            with patch("mico.__main__._enable_utf8_input", return_value=None), patch(
                "mico.__main__._read_line_for_ui",
                side_effect=[KeyboardInterrupt(), ("/exit", None)],
            ) as read_input, redirect_stdout(io.StringIO()):
                result = _run_repl(
                    profile,
                    config,
                    workspace,
                    False,
                    [],
                    ToolContext(workspace),
                    {},
                    ui,
                )

            self.assertEqual(result, 0)
            self.assertEqual(read_input.call_count, 2)
            self.assertIn("Ввод отменён", errors.getvalue())

class TestReplCommands(unittest.TestCase):
    def _run(self, config, profile, workspace, ui, inputs, ask, context=None):
        output = io.StringIO()
        tool_context = context or ToolContext(workspace)
        registry = default_tools(tool_context.mode)
        with patch("mico.__main__._enable_utf8_input", return_value=None), patch(
            "mico.__main__._read_line_for_ui", side_effect=inputs
        ), patch("mico.__main__._ask", side_effect=ask), redirect_stdout(output):
            result = _run_repl(
                profile,
                config,
                workspace,
                False,
                tool_schemas(registry),
                tool_context,
                registry,
                ui,
            )
        return result, output.getvalue()

    def _setup(self, workspace: Path):
        profile = Profile(name="test")
        config = Config(
            default_profile="test",
            session_dir=workspace / "sessions",
            profiles={"test": profile},
        )
        ui = UI(
            get_theme("terminal"),
            color=False,
            plain=True,
            stream=io.StringIO(),
            err_stream=io.StringIO(),
        )
        return config, profile, ui

    def _fake_ask(self, seen: list[list[str]]):
        def ask(profile, messages, schemas, context, registry, ui, **kwargs):
            seen.append(
                [m.get("content") for m in messages if m.get("role") == "user"]
            )
            answer = "ответ"
            messages.append({"role": "assistant", "content": answer})
            return AgentResult(messages, answer, 1, 0, {}, "final")

        return ask

    def test_help_lists_commands_and_exit_shows_resume_hint(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("привет", None), ("/help", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("/new", output)
            self.assertIn("/resume", output)
            self.assertIn("/delete", output)
            self.assertIn("/rename", output)
            self.assertIn("/mode", output)
            self.assertIn("/auto", output)
            self.assertIn("/tools", output)
            self.assertIn("Продолжить: /resume", output)

    def test_auto_command_toggles_and_resets_on_mode_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            context = ToolContext(workspace, mode="plan")
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("/auto", None),
                    ("/auto on", None),
                    ("/mode build", None),
                    ("/auto on", None),
                    ("/auto", None),
                    ("/auto off", None),
                    ("/auto", None),
                    ("/auto on", None),
                    ("/mode plan", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
                context,
            )

            self.assertEqual(result, 0)
            self.assertIn("Автоподтверждение: выкл", output)
            self.assertIn("только в build", ui.err_stream.getvalue())
            self.assertIn("Автоподтверждение включено", output)
            self.assertIn("Автоподтверждение: вкл", output)
            self.assertIn("Автоподтверждение выключено", output)
            self.assertIn("Автоподтверждение выключено.", output)
            self.assertFalse(context.approvals.auto)
            self.assertFalse(context.approvals.turn_approved)

    def test_auto_invalid_argument(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            context = ToolContext(workspace, mode="build")
            result, _output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/auto maybe", None), ("/exit", None)],
                self._fake_ask([]),
                context,
            )
            self.assertEqual(result, 0)
            self.assertIn("Неизвестный аргумент /auto", ui.err_stream.getvalue())
            self.assertFalse(context.approvals.auto)

    def test_auto_resets_on_new(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            context = ToolContext(workspace, mode="build")
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/auto on", None), ("/new", None), ("/exit", None)],
                self._fake_ask([]),
                context,
            )
            self.assertEqual(result, 0)
            self.assertIn("Автоподтверждение выключено.", output)
            self.assertFalse(context.approvals.auto)

    def test_new_message_resets_turn_approval(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            context = ToolContext(workspace, mode="build")
            context.approvals.turn_approved = True
            seen: list[bool] = []

            def ask(profile, messages, schemas, ctx, registry, ui, **kwargs):
                seen.append(ctx.approvals.turn_approved)
                ctx.approvals.turn_approved = True
                messages.append({"role": "assistant", "content": "ответ"})
                return AgentResult(messages, "ответ", 1, 0, {}, "final")

            result, _output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("первый", None), ("второй", None), ("/exit", None)],
                ask,
                context,
            )
            self.assertEqual(result, 0)
            self.assertEqual(seen, [False, False])

    def test_tools_lists_active_groups_and_schema_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/tools", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Инструменты (7)", output)
            self.assertIn(
                "core: bash, grep, list_files, read_file, write_file", output
            )
            self.assertIn("web: fetch_url, web_search", output)
            self.assertIn("схемы: ~", output)

    def test_tools_in_plan_hides_write_tool(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/tools", None), ("/exit", None)],
                self._fake_ask([]),
                ToolContext(workspace, mode="plan"),
            )

            self.assertEqual(result, 0)
            self.assertIn("Инструменты (7)", output)
            self.assertIn(
                "core: bash, grep, list_files, read_file, write_plan", output
            )
            self.assertNotIn("write_file", output)

    def test_tokens_shows_schema_estimate(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/tokens", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("оценка истории", output)
            self.assertIn("схемы инструментов", output)
            self.assertIn("всего", output)

    def test_mode_stays_plan_when_schema_budget_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            with patch(
                "mico.__main__.check_schema_budget",
                side_effect=ToolError("бюджет схем"),
            ):
                result, output = self._run(
                    config,
                    profile,
                    workspace,
                    ui,
                    [("/mode build", None), ("/tools", None), ("/exit", None)],
                    self._fake_ask([]),
                    ToolContext(workspace, mode="plan"),
                )

            self.assertEqual(result, 0)
            self.assertIn("Ошибка: бюджет схем", ui.err_stream.getvalue())
            self.assertIn("Инструменты (7)", output)

    def test_rename_active_session_and_exit_hint_shows_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("привет", None),
                    ("/rename Python Codewars", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("переименована: Python Codewars", output)
            self.assertIn("(Python Codewars)", output)
            (session_path,) = list(config.session_dir.glob("*.jsonl"))
            self.assertEqual(
                load_session(session_path).name, "Python Codewars"
            )

    def test_rename_selected_session_by_number_and_clear_by_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            ordered = list_sessions(config.session_dir)

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("/rename 1 numbered", None),
                    (f"/rename {ordered[1].id} -", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("переименована: numbered", output)
            self.assertIn("очищено", output)
            self.assertEqual(load_session(ordered[0].path).name, "numbered")
            self.assertEqual(load_session(ordered[1].path).name, "")

    def test_rename_selected_session_by_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            first = create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            rename_session(first, "old-name")

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/rename old-name new-name", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("переименована: new-name", output)
            self.assertEqual(load_session(first.path).name, "new-name")

    def test_rename_rejects_duplicate_name_case_insensitive(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            first = create_session(config.session_dir, workspace, profile)
            second = create_session(config.session_dir, workspace, profile)
            rename_session(first, "Python")

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/rename {second.id} python", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("уже занято", output)
            self.assertEqual(load_session(second.path).name, "")

    def test_rename_rejects_numeric_and_id_prefix_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "привет"})
            prefix = session.id[:9]

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    (f"/resume {session.id}", None),
                    ("/rename 123", None),
                    (f"/rename {prefix}", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("только из цифр", output)
            self.assertIn("префиксом ID", output)
            self.assertEqual(load_session(session.path).name, "")

    def test_rename_without_argument_prints_usage(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/rename", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Использование: /rename", output)

    def test_resume_and_delete_understand_session_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "привет"})
            rename_session(session, "Python Codewars")

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/resume python codewars", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn(f"Загружена сессия {session.id}", output)
            self.assertIn("(Python Codewars)", output)

    def test_delete_by_session_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            rename_session(session, "to-delete")

            with patch("builtins.input", return_value="y"):
                result, output = self._run(
                    config,
                    profile,
                    workspace,
                    ui,
                    [("/delete to-delete", None), ("/exit", None)],
                    self._fake_ask([]),
                )

            self.assertEqual(result, 0)
            self.assertIn(f"Удалена сессия {session.id}", output)
            self.assertFalse(session.path.exists())

    def test_new_starts_fresh_session_and_keeps_old(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            seen: list[list[str]] = []
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("первый", None), ("/new", None), ("второй", None), ("/exit", None)],
                self._fake_ask(seen),
            )

            self.assertEqual(result, 0)
            self.assertEqual(seen, [["первый"], ["второй"]])
            self.assertIn("Новая сессия:", output)
            self.assertEqual(len(list(config.session_dir.glob("*.jsonl"))), 2)

    def test_resume_restores_history_and_appends_to_same_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            self._run(
                config,
                profile,
                workspace,
                ui,
                [("первый", None), ("/exit", None)],
                self._fake_ask([]),
            )
            (session_path,) = list(config.session_dir.glob("*.jsonl"))
            session_id = load_session(session_path).id

            seen: list[list[str]] = []
            result, output = self._run(
                config,
                profile,
                workspace,
                self._setup(workspace)[2],
                [
                    (f"/resume {session_id}", None),
                    ("второй", None),
                    ("/exit", None),
                ],
                self._fake_ask(seen),
            )

            self.assertEqual(result, 0)
            self.assertIn("Загружена сессия", output)
            self.assertEqual(seen, [["первый", "второй"]])
            loaded = load_session(session_path)
            self.assertEqual(
                [message.get("role") for message in loaded.messages],
                ["user", "assistant", "user", "assistant"],
            )

    def test_resume_without_sessions_reports_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/resume", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Сессий для этой папки нет.", output)

    def test_resume_list_shows_name_and_last_user_snippet(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "привет из python"})
            append_message(session, {"role": "assistant", "content": "ответ"})
            rename_session(session, "python-codewars")

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/resume", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("python-codewars", output)
            self.assertIn("«привет из python»", output)

    def test_session_lists_mark_active_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("привет", None),
                    ("/resume", None),
                    ("/delete", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertEqual(output.count("(текущая)"), 2)

    def test_session_list_truncates_snippet_and_shows_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            long_session = create_session(config.session_dir, workspace, profile)
            append_message(long_session, {"role": "user", "content": "x" * 100})
            create_session(config.session_dir, workspace, profile)

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/resume", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("…", output)
            self.assertNotIn("x" * 60, output)
            self.assertIn("пусто", output)

    def test_resume_by_number_loads_second_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            sessions = list_sessions(config.session_dir)
            expected = sessions[1]
            other = sessions[0]
            seen: list[list[str]] = []

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/resume 2", None), ("второй", None), ("/exit", None)],
                self._fake_ask(seen),
            )

            self.assertEqual(result, 0)
            self.assertIn(f"Загружена сессия {expected.id}", output)
            self.assertEqual(seen, [["второй"]])
            self.assertEqual(
                [
                    message.get("content")
                    for message in load_session(expected.path).messages
                ],
                ["второй", "ответ"],
            )
            self.assertEqual(load_session(other.path).messages, [])

    def test_resume_out_of_range_number_does_not_match_id_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            date_prefix = session.id[:8]
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("/resume 2", None),
                    ("/resume 0", None),
                    (f"/resume {date_prefix}", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Нет сессии №2: всего 1.", output)
            self.assertIn("Нет сессии №0: всего 1.", output)
            self.assertIn("Похоже на префикс ID", output)
            self.assertNotIn("Загружена сессия", output)

    def test_resume_by_id_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            prefix = session.id[:9]
            seen: list[list[str]] = []

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {prefix}", None), ("вопрос", None), ("/exit", None)],
                self._fake_ask(seen),
            )

            self.assertEqual(result, 0)
            self.assertIn(f"Загружена сессия {session.id}", output)
            self.assertEqual(seen, [["вопрос"]])
            self.assertEqual(
                [
                    message.get("content")
                    for message in load_session(session.path).messages
                ],
                ["вопрос", "ответ"],
            )

    def test_resume_preview_shows_last_three_text_messages(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "старый вопрос"})
            append_message(session, {"role": "assistant", "content": "старый ответ"})
            append_message(
                session,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
            )
            append_message(
                session,
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "read_file",
                    "content": "tool result",
                },
            )
            append_message(session, {"role": "user", "content": "второй вопрос"})
            append_message(session, {"role": "assistant", "content": "второй ответ"})
            append_message(session, {"role": "user", "content": "третий вопрос"})
            append_message(session, {"role": "assistant", "content": "третий ответ"})

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {session.id}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("ASSISTANT: третий ответ", output)
            self.assertIn("USER: третий вопрос", output)
            self.assertIn("ASSISTANT: второй ответ", output)
            self.assertNotIn("второй вопрос", output)
            self.assertNotIn("старый вопрос", output)
            self.assertNotIn("tool result", output)
            self.assertLess(
                output.index("ASSISTANT: второй ответ"),
                output.index("USER: третий вопрос"),
            )
            self.assertLess(
                output.index("USER: третий вопрос"),
                output.index("ASSISTANT: третий ответ"),
            )

    def test_resume_preview_truncates_long_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "z" * 300})

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {session.id}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertEqual(output.count("USER:"), 1)
            self.assertNotIn("ASSISTANT:", output)
            self.assertIn("…", output)
            self.assertNotIn("z" * 210, output)

    def test_resume_preview_reports_empty_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {session.id}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("0 сообщений", output)
            self.assertIn("Текстовых сообщений нет.", output)

    def test_resume_current_session_does_not_reload(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("привет", None),
                    ("/resume 1", None),
                    ("/exit", None),
                ],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Это текущая сессия", output)
            self.assertIn("история уже в памяти", output)
            self.assertIn("USER: привет", output)
            self.assertIn("ASSISTANT: ответ", output)
            self.assertLess(
                output.index("USER: привет"),
                output.index("ASSISTANT: ответ"),
            )
            (session_path,) = list(config.session_dir.glob("*.jsonl"))
            self.assertEqual(len(load_session(session_path).messages), 2)

    def test_resume_ambiguous_prefix_lists_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            sessions = list_sessions(config.session_dir)
            prefix = sessions[0].id[:9]

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {prefix}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Неоднозначный ID", output)
            for session in sessions:
                self.assertIn(session.id, output)
            self.assertNotIn("Загружена сессия", output)

    def test_resume_hides_other_workspace_session_by_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            other = create_session(config.session_dir, workspace / "other", profile)

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/resume {other.id}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Сессия не найдена.", output)
            self.assertNotIn("Загружена сессия", output)

    def test_delete_lists_sessions_and_removes_by_number(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            newest, other = list_sessions(config.session_dir)

            with patch("builtins.input", return_value="y"):
                result, output = self._run(
                    config,
                    profile,
                    workspace,
                    ui,
                    [("/delete", None), ("/delete 1", None), ("/exit", None)],
                    self._fake_ask([]),
                )

            self.assertEqual(result, 0)
            self.assertIn("Сессии для текущей папки:", output)
            self.assertIn("Удалить: /delete <номер>, <ID> или <имя>", output)
            self.assertIn(f"Удалена сессия {newest.id}", output)
            remaining = list_sessions(config.session_dir)
            self.assertEqual([session.id for session in remaining], [other.id])

    def test_delete_by_id_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            prefix = session.id[:9]

            with patch("builtins.input", return_value="y"):
                result, output = self._run(
                    config,
                    profile,
                    workspace,
                    ui,
                    [(f"/delete {prefix}", None), ("/exit", None)],
                    self._fake_ask([]),
                )

            self.assertEqual(result, 0)
            self.assertIn(f"Удалена сессия {session.id}", output)
            self.assertEqual(list(config.session_dir.glob("*.jsonl")), [])

    def test_delete_declined_keeps_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)

            with patch("builtins.input", return_value="n"):
                result, output = self._run(
                    config,
                    profile,
                    workspace,
                    ui,
                    [(f"/delete {session.id}", None), ("/exit", None)],
                    self._fake_ask([]),
                )

            self.assertEqual(result, 0)
            self.assertIn("Удаление отменено.", output)
            self.assertTrue(session.path.exists())

    def test_delete_active_session_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("привет", None), ("/delete 1", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Это текущая сессия. Сначала /new.", output)
            self.assertEqual(len(list(config.session_dir.glob("*.jsonl"))), 1)

    def test_delete_unknown_number_reports_not_found(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/delete 99", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Сессия не найдена.", output)
            self.assertEqual(len(list(config.session_dir.glob("*.jsonl"))), 1)

    def test_delete_hides_other_workspace_sessions(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace / "other", profile)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [("/delete", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Сессий для этой папки нет.", output)
            self.assertEqual(len(list(config.session_dir.glob("*.jsonl"))), 1)

    def test_delete_hides_other_workspace_session_by_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            other = create_session(config.session_dir, workspace / "other", profile)
            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/delete {other.id}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Сессия не найдена.", output)
            self.assertTrue(other.path.exists())

    def test_delete_ambiguous_prefix_deletes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            create_session(config.session_dir, workspace, profile)
            create_session(config.session_dir, workspace, profile)
            sessions = list_sessions(config.session_dir)
            prefix = sessions[0].id[:9]

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [(f"/delete {prefix}", None), ("/exit", None)],
                self._fake_ask([]),
            )

            self.assertEqual(result, 0)
            self.assertIn("Неоднозначный ID", output)
            self.assertEqual(len(list(config.session_dir.glob("*.jsonl"))), 2)

    def test_mode_switches_tools_and_system_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            seen: list[tuple[str, list[str], str]] = []

            def ask(profile, messages, schemas, context, registry, ui, **kwargs):
                seen.append(
                    (context.mode, sorted(registry), messages[0]["content"])
                )
                messages.append({"role": "assistant", "content": "ответ"})
                return AgentResult(messages, "ответ", 1, 0, {}, "final")

            result, output = self._run(
                config,
                profile,
                workspace,
                ui,
                [
                    ("/mode", None),
                    ("первый", None),
                    ("/mode build", None),
                    ("второй", None),
                    ("/mode nope", None),
                    ("/exit", None),
                ],
                ask,
                ToolContext(workspace, mode="plan"),
            )

            self.assertEqual(result, 0)
            self.assertIn("Режим: plan", output)
            self.assertIn("Режим: build", output)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][0], "plan")
            self.assertEqual(
                seen[0][1],
                [
                    "bash",
                    "fetch_url",
                    "grep",
                    "list_files",
                    "read_file",
                    "web_search",
                    "write_plan",
                ],
            )
            self.assertIn("режиме plan", seen[0][2])
            self.assertEqual(seen[1][0], "build")
            self.assertIn("write_file", seen[1][1])
            self.assertIn("bash", seen[1][1])
            self.assertIn("режиме build", seen[1][2])


class TestAskMemory(unittest.TestCase):
    def _ui(self) -> UI:
        return UI(
            get_theme("terminal"),
            color=False,
            plain=True,
            stream=io.StringIO(),
            err_stream=io.StringIO(),
        )

    def test_ask_puts_recent_exact_path_into_system_note(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            (workspace / "modules").mkdir()
            (workspace / "modules" / "home-manager.nix").write_text(
                "{}\n", encoding="utf-8"
            )
            profile = Profile(name="test")
            context = ToolContext(workspace)
            registry = default_tools()
            messages = [
                {"role": "system", "content": system_prompt(workspace)},
                {"role": "user", "content": "покажи modules/home-manager.nix"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "modules/home-manager.nix"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "read_file",
                    "content": "1  {}",
                },
                {"role": "assistant", "content": "готово"},
                {"role": "user", "content": "покажи ещё раз home-manager.nix"},
            ]
            captured: dict = {}

            def fake_run_agent(profile, messages, tools=None, run_tool=None, **kwargs):
                captured["system"] = messages[0]["content"]
                return AgentResult(messages, "ок", 1, 0, {}, "final")

            with patch("mico.__main__.run_agent", side_effect=fake_run_agent):
                _ask(
                    profile,
                    messages,
                    tool_schemas(registry),
                    context,
                    registry,
                    self._ui(),
                )

            self.assertIn("Недавние файлы", captured["system"])
            self.assertIn("modules/home-manager.nix", captured["system"])

    def test_ask_puts_latest_plan_and_plan_dir_into_system_note(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            plans = Path(temporary) / "plans"
            plans.mkdir()
            profile = Profile(name="test")
            context = ToolContext(workspace, plan_dir=plans)
            registry = default_tools()
            messages = [
                {"role": "system", "content": system_prompt(workspace)},
                {"role": "user", "content": "составь план"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {
                                "name": "write_plan",
                                "arguments": '{"title": "План", "content": "шаг"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "write_plan",
                    "content": f"План сохранён: {plans / 'plan.md'}",
                },
                {"role": "assistant", "content": "готово"},
                {"role": "user", "content": "покажи план"},
            ]
            captured: dict = {}

            def fake_run_agent(profile, messages, tools=None, run_tool=None, **kwargs):
                captured["system"] = messages[0]["content"]
                return AgentResult(messages, "ок", 1, 0, {}, "final")

            with patch("mico.__main__.run_agent", side_effect=fake_run_agent):
                _ask(
                    profile,
                    messages,
                    tool_schemas(registry),
                    context,
                    registry,
                    self._ui(),
                )

            self.assertIn("Папка планов mico:", captured["system"])
            self.assertIn("Последний сохранённый план:", captured["system"])
            self.assertIn(str(plans / "plan.md"), captured["system"])

    def test_ask_does_not_remember_failed_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(name="test")
            context = ToolContext(workspace)
            registry = default_tools()
            messages = [
                {"role": "system", "content": system_prompt(workspace)},
                {"role": "user", "content": "покажи нет-такого.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "нет-такого.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "read_file",
                    "content": "Ошибка инструмента: Файл не найден: нет-такого.py",
                },
                {"role": "user", "content": "привет"},
            ]
            captured: dict = {}

            def fake_run_agent(profile, messages, tools=None, run_tool=None, **kwargs):
                captured["system"] = messages[0]["content"]
                return AgentResult(messages, "ок", 1, 0, {}, "final")

            with patch("mico.__main__.run_agent", side_effect=fake_run_agent):
                _ask(
                    profile,
                    messages,
                    tool_schemas(registry),
                    context,
                    registry,
                    self._ui(),
                )

            self.assertNotIn("нет-такого.py", captured["system"])


class TestSessionMetrics(unittest.TestCase):
    def _ui(self) -> UI:
        return UI(
            get_theme("terminal"),
            color=False,
            plain=True,
            stream=io.StringIO(),
            err_stream=io.StringIO(),
        )

    def _fake_run_agent(self):
        def fake_chat(profile, messages, tools=None, **kwargs):
            return (
                {"role": "assistant", "content": "ответ"},
                {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                    "duration_ms": 42.5,
                    "finish_reason": "stop",
                    "timings": {
                        "predicted_ms": 30.0,
                        "predicted_per_second": 100.0,
                    },
                },
            )

        def fake_run_agent(
            profile, messages, tools=None, run_tool=None, **kwargs
        ):
            return agent_run_agent(
                profile,
                messages,
                tools,
                run_tool,
                chat_fn=fake_chat,
                **kwargs,
            )

        return fake_run_agent

    def _assert_metrics(self, path: Path) -> None:
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        messages = [record for record in records if record["type"] == "message"]
        self.assertEqual(
            [record["message"]["role"] for record in messages],
            ["user", "assistant"],
        )
        for record in messages:
            self.assertIsInstance(record.get("at"), str)
            self.assertIn("T", record["at"])
            self.assertNotIn("at", record["message"])
        self.assertLessEqual(messages[0]["at"], messages[1]["at"])
        calls = [
            record for record in records if record["type"] == "llm_call"
        ]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIn("T", call["at"])
        self.assertEqual(call["duration_ms"], 42.5)
        self.assertEqual(call["finish_reason"], "stop")
        self.assertEqual(
            call["usage"],
            {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        )
        self.assertEqual(
            call["timings"],
            {"predicted_ms": 30.0, "predicted_per_second": 100.0},
        )
        self.assertNotIn("content", call)

    def test_repl_writes_at_and_llm_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(name="test")
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            ui = self._ui()
            with patch(
                "mico.__main__._enable_utf8_input", return_value=None
            ), patch(
                "mico.__main__._read_line_for_ui",
                side_effect=[("привет", None), ("/exit", None)],
            ), patch(
                "mico.__main__.run_agent",
                side_effect=self._fake_run_agent(),
            ), redirect_stdout(io.StringIO()):
                result = _run_repl(
                    profile,
                    config,
                    workspace,
                    False,
                    [],
                    ToolContext(workspace),
                    {},
                    ui,
                )
            self.assertEqual(result, 0)
            files = list(config.session_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            self._assert_metrics(files[0])

    def test_run_once_writes_at_and_llm_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(name="test")
            ui = self._ui()
            with patch(
                "mico.__main__.run_agent",
                side_effect=self._fake_run_agent(),
            ), redirect_stdout(io.StringIO()):
                code = _run_once(
                    profile,
                    "привет",
                    False,
                    workspace,
                    [],
                    ToolContext(workspace),
                    {},
                    ui,
                    session_dir=workspace / "sessions",
                )
            self.assertEqual(code, 0)
            files = list((workspace / "sessions").glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            self._assert_metrics(files[0])


if __name__ == "__main__":
    unittest.main()
