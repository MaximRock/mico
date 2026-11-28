from __future__ import annotations

import io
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

from mico.agent import AgentResult
from mico.__main__ import (
    _ask,
    _build_parser,
    _enable_utf8_input,
    _model_name_for_header,
    _normalize_paste,
    _print_answer,
    _read_line,
    _read_line_interactive,
    _run_repl,
    _restore_terminal,
    _selected_width,
)
from mico.config import Config, ConfigError, Profile
from mico.llm import LLMError
from mico.session import create_session, list_sessions, load_session
from mico.themes import get_theme
from mico.tools import ToolContext, default_tools, system_prompt, tool_schemas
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

            def fake_ask(profile, messages, schemas, context, registry, ui):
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
        with patch("mico.__main__._enable_utf8_input", return_value=None), patch(
            "mico.__main__._read_line_for_ui", side_effect=inputs
        ), patch("mico.__main__._ask", side_effect=ask), redirect_stdout(output):
            result = _run_repl(
                profile,
                config,
                workspace,
                False,
                [],
                tool_context,
                default_tools(tool_context.mode),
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
        def ask(profile, messages, schemas, context, registry, ui):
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
            self.assertIn("Продолжить: /resume", output)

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
            self.assertIn("Удалить: /delete <номер> или /delete <id>", output)
            self.assertIn(f"Удалена сессия {newest.id}", output)
            remaining = list_sessions(config.session_dir)
            self.assertEqual([session.id for session in remaining], [other.id])

    def test_delete_by_id_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            session = create_session(config.session_dir, workspace, profile)
            prefix = session.id[:8]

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

    def test_mode_switches_tools_and_system_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            config, profile, ui = self._setup(workspace)
            seen: list[tuple[str, list[str], str]] = []

            def ask(profile, messages, schemas, context, registry, ui):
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
                ["fetch_url", "grep", "list_files", "read_file", "web_search"],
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


if __name__ == "__main__":
    unittest.main()
