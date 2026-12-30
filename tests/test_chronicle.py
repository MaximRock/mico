from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.__main__ import _compact_if_needed, _run_repl
from mico.agent import AgentResult, run_agent as agent_run_agent
from mico.agents import load_agents as load_agents_impl
from mico.chronicle import (
    compact_history,
    fallback_chronicle,
    parse_chronicle,
    should_compact,
    split_messages,
)
from mico.config import Config, Profile
from mico.context import (
    CONTEXT_SAFETY_MARGIN,
    estimate_messages,
    request_fits,
)
from mico.session import (
    append_chronicle,
    append_message,
    create_session,
    load_session,
    restore_messages,
)
from mico.tools import ToolContext, default_tools
from mico.ui import UI
from mico.themes import get_theme
from mico.tools import system_prompt


def make_profile() -> Profile:
    return Profile(
        name="test",
        context=16384,
        input_budget=4000,
        max_tokens=512,
    )


def make_turns(count: int, size: int = 900) -> list[dict]:
    messages: list[dict] = []
    for index in range(count):
        messages.append(
            {
                "role": "user",
                "content": f"вопрос {index} " + "а" * size,
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"ответ {index} " + "б" * size,
            }
        )
    return messages


def make_ui() -> UI:
    return UI(
        get_theme("terminal"),
        color=False,
        plain=True,
        stream=io.StringIO(),
        err_stream=io.StringIO(),
    )


class TestChronicleSession(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "sessions"
        self.workspace = Path("/tmp/project")
        self.profile = make_profile()

    def tearDown(self):
        self.temp.cleanup()

    def test_append_and_load_chronicle_keeps_all_messages(self):
        session = create_session(self.directory, self.workspace, self.profile)
        append_message(session, {"role": "user", "content": "первый"})
        append_message(session, {"role": "assistant", "content": "ответ"})
        append_message(session, {"role": "user", "content": "второй"})
        append_message(session, {"role": "assistant", "content": "ответ 2"})
        append_chronicle(session, "## Хроника хода\n### Цель\nтест", 2)

        loaded = load_session(session.path)
        self.assertEqual(loaded.chronicle, "## Хроника хода\n### Цель\nтест")
        self.assertEqual(loaded.chronicle_covers, 2)
        self.assertEqual(len(loaded.messages), 4)
        self.assertEqual(
            [message["content"] for message in restore_messages(loaded)],
            ["второй", "ответ 2"],
        )

    def test_session_without_chronicle_restores_all_messages(self):
        session = create_session(self.directory, self.workspace, self.profile)
        append_message(session, {"role": "user", "content": "привет"})
        loaded = load_session(session.path)
        self.assertEqual(loaded.chronicle, "")
        self.assertEqual(restore_messages(loaded), loaded.messages)

    def test_restore_after_new_messages_following_chronicle(self):
        session = create_session(self.directory, self.workspace, self.profile)
        append_message(session, {"role": "user", "content": "старый"})
        append_chronicle(session, "## Хроника хода", 1)
        append_message(session, {"role": "user", "content": "новый"})
        loaded = load_session(session.path)
        self.assertEqual(
            [message["content"] for message in restore_messages(loaded)],
            ["новый"],
        )

    def test_append_chronicle_rejects_empty_text_and_negative_covers(self):
        session = create_session(self.directory, self.workspace, self.profile)
        with self.assertRaisesRegex(Exception, "пустой"):
            append_chronicle(session, "   ", 0)
        with self.assertRaisesRegex(Exception, ">= 0"):
            append_chronicle(session, "текст", -1)


class TestChronicleCompaction(unittest.TestCase):
    def test_parse_chronicle_strips_code_fence_and_rejects_bad(self):
        self.assertEqual(parse_chronicle("  текст  "), "текст")
        self.assertEqual(
            parse_chronicle("```markdown\n## Хроника хода\n```"),
            "## Хроника хода",
        )
        self.assertIsNone(parse_chronicle(""))
        self.assertIsNone(parse_chronicle("x" * 6000))

    def test_should_compact_false_for_short_history(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "привет"},
            {"role": "assistant", "content": "здравствуй"},
        ]
        self.assertFalse(should_compact(profile, messages, []))

    def test_should_compact_true_over_threshold_with_old_turns(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            *make_turns(6),
            {"role": "user", "content": "текущий вопрос"},
        ]
        self.assertTrue(should_compact(profile, messages, []))

    def test_should_compact_uses_actual_prompt_tokens(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            *make_turns(4),
            {"role": "user", "content": "текущий вопрос"},
        ]
        self.assertLess(estimate_messages(messages, []), 2988)
        self.assertFalse(should_compact(profile, messages, []))
        self.assertTrue(
            should_compact(
                profile, messages, [], actual_prompt_tokens=3300
            )
        )
        limit = (
            profile.input_budget - profile.max_tokens - CONTEXT_SAFETY_MARGIN
        )
        self.assertFalse(
            should_compact(
                profile, messages, [], actual_prompt_tokens=limit
            )
        )
        self.assertTrue(
            should_compact(
                profile, messages, [], actual_prompt_tokens=limit + 1
            )
        )

    def test_should_compact_reserve_triggers_below_threshold(self):
        profile = make_profile()
        old_assistant = {"role": "assistant", "content": "а" * 9000}
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "старый"},
            old_assistant,
            {"role": "user", "content": "сейчас"},
        ]
        estimated = estimate_messages(messages, [])
        self.assertLess(estimated, int(profile.input_budget * 0.80))
        self.assertFalse(request_fits(profile, messages, []))
        self.assertTrue(should_compact(profile, messages, []))

    def test_should_compact_false_with_enough_headroom(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "старый"},
            {"role": "assistant", "content": "а" * 6600},
            {"role": "user", "content": "сейчас"},
        ]
        self.assertTrue(request_fits(profile, messages, []))
        self.assertFalse(should_compact(profile, messages, []))

    def test_split_keeps_complete_recent_turns(self):
        messages = [
            {"role": "user", "content": "старый"},
            {"role": "assistant", "content": "старый ответ"},
            *make_turns(3, size=2500),
        ]
        old, recent = split_messages(messages, 2000)
        self.assertTrue(old)
        self.assertTrue(recent)
        self.assertEqual(recent[-1]["role"], "assistant")
        self.assertEqual(len(old) + len(recent), len(messages))

    def test_compact_history_asks_model_without_tools_and_saves_result(self):
        profile = make_profile()
        old_user = {
            "role": "user",
            "content": "нужно создать сайт по продаже памятников",
        }
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "write_plan",
                        "arguments": '{"title":"План","content":"..."}',
                    },
                }
            ],
        }
        tool_result = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "write_plan",
            "content": "План сохранён: /tmp/plan.md",
        }
        messages = [
            {"role": "system", "content": "SYS"},
            old_user,
            tool_call,
            tool_result,
            *make_turns(5),
            {"role": "user", "content": "последний вопрос"},
            {"role": "assistant", "content": "последний ответ"},
        ]
        captured: list[tuple] = []

        def fake_chat(profile, request, tools=None, **kwargs):
            captured.append((request, tools, kwargs))
            return (
                {
                    "role": "assistant",
                    "content": (
                        "```markdown\n## Хроника хода\n"
                        "### План в работе\n- переписать план\n```"
                    ),
                },
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "duration_ms": 321.5,
                    "finish_reason": "stop",
                    "timings": {"prompt_ms": 200.0, "predicted_ms": 100.0},
                },
            )

        result = compact_history(
            profile,
            messages,
            ["schemas"],
            previous_chronicle="Пожелание: без золота и бронзы.",
            chat_fn=fake_chat,
        )
        self.assertIsNotNone(result)
        self.assertFalse(result.used_fallback)
        self.assertIn("## Хроника хода", result.chronicle)
        self.assertTrue(result.dropped_messages)
        self.assertEqual(result.kept_messages[0], messages[0])
        self.assertEqual(result.kept_messages[-1], messages[-1])
        self.assertEqual(len(captured), 1)
        request, tools, kwargs = captured[0]
        self.assertIsNone(tools)
        self.assertEqual(kwargs.get("max_tokens"), 1024)
        self.assertIn("Пожелание: без золота и бронзы.", request[1]["content"])
        self.assertIn("нужно создать сайт по продаже памятников", request[1]["content"])
        self.assertIn("write_plan", request[1]["content"])
        self.assertIn("План сохранён", request[1]["content"])
        self.assertEqual(result.call["purpose"], "chronicle")
        self.assertIsNone(result.call["error"])
        self.assertTrue(result.call["at"].endswith("+00:00"))
        self.assertEqual(result.call["duration_ms"], 321.5)
        self.assertEqual(result.call["finish_reason"], "stop")
        self.assertEqual(
            result.call["usage"],
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )
        self.assertEqual(
            result.call["timings"],
            {"prompt_ms": 200.0, "predicted_ms": 100.0},
        )

    def test_compact_history_falls_back_on_empty_length_or_error(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "важная реплика"},
            *make_turns(6),
        ]

        def empty_chat(profile, request, tools=None, **kwargs):
            return ({"role": "assistant", "content": ""}, {"finish_reason": "stop"})

        def length_chat(profile, request, tools=None, **kwargs):
            return (
                {"role": "assistant", "content": "## Хроника хода"},
                {"finish_reason": "length"},
            )

        def failing_chat(profile, request, tools=None, **kwargs):
            raise RuntimeError("сервер недоступен")

        for fake_chat in (empty_chat, length_chat, failing_chat):
            with self.subTest(fake_chat=fake_chat.__name__):
                result = compact_history(
                    profile,
                    messages,
                    previous_chronicle="Старое решение",
                    chat_fn=fake_chat,
                )
                self.assertIsNotNone(result)
                self.assertTrue(result.used_fallback)
                self.assertIsNotNone(result.fallback_reason)
                self.assertIn("Старое решение", result.chronicle)
                self.assertIn("важная реплика", result.chronicle)
                self.assertTrue(result.dropped_messages)
                self.assertGreater(len(result.calls), 1)
                self.assertEqual(result.call, result.calls[-1])
                self.assertTrue(
                    all(
                        call["purpose"] == "chronicle"
                        for call in result.calls
                    )
                )
                self.assertEqual(result.call["purpose"], "chronicle")
                if fake_chat is failing_chat:
                    self.assertEqual(result.call["duration_ms"], 0.0)
                    self.assertIsNone(result.call["finish_reason"])
                    self.assertEqual(result.call["usage"], {})
                    self.assertEqual(result.call["timings"], {})
                    self.assertIn("RuntimeError", result.call["error"])
                    self.assertIn("сервер недоступен", result.call["error"])
                elif fake_chat is length_chat:
                    self.assertEqual(result.call["finish_reason"], "length")
                    self.assertIn("обрезан", result.call["error"])
                else:
                    self.assertEqual(result.call["finish_reason"], "stop")
                    self.assertIn("разобрать", result.call["error"])

    def test_compact_history_error_is_short(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "важная реплика"},
            *make_turns(6),
        ]

        def failing_chat(profile, request, tools=None, **kwargs):
            raise ValueError("длинная ошибка\n" + "x" * 1000)

        result = compact_history(profile, messages, chat_fn=failing_chat)
        self.assertIsNotNone(result)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.call["purpose"], "chronicle")
        self.assertIn("ValueError:", result.call["error"])
        self.assertLessEqual(len(result.call["error"]), 500)
        self.assertNotIn("\n", result.call["error"])

    def test_compact_history_retries_in_chunks_after_length(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            *make_turns(6),
            {"role": "user", "content": "текущий вопрос"},
        ]
        calls: list[dict] = []
        requests: list[str] = []

        def fake_chat(profile, request, tools=None, **kwargs):
            requests.append(request[1]["content"])
            calls.append(
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "duration_ms": 10.0,
                    "finish_reason": "stop",
                }
            )
            if len(calls) == 1:
                calls[-1]["finish_reason"] = "length"
                return (
                    {"role": "assistant", "content": "## Хроника хода"},
                    calls[-1],
                )
            return (
                {
                    "role": "assistant",
                    "content": (
                        "## Хроника хода\n### Цель\n"
                        f"часть {len(calls)}"
                    ),
                },
                calls[-1],
            )

        result = compact_history(profile, messages, chat_fn=fake_chat)
        self.assertIsNotNone(result)
        self.assertFalse(result.used_fallback)
        self.assertIsNone(result.fallback_reason)
        self.assertGreater(len(result.calls), 2)
        self.assertEqual(len(result.calls), len(calls))
        self.assertEqual(result.calls[0]["finish_reason"], "length")
        self.assertIn("обрезан", result.calls[0]["error"])
        self.assertTrue(
            all(call["error"] is None for call in result.calls[1:])
        )
        self.assertTrue(
            all(
                call["purpose"] == "chronicle"
                for call in result.calls
            )
        )
        self.assertIn("часть", result.chronicle)
        self.assertEqual(result.call, result.calls[-1])
        self.assertNotIn(requests[0], requests[1:])
        self.assertTrue(
            all(len(text) < len(requests[0]) for text in requests[1:])
        )
        self.assertTrue(
            all(
                first != second
                for first, second in zip(requests, requests[1:])
            )
        )
        self.assertTrue(
            any("Прежняя хроника" in text for text in requests[2:])
        )

    def test_compact_history_single_old_message_falls_back_without_repeat(self):
        profile = make_profile()
        old_user = {
            "role": "user",
            "content": "старое " + "а" * 6300,
        }
        current_user = {"role": "user", "content": "текущий вопрос"}
        messages = [
            {"role": "system", "content": "SYS"},
            old_user,
            current_user,
        ]
        requests: list[list[dict]] = []

        def fake_chat(profile, request, tools=None, **kwargs):
            requests.append(request)
            return (
                {"role": "assistant", "content": "## Хроника хода"},
                {"finish_reason": "length"},
            )

        result = compact_history(profile, messages, chat_fn=fake_chat)
        self.assertIsNotNone(result)
        self.assertTrue(result.used_fallback)
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.dropped_messages, [old_user])
        self.assertEqual(result.kept_messages[-1], current_user)
        self.assertEqual(result.calls[0]["purpose"], "chronicle")
        self.assertIn("обрезан", result.calls[0]["error"])
        self.assertIn("старое", result.chronicle)

    def test_compact_history_splits_failed_chunk_into_smaller_parts(self):
        profile = make_profile()
        messages = [
            {"role": "system", "content": "SYS"},
            *make_turns(6),
            {"role": "user", "content": "текущий вопрос"},
        ]
        calls: list[dict] = []
        requests: list[str] = []

        def fake_chat(profile, request, tools=None, **kwargs):
            content = request[1]["content"]
            requests.append(content)
            if content.count("ПОЛЬЗОВАТЕЛЬ:") > 1:
                call = {
                    "prompt_tokens": 100,
                    "finish_reason": "length",
                }
                calls.append(call)
                return (
                    {"role": "assistant", "content": "## Хроника хода"},
                    call,
                )
            call = {
                "prompt_tokens": 100,
                "finish_reason": "stop",
            }
            calls.append(call)
            return (
                {
                    "role": "assistant",
                    "content": (
                        "## Хроника хода\n### Цель\n"
                        f"часть {len(calls)}"
                    ),
                },
                call,
            )

        result = compact_history(profile, messages, chat_fn=fake_chat)
        self.assertIsNotNone(result)
        self.assertFalse(result.used_fallback)
        self.assertGreater(len(result.calls), 2)
        self.assertIn("обрезан", result.calls[0]["error"])
        self.assertLess(
            min(len(request) for request in requests[1:]),
            len(requests[0]),
        )
        self.assertIn("часть", result.chronicle)

    def test_fallback_chronicle_includes_paths(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"docs/plan.md"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "read_file",
                "content": "1  текст",
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "name": "write_plan",
                "content": "План сохранён: /tmp/plans/last-plan.md",
            },
            {"role": "user", "content": "сделай шаг"},
        ]
        text = fallback_chronicle("", messages)
        self.assertIn("сделай шаг", text)
        self.assertIn("docs/plan.md", text)
        self.assertIn("/tmp/plans/last-plan.md", text)

    def test_compact_if_needed_updates_messages_context_and_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = make_profile()
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            session = create_session(config.session_dir, workspace, profile)
            context = ToolContext(workspace=workspace)
            ui = make_ui()
            system = {"role": "system", "content": "SYS"}
            turns = make_turns(6)
            messages = [system, *turns, {"role": "user", "content": "последний"}]
            for message in messages[1:]:
                append_message(session, message)
            captured: list[dict] = []

            def fake_chat(profile, request, tools=None, **kwargs):
                captured.append({"request": request, "tools": tools})
                return (
                    {
                        "role": "assistant",
                        "content": (
                            "## Хроника хода\n### Цель\nсайт памятников\n"
                            "### План в работе\n- план дизайна"
                        ),
                    },
                    {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                        "duration_ms": 321.5,
                        "finish_reason": "stop",
                        "timings": {"predicted_ms": 100.0},
                    },
                )

            with patch("mico.chronicle.chat", side_effect=fake_chat):
                new_context = _compact_if_needed(
                    profile, messages, [], context, session, ui
                )

            self.assertEqual(len(captured), 1)
            self.assertIn("сайт памятников", new_context.chronicle)
            self.assertIn("Краткая хроника хода", messages[0]["content"])
            self.assertIn("план дизайна", messages[0]["content"])
            self.assertGreater(session.chronicle_covers, 0)
            loaded = load_session(session.path)
            self.assertIn("сайт памятников", loaded.chronicle)
            restored = restore_messages(loaded)
            self.assertEqual(restored, messages[1:])
            self.assertNotIn("вопрос 0", " ".join(
                str(message.get("content") or "") for message in restored
            ))
            records = [
                json.loads(line)
                for line in session.path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [record["type"] for record in records[-2:]],
                ["llm_call", "chronicle"],
            )
            call = records[-2]
            self.assertEqual(call["purpose"], "chronicle")
            self.assertIsNone(call["error"])
            self.assertEqual(call["duration_ms"], 321.5)
            self.assertEqual(call["usage"]["total_tokens"], 120)
            self.assertEqual(call["timings"], {"predicted_ms": 100.0})

    def test_compact_if_needed_writes_all_chronicle_calls_and_prints_notice(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = make_profile()
            session = create_session(
                workspace / "sessions", workspace, profile
            )
            context = ToolContext(workspace=workspace)
            ui = make_ui()
            messages = [
                {"role": "system", "content": "SYS"},
                *make_turns(6),
                {"role": "user", "content": "последний"},
            ]
            calls: list[int] = []

            def fake_chat(profile, request, tools=None, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    return (
                        {"role": "assistant", "content": "## Хроника хода"},
                        {
                            "finish_reason": "length",
                            "prompt_tokens": 100,
                        },
                    )
                return (
                    {
                        "role": "assistant",
                        "content": (
                            "## Хроника хода\n### Цель\n"
                            f"кусок {len(calls)}"
                        ),
                    },
                    {
                        "finish_reason": "stop",
                        "prompt_tokens": 100,
                    },
                )

            with patch("mico.chronicle.chat", side_effect=fake_chat):
                new_context = _compact_if_needed(
                    profile, messages, [], context, session, ui
                )

            self.assertIn("Сжимаю историю…", ui.err_stream.getvalue())
            self.assertIn("кусок", new_context.chronicle)
            records = [
                json.loads(line)
                for line in session.path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            llm_calls = [
                record for record in records if record["type"] == "llm_call"
            ]
            self.assertGreater(len(llm_calls), 1)
            self.assertEqual(llm_calls[0]["purpose"], "chronicle")
            self.assertIsNotNone(llm_calls[0]["error"])
            self.assertTrue(
                all(
                    call["purpose"] == "chronicle"
                    for call in llm_calls
                )
            )
            self.assertTrue(
                any(call["error"] is None for call in llm_calls)
            )
            self.assertEqual(records[-1]["type"], "chronicle")
            self.assertEqual(records[-1]["text"], new_context.chronicle)
            self.assertGreater(records[-1]["covers"], 0)
            self.assertEqual(session.chronicle_covers, records[-1]["covers"])

    def test_compact_if_needed_without_session_still_compacts_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = make_profile()
            context = ToolContext(workspace=workspace)
            ui = make_ui()
            messages = [
                {"role": "system", "content": "SYS"},
                *make_turns(6),
                {"role": "user", "content": "последний"},
            ]

            def fake_chat(profile, request, tools=None, **kwargs):
                return (
                    {
                        "role": "assistant",
                        "content": "## Хроника хода\n### Цель\nбез сессии",
                    },
                    {"finish_reason": "stop"},
                )

            with patch("mico.chronicle.chat", side_effect=fake_chat):
                new_context = _compact_if_needed(
                    profile, messages, [], context, None, ui
                )

            self.assertIn("без сессии", new_context.chronicle)
            self.assertIn("без сессии", messages[0]["content"])
            self.assertIn("Краткая хроника хода", messages[0]["content"])

    def test_compact_if_needed_writes_failed_chronicle_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = make_profile()
            session = create_session(
                workspace / "sessions", workspace, profile
            )
            context = ToolContext(workspace=workspace)
            messages = [
                {"role": "system", "content": "SYS"},
                *make_turns(6),
                {"role": "user", "content": "последний"},
            ]

            def failing_chat(profile, request, tools=None, **kwargs):
                raise RuntimeError("сервер недоступен")

            with patch("mico.chronicle.chat", side_effect=failing_chat):
                new_context = _compact_if_needed(
                    profile, messages, [], context, session, make_ui()
                )

            self.assertIn("Хроника хода (кратко)", new_context.chronicle)
            records = [
                json.loads(line)
                for line in session.path.read_text(encoding="utf-8").splitlines()
            ]
            calls = [
                record for record in records if record["type"] == "llm_call"
            ]
            self.assertGreater(len(calls), 1)
            for call in calls:
                self.assertEqual(call["purpose"], "chronicle")
                self.assertEqual(call["usage"], {})
                self.assertEqual(call["timings"], {})
                self.assertIsNone(call["finish_reason"])
                self.assertIn("RuntimeError", call["error"])
                self.assertIn("сервер недоступен", call["error"])
            self.assertEqual(records[-1]["type"], "chronicle")
            self.assertIn("Хроника хода (кратко)", records[-1]["text"])

    def test_system_prompt_includes_chronicle(self):
        prompt = system_prompt(
            Path("/tmp/work"),
            chronicle="## Хроника хода\n### Цель\nтест",
        )
        self.assertIn("Краткая хроника хода", prompt)
        self.assertIn("### Цель", prompt)


class TestChronicleRepl(unittest.TestCase):
    def _run(self, workspace, profile, config, inputs, ask):
        ui = make_ui()
        context = ToolContext(workspace=workspace)
        output = io.StringIO()
        with patch(
            "mico.__main__._enable_utf8_input", return_value=None
        ), patch(
            "mico.__main__._read_line_for_ui", side_effect=inputs
        ), patch("mico.__main__._ask", side_effect=ask), patch(
            "sys.stdout", output
        ):
            result = _run_repl(
                profile,
                config,
                workspace,
                False,
                [],
                context,
                {},
                ui,
            )
        return result, output.getvalue()

    def test_repl_compacts_old_chat_and_uses_chronicle(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(
                name="test",
                context=16384,
                input_budget=4000,
                max_tokens=512,
            )
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            seen: list[list[dict]] = []

            def ask(profile, messages, schemas, context, registry, ui, **kwargs):
                seen.append([dict(message) for message in messages])
                answer = "ответ " + "о" * 4500
                messages.append({"role": "assistant", "content": answer})
                return AgentResult(messages, answer, 1, 0, {}, "final")

            def fake_chat(profile, request, tools=None, **kwargs):
                return (
                    {
                        "role": "assistant",
                        "content": (
                            "## Хроника хода\n### Цель\n"
                            "запомнить старый чат"
                        ),
                    },
                    {"finish_reason": "stop"},
                )

            with patch("mico.chronicle.chat", side_effect=fake_chat):
                result, _ = self._run(
                    workspace,
                    profile,
                    config,
                    [("раз", None), ("два", None), ("три", None), ("/exit", None)],
                    ask,
                )

            self.assertEqual(result, 0)
            self.assertEqual(len(seen), 3)
            last = seen[-1]
            self.assertIn("Краткая хроника хода", last[0]["content"])
            self.assertIn("запомнить старый чат", last[0]["content"])
            user_texts = [
                message["content"]
                for message in last
                if message.get("role") == "user"
            ]
            self.assertIn("три", user_texts)
            self.assertNotIn("раз", user_texts)
            (path,) = list(config.session_dir.glob("*.jsonl"))
            loaded = load_session(path)
            self.assertIn("запомнить старый чат", loaded.chronicle)
            self.assertGreater(loaded.chronicle_covers, 0)
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertIn(
                "chronicle",
                [
                    record.get("purpose")
                    for record in records
                    if record.get("type") == "llm_call"
                ],
            )

    def test_resume_restores_chronicle_and_messages_after_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            profile = Profile(
                name="test",
                context=16384,
                input_budget=4000,
                max_tokens=512,
            )
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            session = create_session(config.session_dir, workspace, profile)
            append_message(session, {"role": "user", "content": "старое"})
            append_message(session, {"role": "assistant", "content": "старый ответ"})
            append_message(session, {"role": "user", "content": "свежее"})
            append_message(session, {"role": "assistant", "content": "свежий ответ"})
            append_chronicle(
                session,
                "## Хроника хода\n### Цель\nвернуть план",
                2,
            )
            seen: list[list[dict]] = []

            def ask(profile, messages, schemas, context, registry, ui, **kwargs):
                seen.append([dict(message) for message in messages])
                messages.append({"role": "assistant", "content": "ответ"})
                return AgentResult(messages, "ответ", 1, 0, {}, "final")

            result, _ = self._run(
                workspace,
                profile,
                config,
                [(f"/resume {session.id}", None), ("новый", None), ("/exit", None)],
                ask,
            )

            self.assertEqual(result, 0)
            self.assertEqual(len(seen), 1)
            self.assertIn("Краткая хроника хода", seen[0][0]["content"])
            self.assertIn("вернуть план", seen[0][0]["content"])
            user_texts = [
                message["content"]
                for message in seen[0]
                if message.get("role") == "user"
            ]
            self.assertEqual(user_texts, ["свежее", "новый"])
            self.assertNotIn("старое", user_texts)

    def test_repl_compacts_mid_turn_keeps_task_and_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            (workspace / "mico-agents.md").write_text(
                "Правило: НЕ ТЕРЯТЬ ПРАВИЛА.\n", encoding="utf-8"
            )
            (workspace / "note.txt").write_text(
                "содержимое файла\n", encoding="utf-8"
            )
            profile = Profile(
                name="test",
                context=16384,
                input_budget=4000,
                max_tokens=512,
                max_steps=4,
            )
            config = Config(
                default_profile="test",
                session_dir=workspace / "sessions",
                profiles={"test": profile},
            )
            session = create_session(config.session_dir, workspace, profile)
            for message in make_turns(4, size=750):
                append_message(session, message)

            errors = io.StringIO()
            ui = UI(
                get_theme("terminal"),
                color=False,
                plain=True,
                stream=io.StringIO(),
                err_stream=errors,
            )
            context = ToolContext(workspace=workspace, mode="build")
            read_file = default_tools("build")["read_file"]
            registry = {"read_file": read_file}
            agent_requests: list[list[dict]] = []

            def fake_agent_chat(profile, messages, tools=None, **kwargs):
                agent_requests.append([dict(message) for message in messages])
                if len(agent_requests) == 1:
                    return (
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"note.txt"}',
                                    },
                                }
                            ],
                        },
                        {
                            "prompt_tokens": 3500,
                            "completion_tokens": 20,
                            "total_tokens": 3520,
                            "finish_reason": "tool_calls",
                            "duration_ms": 10.0,
                        },
                    )
                return (
                    {"role": "assistant", "content": "готово"},
                    {
                        "prompt_tokens": 1200,
                        "completion_tokens": 5,
                        "total_tokens": 1205,
                        "finish_reason": "stop",
                        "duration_ms": 5.0,
                    },
                )

            chronicle_requests: list[list[dict]] = []

            def fake_chronicle_chat(profile, request, tools=None, **kwargs):
                chronicle_requests.append(request)
                return (
                    {
                        "role": "assistant",
                        "content": (
                            "## Хроника хода\n### Цель\n"
                            "продолжить новую задачу"
                        ),
                    },
                    {
                        "prompt_tokens": 500,
                        "completion_tokens": 30,
                        "total_tokens": 530,
                        "finish_reason": "stop",
                        "duration_ms": 7.0,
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
                    chat_fn=fake_agent_chat,
                    **kwargs,
                )

            def local_agents(workspace_path, max_bytes):
                return load_agents_impl(
                    workspace_path,
                    max_bytes,
                    home=workspace / "empty-home",
                )

            inputs = [
                (f"/resume {session.id}", None),
                ("новая задача", None),
                ("/exit", None),
            ]
            with patch(
                "mico.__main__._enable_utf8_input", return_value=None
            ), patch(
                "mico.__main__._read_line_for_ui", side_effect=inputs
            ), patch(
                "mico.__main__.load_agents", side_effect=local_agents
            ), patch(
                "mico.__main__.run_agent", side_effect=fake_run_agent
            ), patch(
                "mico.chronicle.chat", side_effect=fake_chronicle_chat
            ), patch("sys.stdout", io.StringIO()):
                code = _run_repl(
                    profile,
                    config,
                    workspace,
                    False,
                    [],
                    context,
                    registry,
                    ui,
                )

            self.assertEqual(code, 0)
            self.assertEqual(len(agent_requests), 2)
            self.assertEqual(len(chronicle_requests), 1)
            self.assertIn("вопрос 0", str(agent_requests[0]))
            second = agent_requests[1]
            self.assertNotIn("вопрос 0", str(second))
            self.assertIn("новая задача", str(second))
            self.assertIn("содержимое файла", str(second))
            system_text = second[0]["content"]
            self.assertIn("НЕ ТЕРЯТЬ ПРАВИЛА", system_text)
            self.assertIn("Краткая хроника хода", system_text)
            self.assertIn("продолжить новую задачу", system_text)
            self.assertIn("Сжимаю историю…", errors.getvalue())

            loaded = load_session(session.path)
            self.assertEqual(loaded.chronicle_covers, 2)
            self.assertIn("продолжить новую задачу", loaded.chronicle)
            restored = restore_messages(loaded)
            self.assertNotIn("вопрос 0", str(restored))
            self.assertIn("новая задача", str(restored))
            records = [
                json.loads(line)
                for line in session.path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            messages = [
                record for record in records if record["type"] == "message"
            ]
            self.assertTrue(
                all(record.get("at") for record in messages[-4:])
            )
            current_users = [
                record
                for record in messages
                if record["message"].get("role") == "user"
                and record["message"].get("content") == "новая задача"
            ]
            self.assertEqual(len(current_users), 1)
            calls = [
                record for record in records if record["type"] == "llm_call"
            ]
            purposes = [call["purpose"] for call in calls]
            self.assertIn("chronicle", purposes)
            self.assertEqual(purposes.count("agent"), 2)
            self.assertTrue(all(call.get("at") for call in calls))
            chronicle_calls = [
                call for call in calls if call["purpose"] == "chronicle"
            ]
            self.assertIsNone(chronicle_calls[0]["error"])
            self.assertEqual(chronicle_calls[0]["finish_reason"], "stop")
            chronicles = [
                record for record in records if record["type"] == "chronicle"
            ]
            self.assertEqual(len(chronicles), 1)
            self.assertEqual(chronicles[0]["covers"], 2)
            self.assertLess(
                records.index(chronicle_calls[0]),
                records.index(chronicles[0]),
            )


if __name__ == "__main__":
    unittest.main()
