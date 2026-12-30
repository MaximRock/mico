from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mico.agent import AgentError, _add_usage, run_agent
from mico.config import Profile
from mico.context import (
    CONTEXT_SAFETY_MARGIN,
    estimate_messages,
    estimate_tokens,
    request_fits,
    trim,
    truncate_output,
)
from mico.session import (
    SessionError,
    append_llm_call,
    append_message,
    check_workspace,
    clear_session_name,
    create_session,
    delete_session,
    list_sessions,
    load_session,
    rename_session,
)

PROFILE = Profile(
    name="test",
    context=8192,
    input_budget=6000,
    max_tokens=512,
    max_steps=8,
)
TOOLS = [{"type": "function", "function": {"name": "any"}}]


def make_chat(responses: list[tuple[dict, dict]]):
    calls: list[dict] = []

    def chat_fn(profile, messages, tools=None, **kwargs):
        calls.append({"messages": list(messages), "tools": tools})
        response = responses[min(len(calls) - 1, len(responses) - 1)]
        if callable(response):
            response = response(messages, tools)
        return response

    return chat_fn, calls


def plain(content: str) -> tuple[dict, dict]:
    return (
        {"role": "assistant", "content": content},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def with_tool(name: str, arguments: dict, call_id: str = "call_1") -> tuple[dict, dict]:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return (
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def bad_json(call_id: str = "call_1") -> tuple[dict, dict]:
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": "read_file", "arguments": "{bad"},
    }
    return (
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


class TestContext(unittest.TestCase):
    def test_add_usage_sums_predicted_ms(self):
        total: dict = {}
        _add_usage(total, {"completion_tokens": 5, "predicted_ms": 250.0})
        _add_usage(total, {"completion_tokens": 3, "predicted_ms": 150.0})
        self.assertEqual(total["completion_tokens"], 8)
        self.assertEqual(total["predicted_ms"], 400.0)

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreaterEqual(estimate_tokens("abc"), 1)
        self.assertGreater(estimate_tokens("a" * 100), estimate_tokens("a" * 10))

    def test_estimate_messages_includes_tools(self):
        messages = [{"role": "user", "content": "x" * 100}]
        self.assertGreater(estimate_messages(messages, TOOLS), estimate_messages(messages))

    def test_estimate_messages_uses_actual_prompt_tokens(self):
        messages = [{"role": "user", "content": "x" * 100}]
        estimated = estimate_messages(messages, TOOLS)
        actual = estimated + 1234
        self.assertEqual(
            estimate_messages(messages, TOOLS, actual_prompt_tokens=actual),
            actual,
        )
        self.assertEqual(
            estimate_messages(messages, TOOLS, actual_prompt_tokens=1),
            estimated,
        )
        self.assertEqual(
            estimate_messages(
                messages, TOOLS, actual_prompt_tokens=float(actual)
            ),
            actual,
        )

    def test_request_fits_reserves_max_tokens_and_margin(self):
        profile = Profile(name="test", input_budget=4000, max_tokens=512)
        messages = [{"role": "user", "content": "a" * 3000}]
        self.assertTrue(request_fits(profile, messages))
        self.assertTrue(
            request_fits(profile, messages, actual_prompt_tokens=100)
        )
        limit = (
            profile.input_budget - profile.max_tokens - CONTEXT_SAFETY_MARGIN
        )
        self.assertTrue(
            request_fits(profile, messages, actual_prompt_tokens=limit)
        )
        self.assertFalse(
            request_fits(profile, messages, actual_prompt_tokens=limit + 1)
        )
        tight = Profile(name="test", input_budget=4000, max_tokens=3000)
        self.assertFalse(request_fits(tight, messages))

    def test_truncate_output(self):
        text = "A" * 1000 + "B" * 1000
        result = truncate_output(text, 100)
        self.assertLessEqual(len(result), 100)
        self.assertIn("обрезано", result)
        self.assertTrue(result.startswith("A"))
        self.assertTrue(result.endswith("B"))

    def test_trim_keeps_system_and_current(self):
        system = {"role": "system", "content": "SYS"}
        old_user = {"role": "user", "content": "старый вопрос"}
        old_answer = {"role": "assistant", "content": "старый ответ"}
        current = {"role": "user", "content": "новый вопрос"}
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        }
        tool_result = {"role": "tool", "tool_call_id": "c1", "content": "результат"}
        messages = [system, old_user, old_answer, current, tool_call, tool_result]
        result = trim(messages, budget=1000, keep_recent_turns=0)
        self.assertIn(system, result)
        self.assertNotIn(old_user, result)
        self.assertNotIn(old_answer, result)
        self.assertIn(current, result)
        self.assertIn(tool_result, result)
        self.assertIn(tool_call, result)

    def test_trim_respects_budget(self):
        system = {"role": "system", "content": "SYS"}
        current = {"role": "user", "content": "новый вопрос"}
        messages = [
            system,
            {"role": "user", "content": "старый " * 100},
            {"role": "assistant", "content": "ответ " * 100},
            current,
        ]
        budget = estimate_messages([system, current])
        result = trim(messages, budget=budget)
        self.assertLessEqual(estimate_messages(result), budget)
        self.assertIn(system, result)
        self.assertIn(current, result)

    def test_trim_compresses_tool_results(self):
        system = {"role": "system", "content": "SYS"}
        current = {"role": "user", "content": "суммируй"}
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        }
        first = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "A" * 6000,
        }
        second = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "B" * 6000,
        }
        messages = [system, current, tool_call, first, second]
        budget = estimate_messages([system, current, tool_call], TOOLS) + 1000
        result = trim(messages, TOOLS, budget=budget)
        self.assertLessEqual(estimate_messages(result, TOOLS), budget)
        tool_messages = [m for m in result if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 2)
        for message in tool_messages:
            self.assertLess(len(message["content"]), 6000)
            self.assertIn("обрезано", message["content"])
        self.assertEqual(first["content"], "A" * 6000)
        self.assertEqual(second["content"], "B" * 6000)

    def test_trim_does_not_replace_tool_message(self):
        system = {"role": "system", "content": "SYS"}
        current = {"role": "user", "content": "суммируй"}
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        }
        tool_result = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "X" * 12000,
        }
        messages = [system, current, tool_call, tool_result]
        budget = estimate_messages([system, current, tool_call], TOOLS) + 100
        result = trim(messages, TOOLS, budget=budget)
        result_tool = [m for m in result if m.get("role") == "tool"][0]
        self.assertIsNot(result_tool, tool_result)
        self.assertEqual(tool_result["content"], "X" * 12000)
        self.assertLess(len(result_tool["content"]), 12000)

    def test_trim_keeps_short_history(self):
        system = {"role": "system", "content": "SYS"}
        first_user = {"role": "user", "content": "прочитай modules"}
        first_answer = {"role": "assistant", "content": "там один файл"}
        current = {"role": "user", "content": "да"}
        messages = [system, first_user, first_answer, current]

        result = trim(messages, budget=1000)

        self.assertEqual(result, messages)

    def test_trim_keeps_short_tool_history(self):
        system = {"role": "system", "content": "SYS"}
        first_user = {"role": "user", "content": "прочитай modules"}
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "list_files", "arguments": "{}"},
                }
            ],
        }
        tool_result = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "list_files",
            "content": "modules/home-manager.nix",
        }
        first_answer = {"role": "assistant", "content": "Хочешь посмотреть файл?"}
        current = {"role": "user", "content": "да"}
        messages = [
            system,
            first_user,
            tool_call,
            tool_result,
            first_answer,
            current,
        ]

        result = trim(messages, budget=1000)

        self.assertEqual(result, messages)

    def test_trim_keeps_complete_file_lookup_turn_with_followup(self):
        system = {"role": "system", "content": "SYS"}
        user_lookup = {"role": "user", "content": "найди файл modules"}
        list_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "list-1",
                    "function": {
                        "name": "list_files",
                        "arguments": '{"path":"modules"}',
                    },
                }
            ],
        }
        list_result = {
            "role": "tool",
            "tool_call_id": "list-1",
            "name": "list_files",
            "content": "modules/home-manager.nix",
        }
        lookup_answer = {
            "role": "assistant",
            "content": "Нашёл modules/home-manager.nix.",
        }
        current = {"role": "user", "content": "покажи код этого файла"}
        messages = [system, user_lookup, list_call, list_result, lookup_answer, current]

        result = trim(messages, budget=1000, keep_recent_turns=1)

        self.assertEqual(result, messages)
        self.assertIn("modules/home-manager.nix", result[3]["content"])

    def test_trim_drops_only_whole_old_turns(self):
        system = {"role": "system", "content": "SYS"}
        old_turn = [
            {"role": "user", "content": "старый запрос"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "old", "function": {"name": "list_files"}}],
            },
            {"role": "tool", "tool_call_id": "old", "content": "старый результат"},
            {"role": "assistant", "content": "старый итог"},
        ]
        recent_turn = [
            {"role": "user", "content": "последний завершённый запрос"},
            {"role": "assistant", "content": "последний завершённый ответ"},
        ]
        current = {"role": "user", "content": "новый запрос"}

        result = trim(
            [system, *old_turn, *recent_turn, current],
            budget=1000,
            keep_recent_turns=1,
        )

        self.assertEqual(result, [system, *recent_turn, current])

    def test_trim_compresses_tool_output_before_dropping_recent_turn(self):
        system = {"role": "system", "content": "SYS"}
        user = {"role": "user", "content": "посмотри файл"}
        tool_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "read-1",
                    "function": {"name": "read_file", "arguments": '{"path":"a"}'},
                }
            ],
        }
        tool_result = {
            "role": "tool",
            "tool_call_id": "read-1",
            "name": "read_file",
            "content": "X" * 6000,
        }
        answer = {"role": "assistant", "content": "Это содержимое."}
        current = {"role": "user", "content": "поясни его"}
        minimum_result = truncate_output(tool_result["content"], 500)
        budget = estimate_messages(
            [system, user, tool_call, {**tool_result, "content": minimum_result}, answer, current]
        )

        result = trim(
            [system, user, tool_call, tool_result, answer, current],
            budget=budget,
            keep_recent_turns=1,
        )

        self.assertIn(user, result)
        self.assertIn(current, result)
        result_tool = next(message for message in result if message.get("role") == "tool")
        self.assertLessEqual(len(result_tool["content"]), 500)
        self.assertIn("обрезано", result_tool["content"])
        self.assertLessEqual(estimate_messages(result), budget)

    def test_trim_default_keeps_more_than_three_turns_when_budget_allows(self):
        system = {"role": "system", "content": "SYS"}
        turns = [
            [
                {"role": "user", "content": f"вопрос {index}"},
                {"role": "assistant", "content": f"ответ {index}"},
            ]
            for index in range(6)
        ]
        current = {"role": "user", "content": "текущий вопрос"}
        messages = [system, *[item for turn in turns for item in turn], current]

        result = trim(messages, budget=24000)

        self.assertEqual(result, messages)

    def test_trim_default_drops_oldest_turns_by_budget(self):
        system = {"role": "system", "content": "SYS"}
        turns = [
            [
                {"role": "user", "content": f"вопрос {index} " + "а" * 300},
                {"role": "assistant", "content": f"ответ {index} " + "б" * 300},
            ]
            for index in range(5)
        ]
        current = {"role": "user", "content": "текущий вопрос"}
        messages = [system, *[item for turn in turns for item in turn], current]
        keep_last_three = [system, *turns[2][0:2], *turns[3][0:2], *turns[4][0:2], current]
        budget = estimate_messages(keep_last_three)

        result = trim(messages, budget=budget)

        self.assertNotIn(turns[0][0], result)
        self.assertNotIn(turns[1][0], result)
        self.assertIn(turns[2][0], result)
        self.assertIn(turns[4][1], result)
        self.assertIn(current, result)


class TestAgent(unittest.TestCase):
    def test_final_answer(self):
        chat_fn, calls = make_chat([plain("ok")])
        messages = [{"role": "user", "content": "привет"}]
        result = run_agent(PROFILE, messages, chat_fn=chat_fn)
        self.assertEqual(result.answer, "ok")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.reason, "final")
        self.assertFalse(result.truncated)
        self.assertEqual(len(calls), 1)

    def test_empty_final_retries_once_and_does_not_save_empty(self):
        chat_fn, calls = make_chat(
            [
                (
                    {"role": "assistant", "content": ""},
                    {"finish_reason": "length"},
                ),
                plain("короткий ответ"),
            ]
        )
        messages = [{"role": "user", "content": "привет"}]
        result = run_agent(PROFILE, messages, chat_fn=chat_fn)
        self.assertEqual(result.answer, "короткий ответ")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result.calls), 2)
        self.assertIn("Ответь короче", calls[1]["messages"][-1]["content"])
        self.assertEqual(result.messages[-1]["content"], "короткий ответ")
        self.assertNotIn(
            "",
            [
                message.get("content")
                for message in result.messages
                if message.get("role") == "assistant"
            ],
        )

    def test_result_collects_metrics_for_each_call(self):
        first_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 0,
            "total_tokens": 10,
            "predicted_ms": 1.0,
            "duration_ms": 123.4,
            "finish_reason": "length",
            "timings": {
                "prompt_n": 10,
                "prompt_ms": 20.5,
                "predicted_ms": 1.0,
            },
        }
        second_usage = {
            "prompt_tokens": 12,
            "completion_tokens": 5,
            "total_tokens": 17,
            "duration_ms": 250.0,
            "finish_reason": "stop",
            "timings": {"prompt_n": 12, "predicted_n": 5},
        }
        chat_fn, _ = make_chat(
            [
                ({"role": "assistant", "content": ""}, first_usage),
                ({"role": "assistant", "content": "готово"}, second_usage),
            ]
        )
        result = run_agent(
            PROFILE,
            [{"role": "user", "content": "привет"}],
            chat_fn=chat_fn,
        )
        self.assertEqual(result.answer, "готово")
        self.assertEqual(len(result.calls), 2)
        first, second = result.calls
        self.assertTrue(first["at"].endswith("+00:00"))
        self.assertEqual(first["duration_ms"], 123.4)
        self.assertEqual(first["finish_reason"], "length")
        self.assertEqual(first["purpose"], "agent")
        self.assertIsNone(first["error"])
        self.assertEqual(
            first["usage"],
            {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
        )
        self.assertEqual(
            first["timings"],
            {"prompt_n": 10, "prompt_ms": 20.5, "predicted_ms": 1.0},
        )
        self.assertEqual(second["duration_ms"], 250.0)
        self.assertEqual(second["finish_reason"], "stop")
        self.assertEqual(
            second["usage"],
            {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        )
        self.assertEqual(second["timings"], {"prompt_n": 12, "predicted_n": 5})

    def test_call_metrics_defaults_without_timings(self):
        chat_fn, _ = make_chat([plain("ok")])
        result = run_agent(
            PROFILE,
            [{"role": "user", "content": "привет"}],
            chat_fn=chat_fn,
        )
        self.assertEqual(len(result.calls), 1)
        call = result.calls[0]
        self.assertEqual(call["duration_ms"], 0.0)
        self.assertEqual(call["finish_reason"], None)
        self.assertEqual(call["timings"], {})
        self.assertEqual(
            call["usage"],
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    def test_empty_final_twice_raises_without_saving_empty(self):
        chat_fn, calls = make_chat(
            [
                (
                    {"role": "assistant", "content": "   "},
                    {"finish_reason": "length"},
                ),
                (
                    {"role": "assistant", "content": ""},
                    {"finish_reason": "length"},
                ),
            ]
        )
        messages = [{"role": "user", "content": "привет"}]
        with self.assertRaisesRegex(AgentError, "пустой ответ"):
            run_agent(PROFILE, messages, chat_fn=chat_fn)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")

    def test_length_answer_is_accepted_and_marked_truncated(self):
        chat_fn, _ = make_chat(
            [
                (
                    {"role": "assistant", "content": "обрезанный ответ"},
                    {"finish_reason": "length"},
                )
            ]
        )
        messages = [{"role": "user", "content": "привет"}]
        result = run_agent(PROFILE, messages, chat_fn=chat_fn)
        self.assertEqual(result.answer, "обрезанный ответ")
        self.assertTrue(result.truncated)

    def test_forced_final_empty_retries_once(self):
        profile = Profile(name="test", input_budget=6000, max_steps=1)
        chat_fn, calls = make_chat(
            [
                with_tool("read_file", {"path": "a"}, "c1"),
                (
                    {"role": "assistant", "content": ""},
                    {"finish_reason": "length"},
                ),
                plain("итог"),
            ]
        )
        messages = [{"role": "user", "content": "читай"}]
        result = run_agent(
            profile,
            messages,
            TOOLS,
            lambda name, args: "ok",
            chat_fn=chat_fn,
        )
        self.assertEqual(result.reason, "max_steps")
        self.assertEqual(result.answer, "итог")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(result.calls), 3)

    def test_tool_call_then_final(self):
        chat_fn, _ = make_chat(
            [with_tool("read_file", {"path": "a"}), plain("готово")]
        )
        executed = []

        def run_tool(name, arguments):
            executed.append((name, arguments))
            return "содержимое"

        messages = [{"role": "user", "content": "прочитай"}]
        result = run_agent(
            PROFILE, messages, TOOLS, run_tool, chat_fn=chat_fn
        )
        self.assertEqual(result.answer, "готово")
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(result.steps, 2)
        self.assertEqual(executed, [("read_file", {"path": "a"})])
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["content"], "содержимое")

    def test_agent_survives_large_tool_output(self):
        profile = Profile(name="test", input_budget=2000, max_steps=2)
        chat_fn, calls = make_chat(
            [with_tool("read_file", {"path": "a"}), plain("итог")]
        )
        messages = [{"role": "user", "content": "читай"}]
        result = run_agent(
            profile,
            messages,
            TOOLS,
            lambda name, arguments: "X" * 20000,
            chat_fn=chat_fn,
        )
        self.assertEqual(result.answer, "итог")
        self.assertEqual(result.reason, "final")
        self.assertEqual(len(calls), 2)
        second = calls[1]["messages"]
        self.assertLessEqual(
            estimate_messages(second, TOOLS), profile.input_budget
        )
        tool_messages = [m for m in second if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("обрезано", tool_messages[0]["content"])

    def test_repeat_three_stops(self):
        chat_fn, _ = make_chat([with_tool("read_file", {"path": "a"})])
        executed = []

        def run_tool(name, arguments):
            executed.append(name)
            return "ok"

        messages = [{"role": "user", "content": "читай"}]
        with self.assertRaisesRegex(AgentError, "Останов"):
            run_agent(PROFILE, messages, TOOLS, run_tool, chat_fn=chat_fn)
        self.assertEqual(executed, ["read_file"])

    def test_invalid_json_stops(self):
        chat_fn, calls = make_chat([bad_json()])
        executed = []

        def run_tool(name, arguments):
            executed.append(name)
            return "ok"

        messages = [{"role": "user", "content": "читай"}]
        with self.assertRaisesRegex(AgentError, "невалидных"):
            run_agent(PROFILE, messages, TOOLS, run_tool, chat_fn=chat_fn)
        self.assertEqual(len(calls), 3)
        self.assertEqual(executed, [])

    def test_max_steps_forces_final(self):
        profile = Profile(name="test", input_budget=6000, max_steps=2)
        chat_fn, calls = make_chat(
            [
                with_tool("read_file", {"path": "a"}, "c1"),
                with_tool("read_file", {"path": "b"}, "c2"),
                plain("итог"),
            ]
        )
        messages = [{"role": "user", "content": "читай"}]
        result = run_agent(
            profile, messages, TOOLS, lambda name, args: "ok", chat_fn=chat_fn
        )
        self.assertEqual(result.reason, "max_steps")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.answer, "итог")
        self.assertEqual(len(calls), 3)
        self.assertIsNone(calls[2]["tools"])
        self.assertEqual(calls[2]["messages"][-1]["role"], "user")
        self.assertIn(
            "Инструменты больше недоступны", calls[2]["messages"][-1]["content"]
        )

    def test_tool_limit_forces_final(self):
        profile = Profile(name="test", input_budget=6000, max_steps=20)
        chat_fn, _ = make_chat(
            [
                with_tool("read_file", {"path": "a"}, "c1"),
                with_tool("read_file", {"path": "b"}, "c2"),
                with_tool("read_file", {"path": "c"}, "c3"),
                plain("итог"),
            ]
        )
        messages = [{"role": "user", "content": "читай"}]
        result = run_agent(
            profile,
            messages,
            TOOLS,
            lambda name, args: "ok",
            chat_fn=chat_fn,
            max_tool_calls=2,
        )
        self.assertEqual(result.reason, "tool_limit")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.answer, "итог")

    def test_reset_after_write_file(self):
        profile = Profile(name="test", input_budget=6000, max_steps=4)
        chat_fn, _ = make_chat(
            [with_tool("write_file", {"path": "a", "content": "x"})] * 4
            + [plain("готово")]
        )
        executed = []

        def run_tool(name, arguments):
            executed.append(name)
            return "ok"

        messages = [{"role": "user", "content": "пиши"}]
        result = run_agent(profile, messages, TOOLS, run_tool, chat_fn=chat_fn)
        self.assertEqual(len(executed), 4)
        self.assertEqual(result.answer, "готово")

    def test_tool_without_runner(self):
        chat_fn, _ = make_chat([with_tool("read_file", {"path": "a"})])
        messages = [{"role": "user", "content": "читай"}]
        with self.assertRaisesRegex(AgentError, "не подключены"):
            run_agent(PROFILE, messages, chat_fn=chat_fn)

    def test_before_model_call_compacts_mid_turn_and_resets_usage(self):
        profile = Profile(name="test", input_budget=4000, max_tokens=512)
        first = with_tool("read_file", {"path": "a"}, "c1")
        first = (
            first[0],
            {
                "prompt_tokens": 3500,
                "completion_tokens": 10,
                "finish_reason": "tool_calls",
            },
        )
        second = (
            {"role": "assistant", "content": "готово"},
            {
                "prompt_tokens": 900,
                "completion_tokens": 5,
                "finish_reason": "stop",
            },
        )
        chat_fn, calls = make_chat([first, second])
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "старое задание"},
            {"role": "assistant", "content": "старый ответ"},
            {"role": "user", "content": "текущее задание"},
        ]
        seen: list[tuple[list[dict], dict]] = []

        def before_model_call(current, tools, last_usage):
            seen.append(([dict(message) for message in current], dict(last_usage)))
            if last_usage.get("prompt_tokens") == 3500:
                del current[1:3]
                return True
            return False

        result = run_agent(
            profile,
            messages,
            TOOLS,
            lambda name, arguments: "ok",
            chat_fn=chat_fn,
            before_model_call=before_model_call,
        )
        self.assertEqual(result.answer, "готово")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][1], {})
        self.assertEqual(seen[1][1]["prompt_tokens"], 3500)
        self.assertEqual(seen[1][1]["completion_tokens"], 10)
        self.assertIn("старое задание", str(calls[0]["messages"]))
        self.assertNotIn("старое задание", str(calls[1]["messages"]))
        self.assertIn("текущее задание", str(calls[1]["messages"]))
        self.assertEqual(result.last_prompt_tokens, 900)
        self.assertEqual(result.last_completion_tokens, 5)

    def test_progress_extends_steps_and_reaches_final(self):
        profile = Profile(name="test", input_budget=6000, max_steps=2)
        chat_fn, calls = make_chat(
            [
                with_tool("write_file", {"path": "a", "content": "x"}, "c1"),
                with_tool("read_file", {"path": "b"}, "c2"),
                with_tool("write_file", {"path": "c", "content": "y"}, "c3"),
                plain("готово"),
            ]
        )
        executed: list[str] = []

        def run_tool(name, arguments):
            executed.append(name)
            return "ok"

        result = run_agent(
            profile,
            [{"role": "user", "content": "сделай"}],
            TOOLS,
            run_tool,
            chat_fn=chat_fn,
        )
        self.assertEqual(result.reason, "final")
        self.assertEqual(result.steps, 4)
        self.assertEqual(result.tool_calls, 3)
        self.assertEqual(result.answer, "готово")
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            executed, ["write_file", "read_file", "write_file"]
        )

    def test_write_plan_progress_extends_steps(self):
        profile = Profile(name="test", input_budget=6000, max_steps=2)
        chat_fn, calls = make_chat(
            [
                with_tool(
                    "write_plan", {"title": "План", "content": "шаг"}, "c1"
                ),
                with_tool("read_file", {"path": "a"}, "c2"),
                plain("готово"),
            ]
        )
        executed: list[str] = []

        def run_tool(name, arguments):
            executed.append(name)
            return "План сохранён"

        result = run_agent(
            profile,
            [{"role": "user", "content": "составь план"}],
            TOOLS,
            run_tool,
            chat_fn=chat_fn,
        )
        self.assertEqual(result.reason, "final")
        self.assertEqual(result.steps, 3)
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.answer, "готово")
        self.assertEqual(len(calls), 3)
        self.assertEqual(executed, ["write_plan", "read_file"])

    def test_progress_ceiling_stops_and_reports_reason(self):
        profile = Profile(name="test", input_budget=6000, max_steps=2)
        responses = [
            with_tool(
                "write_file", {"path": f"f{index}", "content": "x"}, f"c{index}"
            )
            for index in range(4)
        ] + [plain("итог")]
        chat_fn, calls = make_chat(responses)
        executed: list[str] = []

        def run_tool(name, arguments):
            executed.append(name)
            return "ok"

        result = run_agent(
            profile,
            [{"role": "user", "content": "пиши"}],
            TOOLS,
            run_tool,
            chat_fn=chat_fn,
        )
        self.assertEqual(result.reason, "max_steps_ceiling")
        self.assertEqual(result.steps, 4)
        self.assertEqual(result.tool_calls, 4)
        self.assertEqual(result.answer, "итог")
        self.assertEqual(len(executed), 4)
        self.assertEqual(len(calls), 5)
        self.assertIsNone(calls[-1]["tools"])

    def test_bash_and_failed_write_do_not_extend_steps(self):
        profile = Profile(name="test", input_budget=6000, max_steps=2)
        ok_chat, ok_calls = make_chat(
            [
                with_tool("bash", {"command": "ls"}, "c1"),
                with_tool("read_file", {"path": "a"}, "c2"),
                plain("итог"),
            ]
        )

        def run_tool(name, arguments):
            if name == "bash":
                return "код: 0\nok"
            return "ok"

        ok_result = run_agent(
            profile,
            [{"role": "user", "content": "посмотри"}],
            TOOLS,
            run_tool,
            chat_fn=ok_chat,
        )
        self.assertEqual(ok_result.reason, "max_steps")
        self.assertEqual(ok_result.steps, 2)
        self.assertEqual(len(ok_calls), 3)

        fail_chat, fail_calls = make_chat(
            [
                with_tool("bash", {"command": "make"}, "c1"),
                with_tool("read_file", {"path": "a"}, "c2"),
                plain("итог"),
            ]
        )

        def failing_tool(name, arguments):
            if name == "bash":
                return "код: 2\nошибка"
            return "ok"

        failed = run_agent(
            profile,
            [{"role": "user", "content": "собери"}],
            TOOLS,
            failing_tool,
            chat_fn=fail_chat,
        )
        self.assertEqual(failed.reason, "max_steps")
        self.assertEqual(failed.steps, 2)
        self.assertEqual(len(fail_calls), 3)

        write_chat, _ = make_chat(
            [
                with_tool("write_file", {"path": "a", "content": "x"}, "c1"),
                with_tool("write_file", {"path": "b", "content": "y"}, "c2"),
                plain("итог"),
            ]
        )

        def rejected_tool(name, arguments):
            raise RuntimeError("отказ")

        rejected = run_agent(
            profile,
            [{"role": "user", "content": "пиши"}],
            TOOLS,
            rejected_tool,
            chat_fn=write_chat,
        )
        self.assertEqual(rejected.reason, "max_steps")
        self.assertEqual(rejected.steps, 2)

    def test_stale_progress_does_not_extend_steps(self):
        profile = Profile(name="test", input_budget=6000, max_steps=4)
        chat_fn, calls = make_chat(
            [
                with_tool("write_file", {"path": "a", "content": "x"}, "c1"),
                with_tool("read_file", {"path": "b"}, "c2"),
                with_tool("read_file", {"path": "c"}, "c3"),
                with_tool("read_file", {"path": "d"}, "c4"),
                plain("итог"),
            ]
        )
        result = run_agent(
            profile,
            [{"role": "user", "content": "сделай"}],
            TOOLS,
            lambda name, arguments: "ok",
            chat_fn=chat_fn,
        )
        self.assertEqual(result.reason, "max_steps")
        self.assertEqual(result.steps, 4)
        self.assertEqual(len(calls), 5)


class TestSession(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "sessions"
        self.workspace = Path("/tmp/project")

    def tearDown(self):
        self.temp.cleanup()

    def test_create_append_load(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_message(session, {"role": "user", "content": "привет"})
        append_message(session, {"role": "assistant", "content": "здравствуй"})
        loaded = load_session(session.path)
        self.assertEqual(loaded.workspace, str(self.workspace))
        self.assertEqual(loaded.profile, "test")
        self.assertEqual(len(loaded.messages), 2)
        self.assertEqual(loaded.messages[1]["content"], "здравствуй")

    def test_list_and_workspace_check(self):
        first = create_session(self.directory, self.workspace, PROFILE)
        second = create_session(self.directory, Path("/tmp/other"), PROFILE)
        sessions = list_sessions(self.directory)
        self.assertEqual(len(sessions), 2)
        with self.assertRaises(SessionError):
            check_workspace(second, self.workspace)
        check_workspace(first, self.workspace)

    def test_create_without_name(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        meta = json.loads(session.path.read_text(encoding="utf-8").splitlines()[0])
        self.assertNotIn("name", meta)
        self.assertEqual(session.name, "")
        self.assertEqual(load_session(session.path).name, "")

    def test_rename_session_keeps_messages_and_persists_name(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_message(session, {"role": "user", "content": "привет"})
        append_message(session, {"role": "assistant", "content": "здравствуй"})

        rename_session(session, "  python-codewars  ")

        self.assertEqual(session.name, "python-codewars")
        loaded = load_session(session.path)
        self.assertEqual(loaded.name, "python-codewars")
        self.assertEqual(
            [message.get("content") for message in loaded.messages],
            ["привет", "здравствуй"],
        )
        listed = list_sessions(self.directory)
        self.assertEqual([item.name for item in listed], ["python-codewars"])

    def test_rename_session_preserves_extra_meta_fields(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        lines = session.path.read_text(encoding="utf-8").splitlines()
        meta = json.loads(lines[0])
        meta["custom"] = "keep"
        session.path.write_text(
            json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        rename_session(session, "новое имя")

        updated = json.loads(
            session.path.read_text(encoding="utf-8").splitlines()[0]
        )
        self.assertEqual(updated["custom"], "keep")
        self.assertEqual(updated["name"], "новое имя")

    def test_clear_session_name_removes_meta_field(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_message(session, {"role": "user", "content": "привет"})
        rename_session(session, "python-codewars")

        clear_session_name(session)

        self.assertEqual(session.name, "")
        loaded = load_session(session.path)
        self.assertEqual(loaded.name, "")
        meta = json.loads(
            session.path.read_text(encoding="utf-8").splitlines()[0]
        )
        self.assertNotIn("name", meta)
        self.assertEqual(
            [message.get("content") for message in loaded.messages],
            ["привет"],
        )

    def test_rename_session_rejects_bad_names(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        cases = [
            ("", "пустым"),
            ("   ", "пустым"),
            ("x" * 61, "длинное"),
            ("a\nb", "переводы строк"),
            ("a\x01b", "управляющие"),
        ]
        for name, pattern in cases:
            with self.subTest(name=repr(name)):
                with self.assertRaisesRegex(SessionError, pattern):
                    rename_session(session, name)
        self.assertEqual(load_session(session.path).name, "")

    def test_rename_missing_session_reports_error(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        session.path.unlink()
        with self.assertRaisesRegex(SessionError, "Не могу прочитать сессию"):
            rename_session(session, "имя")

    def test_delete_session(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        delete_session(session)
        self.assertFalse(session.path.exists())
        self.assertEqual(list_sessions(self.directory), [])

    def test_delete_missing_session_reports_error(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        session.path.unlink()
        with self.assertRaisesRegex(SessionError, "Не могу удалить сессию"):
            delete_session(session)

    def test_bad_trailing_line_ignored(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_message(session, {"role": "user", "content": "привет"})
        with session.path.open("a", encoding="utf-8") as handle:
            handle.write("{bad\n")
        loaded = load_session(session.path)
        self.assertEqual(len(loaded.messages), 1)

    def test_old_jsonl_without_at_reads(self):
        old_path = self.directory / "old.jsonl"
        old_path.parent.mkdir(parents=True, exist_ok=True)
        old_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "type": "meta",
                            "id": "old",
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "workspace": str(self.workspace),
                            "profile": "test",
                            "model": "",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "type": "message",
                            "message": {"role": "user", "content": "старый"},
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        loaded = load_session(old_path)
        self.assertEqual(
            loaded.messages,
            [{"role": "user", "content": "старый"}],
        )

    def test_message_at_and_meta_roundtrip(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        at = "2026-12-28T10:00:00.000+00:00"
        append_message(
            session,
            {"role": "user", "content": "привет"},
            at=at,
            meta={"source": "test"},
        )
        record = json.loads(
            session.path.read_text(encoding="utf-8").splitlines()[-1]
        )
        self.assertEqual(
            record,
            {
                "type": "message",
                "message": {"role": "user", "content": "привет"},
                "at": at,
                "meta": {"source": "test"},
            },
        )
        loaded = load_session(session.path)
        self.assertEqual(loaded.messages, [record["message"]])

    def test_append_llm_call_and_load_ignores_it(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_message(session, {"role": "user", "content": "привет"})
        event = {
            "at": "2026-12-28T10:00:00.000+00:00",
            "duration_ms": 123.4,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            "timings": {"prompt_n": 10, "predicted_ms": 50.5},
            "text": "секрет",
        }
        append_llm_call(session, event)
        append_llm_call(
            session,
            {
                "at": "2026-12-28T10:00:01.000+00:00",
                "duration_ms": 0,
                "finish_reason": None,
            },
        )
        append_message(
            session,
            {"role": "assistant", "content": "ответ"},
            at="2026-12-28T10:00:02.000+00:00",
        )
        lines = session.path.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("секрет", "\n".join(lines))
        first = json.loads(lines[2])
        self.assertEqual(
            first,
            {
                "type": "llm_call",
                "at": "2026-12-28T10:00:00.000+00:00",
                "duration_ms": 123.4,
                "finish_reason": "stop",
                "purpose": "agent",
                "error": None,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
                "timings": {"prompt_n": 10, "predicted_ms": 50.5},
            },
        )
        second = json.loads(lines[3])
        self.assertIsNone(second["finish_reason"])
        self.assertEqual(second["purpose"], "agent")
        self.assertIsNone(second["error"])
        self.assertEqual(second["usage"], {})
        self.assertEqual(second["timings"], {})
        loaded = load_session(session.path)
        self.assertEqual(
            [message["content"] for message in loaded.messages],
            ["привет", "ответ"],
        )

    def test_append_llm_call_rejects_bad_types(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        baseline = session.path.read_text(encoding="utf-8").splitlines()
        good = {
            "at": "2026-12-28T10:00:00.000+00:00",
            "duration_ms": 1.0,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1},
            "timings": {"prompt_n": 1},
        }
        cases = [
            ("not dict", "x"),
            ("empty at", {**good, "at": ""}),
            ("numeric at", {**good, "at": 1}),
            ("text duration", {**good, "duration_ms": "1"}),
            ("bool duration", {**good, "duration_ms": True}),
            ("negative duration", {**good, "duration_ms": -1}),
            ("numeric finish", {**good, "finish_reason": 3}),
            ("list usage", {**good, "usage": []}),
            ("bool usage", {**good, "usage": {"prompt_tokens": True}}),
            ("nested usage", {**good, "usage": {"prompt_tokens": {"a": 1}}}),
            ("text timings", {**good, "timings": {"prompt_n": "10"}}),
            (
                "too many timings",
                {**good, "timings": {f"k{i}": i for i in range(65)}},
            ),
            ("empty purpose", {**good, "purpose": " "}),
            ("numeric purpose", {**good, "purpose": 1}),
            ("long purpose", {**good, "purpose": "x" * 65}),
            ("numeric error", {**good, "error": 1}),
            ("long error", {**good, "error": "x" * 501}),
        ]
        for label, event in cases:
            with self.subTest(label):
                with self.assertRaises(SessionError):
                    append_llm_call(session, event)
        self.assertEqual(
            session.path.read_text(encoding="utf-8").splitlines(),
            baseline,
        )

    def test_append_llm_call_purpose_and_error(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        append_llm_call(
            session,
            {
                "at": "2026-12-28T10:00:00.000+00:00",
                "duration_ms": 0.0,
                "finish_reason": None,
                "purpose": "chronicle",
                "error": "RuntimeError: сервер недоступен",
            },
        )
        record = json.loads(
            session.path.read_text(encoding="utf-8").splitlines()[-1]
        )
        self.assertEqual(record["purpose"], "chronicle")
        self.assertEqual(record["error"], "RuntimeError: сервер недоступен")
        self.assertEqual(record["usage"], {})
        self.assertEqual(record["timings"], {})

    def test_old_llm_call_without_purpose_reads(self):
        session = create_session(self.directory, self.workspace, PROFILE)
        old_record = {
            "type": "llm_call",
            "at": "2026-12-28T10:00:00.000+00:00",
            "duration_ms": 10.0,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1},
            "timings": {},
        }
        with session.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(old_record, ensure_ascii=False) + "\n")
        append_message(session, {"role": "user", "content": "привет"})
        loaded = load_session(session.path)
        self.assertEqual(
            loaded.messages,
            [{"role": "user", "content": "привет"}],
        )


if __name__ == "__main__":
    unittest.main()
