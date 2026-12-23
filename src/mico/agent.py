from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from .config import Profile
from .context import (
    MESSAGE_OVERHEAD,
    TOOL_RESULT_LIMIT,
    estimate_messages,
    estimate_tokens,
    trim,
    truncate_output,
)
from .llm import chat

ChatFn = Callable[..., tuple[dict, dict]]
ToolRunner = Callable[[str, dict], str]

MAX_TOOL_CALLS = 12
MAX_INVALID_JSON = 3
MUTATING_TOOLS = {"write_file", "bash"}
FINAL_INSTRUCTION = (
    "Лимит шагов или вызовов инструментов исчерпан. "
    "Инструменты больше недоступны. "
    "Не вызывай инструменты и не пиши <tool_call>. "
    "Дай короткий финальный ответ по уже полученной информации."
)


class AgentError(Exception):
    pass


class ContextError(AgentError):
    pass


@dataclass
class AgentResult:
    messages: list[dict]
    answer: str
    steps: int
    tool_calls: int
    usage: dict
    reason: str


def _add_usage(total: dict, usage: dict) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "predicted_ms"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def _tool_message(call_id: str, name: str, content: str) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": content,
    }


def _parse_tool_call(tool_call: dict) -> tuple[str, dict, str | None]:
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    if not isinstance(function, dict):
        return "", {}, "некорректный tool_call"
    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not name:
        return "", {}, "не указано имя инструмента"
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as error:
            return name, {}, f"невалидный JSON аргументов: {error}"
    elif isinstance(arguments, dict):
        parsed = arguments
    else:
        return name, {}, "аргументы должны быть объектом JSON"
    if not isinstance(parsed, dict):
        return name, {}, "аргументы должны быть объектом JSON"
    return name, parsed, None


def _repeat_key(name: str, arguments: dict) -> str:
    return json.dumps(
        {"name": name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _check_budget(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None,
    extra: dict | None = None,
) -> list[dict]:
    budget = profile.input_budget
    if extra is not None:
        budget -= estimate_tokens(extra.get("content")) + MESSAGE_OVERHEAD
    prepared = trim(messages, tools, max(1, budget))
    if extra is not None:
        prepared = [*prepared, extra]
    estimated = estimate_messages(prepared, tools)
    if estimated > profile.input_budget:
        raise ContextError(
            f"Запрос слишком длинный: ~{estimated} токенов при бюджете "
            f"{profile.input_budget}. Нужно укоротить историю или сам запрос."
        )
    return prepared


def run_agent(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None = None,
    run_tool: ToolRunner | None = None,
    *,
    chat_fn: ChatFn = chat,
    max_steps: int | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
    on_event: Callable[[str], None] | None = None,
) -> AgentResult:
    if tools and run_tool is None:
        raise AgentError("Инструменты переданы, но исполнитель не задан.")
    steps_limit = profile.max_steps if max_steps is None else max_steps
    steps = 0
    tool_calls = 0
    invalid_json = 0
    repeats: dict[str, int] = {}
    usage: dict = {}
    forced_reason: str | None = None

    while steps < steps_limit:
        steps += 1
        prepared = _check_budget(profile, messages, tools)
        message, response_usage = chat_fn(profile, prepared, tools)
        _add_usage(usage, response_usage)
        calls = message.get("tool_calls")
        if not calls:
            messages.append(message)
            content = message.get("content")
            return AgentResult(
                messages,
                content if isinstance(content, str) else "",
                steps,
                tool_calls,
                usage,
                "final",
            )
        messages.append(message)
        if tools is None or run_tool is None:
            raise AgentError("Модель запросила инструмент, но инструменты не подключены.")
        for call in calls:
            if tool_calls >= max_tool_calls:
                forced_reason = "tool_limit"
                break
            tool_calls += 1
            call_id = call.get("id") or f"call_{tool_calls}"
            name, arguments, error = _parse_tool_call(call)
            if error:
                invalid_json += 1
                if invalid_json >= MAX_INVALID_JSON:
                    raise AgentError(
                        f"Останов: {invalid_json} невалидных вызовов инструментов подряд."
                    )
                messages.append(
                    _tool_message(str(call_id), name or "неизвестный", f"Ошибка: {error}")
                )
                continue
            invalid_json = 0
            if on_event:
                on_event(f"{name}: {json.dumps(arguments, ensure_ascii=False)}")
            key = _repeat_key(name, arguments)
            count = repeats.get(key, 0) + 1
            repeats[key] = count
            if count >= 3:
                raise AgentError(
                    f"Останов: инструмент «{name}» три раза вызван с теми же аргументами."
                )
            if count == 2:
                messages.append(
                    _tool_message(
                        str(call_id),
                        name,
                        "Ошибка: повторный вызов с теми же аргументами. "
                        "Измени аргументы или реши задачу иначе.",
                    )
                )
                continue
            try:
                result = run_tool(name, arguments)
            except Exception as error:
                messages.append(
                    _tool_message(str(call_id), name, f"Ошибка инструмента: {error}")
                )
                continue
            if not isinstance(result, str):
                result = str(result)
            messages.append(
                _tool_message(str(call_id), name, truncate_output(result, TOOL_RESULT_LIMIT))
            )
            if name in MUTATING_TOOLS:
                repeats.clear()
        if forced_reason:
            break

    forced_reason = forced_reason or "max_steps"
    final_message = {"role": "user", "content": FINAL_INSTRUCTION}
    prepared = _check_budget(profile, messages, None, extra=final_message)
    message, response_usage = chat_fn(profile, prepared, None)
    _add_usage(usage, response_usage)
    messages.append(message)
    content = message.get("content")
    return AgentResult(
        messages,
        content if isinstance(content, str) else "",
        steps,
        tool_calls,
        usage,
        forced_reason,
    )
