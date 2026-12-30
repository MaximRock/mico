from __future__ import annotations

import json
from typing import Any

from .config import Profile

CHAT_OVERHEAD = 8
MESSAGE_OVERHEAD = 4
KEEP_RECENT_TURNS: int | None = None
TOOL_RESULT_LIMIT = 6000
MIN_TOOL_RESULT = 500
CONTEXT_SAFETY_MARGIN = 500


def estimate_tokens(text: Any) -> int:
    if text is None:
        return 0
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def _message_cost(message: dict) -> int:
    total = MESSAGE_OVERHEAD
    total += estimate_tokens(message.get("content"))
    tool_calls = message.get("tool_calls")
    if tool_calls:
        total += estimate_tokens(tool_calls)
    name = message.get("name")
    if name:
        total += estimate_tokens(name)
    return total


def estimate_messages(
    messages: list[dict],
    tools: list[dict] | None = None,
    actual_prompt_tokens: int | float | None = None,
) -> int:
    total = CHAT_OVERHEAD
    for message in messages:
        total += _message_cost(message)
    if tools:
        total += estimate_tokens(tools) + CHAT_OVERHEAD
    if (
        isinstance(actual_prompt_tokens, (int, float))
        and not isinstance(actual_prompt_tokens, bool)
        and actual_prompt_tokens > total
    ):
        total = int(actual_prompt_tokens)
    return total


def request_reserve(profile: Profile, margin: int = CONTEXT_SAFETY_MARGIN) -> int:
    return max(0, profile.max_tokens) + max(0, margin)


def request_fits(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None = None,
    actual_prompt_tokens: int | float | None = None,
    margin: int = CONTEXT_SAFETY_MARGIN,
) -> bool:
    estimated = estimate_messages(messages, tools, actual_prompt_tokens)
    return estimated + request_reserve(profile, margin) <= profile.input_budget


def truncate_output(text: str, limit: int = TOOL_RESULT_LIMIT) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit < 40:
        return text[:limit]
    reserve = min(120, max(20, limit // 4))
    head = (limit - reserve) // 2
    tail = limit - reserve - head
    removed = len(text) - head - tail
    marker = f"\n[...обрезано {removed} символов...]\n"
    while len(marker) + head + tail > limit and (head > 0 or tail > 0):
        if head >= tail and head > 0:
            head -= 1
        elif tail > 0:
            tail -= 1
        removed = len(text) - head - tail
        marker = f"\n[...обрезано {removed} символов...]\n"
    suffix = text[len(text) - tail :] if tail > 0 else ""
    return text[:head] + marker + suffix


def _turns(messages: list[dict]) -> list[dict]:
    turns: list[dict] = []
    for index, message in enumerate(messages):
        if message.get("role") == "system":
            continue
        if message.get("role") == "user" or not turns:
            turns.append({"messages": [message], "indices": [index]})
        else:
            turns[-1]["messages"].append(message)
            turns[-1]["indices"].append(index)
    return turns


def _flatten(system: list[dict], turns: list[dict], start: int) -> list[dict]:
    result = list(system)
    for turn in turns[start:]:
        result.extend(turn["messages"])
    return result


def _shrink_tool_results(
    messages: list[dict],
    tools: list[dict] | None,
    budget: int,
) -> list[dict]:
    result = list(messages)
    while estimate_messages(result, tools) > budget:
        largest_index = -1
        largest_size = 0
        for index, message in enumerate(result):
            if message.get("role") != "tool":
                continue
            content = message.get("content")
            if isinstance(content, str) and len(content) > largest_size:
                largest_index = index
                largest_size = len(content)
        if largest_index < 0 or largest_size <= MIN_TOOL_RESULT:
            break
        limit = max(MIN_TOOL_RESULT, largest_size // 2)
        result[largest_index] = {
            **result[largest_index],
            "content": truncate_output(result[largest_index]["content"], limit),
        }
    return result


def trim(
    messages: list[dict],
    tools: list[dict] | None = None,
    budget: int = 11000,
    keep_recent_turns: int | None = KEEP_RECENT_TURNS,
) -> list[dict]:
    system = [message for message in messages if message.get("role") == "system"]
    turns = _turns(messages)
    if not turns:
        return system

    last_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default=-1,
    )
    current_turn = len(turns)
    if last_user >= 0:
        for turn_index, turn in enumerate(turns):
            if last_user in turn["indices"]:
                current_turn = turn_index
                break

    if keep_recent_turns is None:
        start = 0
    else:
        start = max(0, current_turn - max(0, keep_recent_turns))
    result = _flatten(system, turns, start)
    if estimate_messages(result, tools) > budget:
        result = _shrink_tool_results(result, tools, budget)
    while estimate_messages(result, tools) > budget and start < current_turn:
        start += 1
        result = _flatten(system, turns, start)
        if estimate_messages(result, tools) > budget:
            result = _shrink_tool_results(result, tools, budget)
    return result
