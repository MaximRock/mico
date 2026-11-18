from __future__ import annotations

import json
from typing import Any

CHAT_OVERHEAD = 8
MESSAGE_OVERHEAD = 4
KEEP_RECENT = 6
TOOL_RESULT_LIMIT = 6000
MIN_TOOL_RESULT = 500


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


def estimate_messages(messages: list[dict], tools: list[dict] | None = None) -> int:
    total = CHAT_OVERHEAD
    for message in messages:
        total += _message_cost(message)
    if tools:
        total += estimate_tokens(tools) + CHAT_OVERHEAD
    return total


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


def _groups(messages: list[dict]) -> list[dict]:
    groups: list[dict] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "system":
            continue
        if role == "tool" and groups:
            groups[-1]["messages"].append(message)
            groups[-1]["indices"].append(index)
        else:
            groups.append({"messages": [message], "indices": [index]})
    return groups


def _flatten(system: list[dict], groups: list[dict], start: int) -> list[dict]:
    result = list(system)
    for group in groups[start:]:
        result.extend(group["messages"])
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
    keep_recent: int = KEEP_RECENT,
) -> list[dict]:
    system = [message for message in messages if message.get("role") == "system"]
    groups = _groups(messages)
    if not groups:
        return system

    last_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default=-1,
    )
    current_group = len(groups)
    if last_user >= 0:
        for group_index, group in enumerate(groups):
            if last_user in group["indices"]:
                current_group = group_index
                break

    recent_group = len(groups)
    if keep_recent > 0:
        count = 0
        recent_group = 0
        for group_index in range(len(groups) - 1, -1, -1):
            count += len(groups[group_index]["messages"])
            recent_group = group_index
            if count >= keep_recent:
                break

    start = min(current_group, recent_group)
    result = _flatten(system, groups, start)
    while estimate_messages(result, tools) > budget and start < current_group:
        start += 1
        result = _flatten(system, groups, start)
    if estimate_messages(result, tools) > budget:
        result = _shrink_tool_results(result, tools, budget)
    return result
