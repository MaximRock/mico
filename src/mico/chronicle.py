from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .agent import _call_record
from .config import Profile
from .context import (
    estimate_messages,
    estimate_tokens,
    request_fits,
    truncate_output,
)
from .llm import chat
from .memory import latest_plan_path, recent_paths
from .session import LLM_CALL_ERROR_LIMIT, utc_now

ChatFn = Callable[..., tuple[dict, dict]]

CHRONICLE_THRESHOLD = 0.80
CHRONICLE_KEEP_TOKENS = 12000
CHRONICLE_MAX_TOKENS = 1024
CHRONICLE_MAX_CHARS = 5000
CHRONICLE_MAX_CALLS = 12
CHRONICLE_CHUNK_TOKENS = 8000
CHRONICLE_SPLIT_DEPTH = 3
CHRONICLE_SYSTEM_PROMPT = (
    "Ты составляешь краткую хронику хода для продолжения работы. "
    "Пиши по-русски, только факты из разговора, ничего не выдумывай. "
    "Не вызывай инструменты. Сохрани пожелания и ограничения пользователя, "
    "выбранные варианты, открытые вопросы, результаты проверок и пути файлов. "
    "Верни только markdown-хронику по шаблону, не более 300 слов:\n"
    "## Хроника хода\n"
    "### Цель\n...\n"
    "### Договорённости и пожелания\n...\n"
    "### Решения\n...\n"
    "### План в работе\n...\n"
    "### Сделано\n...\n"
    "### Открытые вопросы\n...\n"
    "### Следующий шаг\n...\n"
    "### Файлы\n..."
)


@dataclass
class CompactionResult:
    chronicle: str
    kept_messages: list[dict]
    dropped_messages: list[dict]
    used_fallback: bool
    call: dict | None = None
    calls: list[dict] = field(default_factory=list)
    fallback_reason: str | None = None


def _turn_list(messages: list[dict]) -> list[list[dict]]:
    turns: list[list[dict]] = []
    for message in messages:
        if message.get("role") == "system":
            continue
        if message.get("role") == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


def _turn_cost(turn: list[dict]) -> int:
    return estimate_messages(turn) - 8


def keep_tokens_for(profile: Profile) -> int:
    return min(
        CHRONICLE_KEEP_TOKENS,
        max(1000, int(profile.input_budget * 0.5)),
    )


def split_messages(
    messages: list[dict], keep_tokens: int
) -> tuple[list[dict], list[dict]]:
    turns = _turn_list(messages)
    if not turns:
        return [], []
    start = len(turns)
    used = 0
    for index in range(len(turns) - 1, -1, -1):
        cost = _turn_cost(turns[index])
        if index < len(turns) - 1 and used + cost > keep_tokens:
            break
        used += cost
        start = index
    old = [message for turn in turns[:start] for message in turn]
    recent = [message for turn in turns[start:] for message in turn]
    return old, recent


def should_compact(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None = None,
    actual_prompt_tokens: int | float | None = None,
) -> bool:
    threshold = int(profile.input_budget * CHRONICLE_THRESHOLD)
    effective = estimate_messages(messages, tools, actual_prompt_tokens)
    if effective <= threshold and request_fits(
        profile, messages, tools, actual_prompt_tokens
    ):
        return False
    old, _ = split_messages(messages, keep_tokens_for(profile))
    return bool(old)


def _message_text(message: dict, limit: int) -> str:
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    text = text.strip()
    if text:
        text = truncate_output(text, limit)
    calls = message.get("tool_calls")
    if calls:
        parts: list[str] = []
        for call in calls if isinstance(calls, list) else []:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            name = function.get("name") or "?"
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                arguments = str(arguments or "")
            parts.append(f"{name}({truncate_output(arguments, 300)})")
        if parts:
            joined = "; ".join(parts)
            text = f"{text}\nВызов инструмента: {joined}".strip()
    return text


def _transcript(messages: list[dict]) -> str:
    blocks: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            text = _message_text(message, 4000)
            if text:
                blocks.append(f"ПОЛЬЗОВАТЕЛЬ:\n{text}")
        elif role == "assistant":
            text = _message_text(message, 4000)
            if text:
                blocks.append(f"АССИСТЕНТ:\n{text}")
        elif role == "tool":
            name = message.get("name") or "инструмент"
            text = _message_text(message, 1200)
            if text:
                blocks.append(f"ИНСТРУМЕНТ {name}:\n{text}")
    return "\n\n".join(blocks)


def _summary_limit(profile: Profile) -> int:
    return max(
        1000,
        min(
            profile.input_budget - 2000,
            profile.context - CHRONICLE_MAX_TOKENS - 1000,
        ),
    )


def summary_messages(
    profile: Profile,
    previous_chronicle: str,
    old_messages: list[dict],
) -> list[dict]:
    transcript = _transcript(old_messages)
    limit = _summary_limit(profile)
    if estimate_tokens(transcript) > limit:
        transcript = truncate_output(transcript, limit * 3)
    parts: list[str] = []
    if previous_chronicle.strip():
        parts.append(
            "Прежняя хроника (объедини её с новыми фактами):\n"
            + previous_chronicle.strip()
        )
    if transcript.strip():
        parts.append("Старая часть разговора:\n" + transcript)
    else:
        parts.append("Старая часть разговора пуста.")
    return [
        {"role": "system", "content": CHRONICLE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_chronicle(content: object) -> str | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if not text or len(text) > CHRONICLE_MAX_CHARS:
        return None
    return text


def fallback_chronicle(previous_chronicle: str, old_messages: list[dict]) -> str:
    parts: list[str] = ["## Хроника хода (кратко)"]
    if previous_chronicle.strip():
        parts.extend(["### Прежняя хроника", previous_chronicle.strip()])
    user_lines: list[str] = []
    for message in old_messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        clean = " ".join(content.split())
        if len(clean) > 160:
            clean = clean[:159].rstrip() + "…"
        user_lines.append(f"- {clean}")
    if user_lines:
        parts.append("### Реплики пользователя")
        parts.extend(user_lines[-10:])
    paths = recent_paths(old_messages)
    plan = latest_plan_path(old_messages)
    if plan and plan not in paths:
        paths.insert(0, plan)
    if paths:
        parts.append("### Файлы")
        parts.extend(f"- {path}" for path in paths)
    return "\n".join(parts)


def _error_text(error: Exception) -> str:
    message = " ".join(str(error).split())
    text = f"{type(error).__name__}: {message}" if message else type(error).__name__
    if len(text) > LLM_CALL_ERROR_LIMIT:
        text = text[: LLM_CALL_ERROR_LIMIT - 1].rstrip() + "…"
    return text


def _call_chronicle(
    profile: Profile,
    previous_chronicle: str,
    old_messages: list[dict],
    chat_fn: ChatFn,
    calls: list[dict],
) -> str | None:
    request = summary_messages(profile, previous_chronicle, old_messages)
    call_at = utc_now()
    response = None
    response_usage: dict = {}
    call_error: str | None = None
    try:
        response, response_usage = chat_fn(
            profile,
            request,
            None,
            max_tokens=CHRONICLE_MAX_TOKENS,
        )
    except Exception as error:
        call_error = _error_text(error)
    finish_reason = (
        response_usage.get("finish_reason")
        if isinstance(response_usage, dict)
        else None
    )
    chronicle: str | None = None
    if call_error is None:
        if not isinstance(response, dict):
            call_error = "модель вернула некорректный ответ хроники"
        elif finish_reason == "length":
            call_error = "ответ хроники обрезан лимитом длины (finish_reason=length)"
        else:
            chronicle = parse_chronicle(response.get("content"))
            if chronicle is None:
                call_error = "не удалось разобрать хронику"
    calls.append(
        _call_record(
            call_at,
            response_usage if isinstance(response_usage, dict) else {},
            purpose="chronicle",
            error=call_error,
        )
    )
    return chronicle


def _chunk_tokens(profile: Profile) -> int:
    return max(500, min(CHRONICLE_CHUNK_TOKENS, _summary_limit(profile) // 2))


def _chunk_messages(messages: list[dict], max_tokens: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    used = 0
    for message in messages:
        cost = max(1, estimate_tokens(message))
        if current and used + cost > max_tokens:
            chunks.append(current)
            current = []
            used = 0
        current.append(message)
        used += cost
    if current:
        chunks.append(current)
    return chunks


def _summarize_messages(
    profile: Profile,
    previous_chronicle: str,
    messages: list[dict],
    chat_fn: ChatFn,
    calls: list[dict],
    depth: int = 0,
) -> str | None:
    if len(calls) >= CHRONICLE_MAX_CALLS:
        return None
    chronicle = _call_chronicle(
        profile, previous_chronicle, messages, chat_fn, calls
    )
    if chronicle is not None:
        return chronicle
    if (
        len(messages) <= 1
        or depth >= CHRONICLE_SPLIT_DEPTH
        or len(calls) >= CHRONICLE_MAX_CALLS
    ):
        return None
    midpoint = len(messages) // 2
    left = _summarize_messages(
        profile,
        previous_chronicle,
        messages[:midpoint],
        chat_fn,
        calls,
        depth + 1,
    )
    if left is None or len(calls) >= CHRONICLE_MAX_CALLS:
        return None
    return _summarize_messages(
        profile,
        left,
        messages[midpoint:],
        chat_fn,
        calls,
        depth + 1,
    )


def _summarize_in_chunks(
    profile: Profile,
    previous_chronicle: str,
    old_messages: list[dict],
    chat_fn: ChatFn,
    calls: list[dict],
) -> str | None:
    chunks = _chunk_messages(old_messages, _chunk_tokens(profile))
    if len(chunks) <= 1:
        if len(old_messages) <= 1:
            return None
        midpoint = len(old_messages) // 2
        chunks = [
            old_messages[:midpoint],
            old_messages[midpoint:],
        ]
    current = previous_chronicle
    for chunk in chunks:
        summary = _summarize_messages(
            profile, current, chunk, chat_fn, calls
        )
        if summary is None:
            return None
        current = summary
    return current


def compact_history(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None = None,
    previous_chronicle: str = "",
    chat_fn: ChatFn | None = None,
) -> CompactionResult | None:
    if chat_fn is None:
        chat_fn = chat
    system = [message for message in messages if message.get("role") == "system"]
    body = [message for message in messages if message.get("role") != "system"]
    old, recent = split_messages(body, keep_tokens_for(profile))
    if not old:
        return None
    calls: list[dict] = []
    chronicle = _call_chronicle(
        profile, previous_chronicle, old, chat_fn, calls
    )
    if chronicle is None:
        chronicle = _summarize_in_chunks(
            profile, previous_chronicle, old, chat_fn, calls
        )
    used_fallback = chronicle is None
    fallback_reason: str | None = None
    if chronicle is None:
        chronicle = fallback_chronicle(previous_chronicle, old)
        fallback_reason = (
            calls[-1].get("error") if calls else "вызовы хроники не удались"
        )
        if not fallback_reason:
            fallback_reason = "вызовы хроники не удались"
    return CompactionResult(
        chronicle=chronicle,
        kept_messages=[*system, *recent],
        dropped_messages=old,
        used_fallback=used_fallback,
        call=calls[-1] if calls else None,
        calls=calls,
        fallback_reason=fallback_reason,
    )
