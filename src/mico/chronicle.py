from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .agent import _call_record
from .config import Profile
from .context import estimate_messages, estimate_tokens, truncate_output
from .llm import chat
from .memory import latest_plan_path, recent_paths
from .session import LLM_CALL_ERROR_LIMIT, utc_now

ChatFn = Callable[..., tuple[dict, dict]]

CHRONICLE_THRESHOLD = 0.80
CHRONICLE_KEEP_TOKENS = 12000
CHRONICLE_MAX_TOKENS = 1024
CHRONICLE_MAX_CHARS = 5000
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
) -> bool:
    if estimate_messages(messages, tools) <= int(
        profile.input_budget * CHRONICLE_THRESHOLD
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


def summary_messages(
    profile: Profile,
    previous_chronicle: str,
    old_messages: list[dict],
) -> list[dict]:
    transcript = _transcript(old_messages)
    limit = max(
        1000,
        min(
            profile.input_budget - 2000,
            profile.context - CHRONICLE_MAX_TOKENS - 1000,
        ),
    )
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
    request = summary_messages(profile, previous_chronicle, old)
    chronicle: str | None = None
    call_at = utc_now()
    call_error: str | None = None
    try:
        response, response_usage = chat_fn(
            profile,
            request,
            None,
            max_tokens=CHRONICLE_MAX_TOKENS,
        )
    except Exception as error:
        response = None
        response_usage = {}
        call_error = _error_text(error)
    call = _call_record(
        call_at,
        response_usage,
        purpose="chronicle",
        error=call_error,
    )
    if isinstance(response, dict):
        if not (
            isinstance(response_usage, dict)
            and response_usage.get("finish_reason") == "length"
        ):
            chronicle = parse_chronicle(response.get("content"))
    used_fallback = chronicle is None
    if chronicle is None:
        chronicle = fallback_chronicle(previous_chronicle, old)
    return CompactionResult(
        chronicle=chronicle,
        kept_messages=[*system, *recent],
        dropped_messages=old,
        used_fallback=used_fallback,
        call=call,
    )
