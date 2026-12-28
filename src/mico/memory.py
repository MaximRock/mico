from __future__ import annotations

import json
import re

RECENT_LIMIT = 8
RETRIEVAL_LIMIT = 2
SNIPPET_LIMIT = 300
MIN_TOKEN = 3
PATH_TOOLS = {"read_file", "write_file"}
PLAN_SAVED_PREFIX = "План сохранён:"
TOKEN_RE = re.compile(r"[a-zа-яё0-9_.\-/]+")
STOPWORDS = {
    "и",
    "в",
    "во",
    "на",
    "с",
    "со",
    "по",
    "что",
    "как",
    "это",
    "не",
    "а",
    "но",
    "или",
    "у",
    "к",
    "о",
    "об",
    "из",
    "за",
    "для",
    "от",
    "до",
    "же",
    "ли",
    "бы",
    "мы",
    "вы",
    "он",
    "она",
    "они",
    "я",
    "ты",
    "мне",
    "мой",
    "моя",
    "ещё",
    "еще",
    "уже",
    "там",
    "тут",
    "вот",
    "так",
    "все",
    "всё",
    "где",
    "кто",
    "чем",
    "про",
    "при",
    "над",
    "под",
    "без",
    "его",
    "её",
    "их",
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "you",
    "please",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) >= MIN_TOKEN and token not in STOPWORDS
    }


def _message_text(message: dict) -> str:
    parts: list[str] = []
    name = message.get("name")
    if isinstance(name, str) and name:
        parts.append(name)
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content)
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False)
            if isinstance(arguments, str) and arguments:
                parts.append(arguments)
    return " ".join(parts)


def _label(message: dict) -> str:
    role = message.get("role")
    if role == "user":
        return "пользователь"
    if role == "assistant":
        return "ответ"
    if role == "tool":
        name = message.get("name")
        return f"инструмент {name}" if isinstance(name, str) and name else "инструмент"
    return str(role or "сообщение")


def _snippet(text: str, limit: int = SNIPPET_LIMIT) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def recent_paths(messages: list[dict], limit: int = RECENT_LIMIT) -> list[str]:
    calls: dict[str, dict] = {}
    paths: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                function = call.get("function")
                if not isinstance(call_id, str) or not isinstance(function, dict):
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        continue
                if isinstance(arguments, dict):
                    calls[call_id] = arguments
        elif role == "tool":
            name = message.get("name")
            if name not in PATH_TOOLS:
                continue
            content = message.get("content")
            if not isinstance(content, str) or content.startswith("Ошибка"):
                continue
            arguments = calls.get(str(message.get("tool_call_id")))
            if arguments is None:
                continue
            path = arguments.get("path")
            if not isinstance(path, str):
                continue
            path = path.strip()
            if path.startswith("./"):
                path = path[2:]
            if not path:
                continue
            if path in paths:
                paths.remove(path)
            paths.append(path)
    paths.reverse()
    return paths[: max(0, limit)]


def memory_note(paths: list[str]) -> str:
    if not paths:
        return ""
    return "Недавние файлы (точные пути): " + ", ".join(paths) + "."


def latest_plan_path(messages: list[dict]) -> str:
    latest = ""
    for message in messages:
        if message.get("role") != "tool" or message.get("name") != "write_plan":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        text = content.strip()
        if not text.startswith(PLAN_SAVED_PREFIX):
            continue
        path = text[len(PLAN_SAVED_PREFIX) :].splitlines()[0].strip()
        if path:
            latest = path
    return latest


def plan_note(path: str) -> str:
    if not path:
        return ""
    return f"Последний сохранённый план: {path}."


def retrieval_note(
    messages: list[dict],
    query: str,
    limit: int = RETRIEVAL_LIMIT,
) -> str:
    tokens = _tokens(query)
    if not tokens:
        return ""
    last_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default=-1,
    )
    if last_user <= 0:
        return ""
    scored: list[tuple[int, int, dict]] = []
    for index, message in enumerate(messages[:last_user]):
        if message.get("role") == "system":
            continue
        text = _message_text(message)
        if not text:
            continue
        lowered = text.lower()
        score = sum(1 for token in tokens if token in lowered)
        if score:
            scored.append((score, index, message))
    if not scored:
        return ""
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    lines = [
        f"- {_label(message)}: {_snippet(_message_text(message))}"
        for _, _, message in scored[: max(0, limit)]
    ]
    return "Из более ранней истории:\n" + "\n".join(lines)
