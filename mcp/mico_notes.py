from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from .common import ToolError, ToolSpec, run_server, workspace_root
else:
    from common import ToolError, ToolSpec, run_server, workspace_root

VERSION = "0.1.0"
NOTES_DIR = ".mico"
NOTES_FILE = "notes.jsonl"
MAX_TEXT = 4000
MAX_TAGS = 10
MAX_TAG = 32


def _check_inside(workspace: Path, path: Path) -> None:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as error:
        raise ToolError("Не могу проверить путь заметок.") from error
    if resolved != workspace and workspace not in resolved.parents:
        raise ToolError("Файл заметок вне workspace.")


def _notes_path(workspace: Path) -> Path:
    directory = workspace / NOTES_DIR
    _check_inside(workspace, directory)
    path = directory / NOTES_FILE
    _check_inside(workspace, path)
    return path


def _load(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    except OSError as error:
        raise ToolError(f"Не могу прочитать заметки: {error}") from error
    notes: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        note_text = data.get("text")
        if not isinstance(note_text, str) or not note_text.strip():
            continue
        raw_tags = data.get("tags")
        tags = (
            [tag for tag in raw_tags if isinstance(tag, str)]
            if isinstance(raw_tags, list)
            else []
        )
        created = data.get("created")
        note_id = data.get("id")
        notes.append(
            {
                "id": (
                    note_id
                    if isinstance(note_id, int)
                    and not isinstance(note_id, bool)
                    else None
                ),
                "created": created if isinstance(created, str) else "",
                "tags": tags,
                "text": note_text,
            }
        )
    return notes


def _format(note: dict[str, Any], fallback: int) -> str:
    note_id = note["id"] if note["id"] is not None else fallback
    when = note["created"][:16].replace("T", " ")
    tags = f" [{', '.join(note['tags'])}]" if note["tags"] else ""
    text = " ".join(note["text"].split())
    if len(text) > 300:
        text = text[:297] + "..."
    return f"#{note_id}  {when}{tags}  {text}"


def _int_arg(
    arguments: dict[str, Any],
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = arguments.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} должен быть целым числом.")
    if not minimum <= value <= maximum:
        raise ToolError(f"{name} должен быть от {minimum} до {maximum}.")
    return value


def _tags(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw: list[object] = value.split(",")
    elif isinstance(value, list):
        raw = value
    else:
        raise ToolError("tags должны быть строкой или списком строк.")
    tags: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ToolError("Теги должны быть строками.")
        tag = " ".join(item.split())
        if not tag:
            continue
        if len(tag) > MAX_TAG:
            raise ToolError(f"Тег длиннее {MAX_TAG} символов.")
        if tag not in tags:
            tags.append(tag)
    if len(tags) > MAX_TAGS:
        raise ToolError(f"Не больше {MAX_TAGS} тегов.")
    return tags


def note_add(arguments: dict[str, Any]) -> str:
    text = arguments.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ToolError("Нужен непустой текст заметки.")
    text = text.strip()
    if len(text) > MAX_TEXT:
        raise ToolError(f"Текст длиннее {MAX_TEXT} символов.")
    tags = _tags(arguments.get("tags"))
    workspace = workspace_root()
    path = _notes_path(workspace)
    notes = _load(path)
    ids = [note["id"] for note in notes if note["id"] is not None]
    note_id = max(ids, default=0) + 1
    record = {
        "id": note_id,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tags": tags,
        "text": text,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:
        raise ToolError(f"Не могу записать заметку: {error}") from error
    return "added " + _format(record, note_id)


def note_search(arguments: dict[str, Any]) -> str:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Нужен непустой query.")
    limit = _int_arg(arguments, "limit", 5, 1, 50)
    workspace = workspace_root()
    notes = _load(_notes_path(workspace))
    tokens = query.lower().split()
    matches: list[tuple[int, int, dict[str, Any]]] = []
    for index, note in enumerate(notes):
        haystack = (note["text"] + " " + " ".join(note["tags"])).lower()
        if not all(token in haystack for token in tokens):
            continue
        score = sum(haystack.count(token) for token in tokens)
        matches.append((score, index, note))
    if not matches:
        return "matches: 0"
    matches.sort(key=lambda item: (-item[0], -item[1]))
    shown = matches[:limit]
    lines = [f"matches: {len(matches)}"]
    for _, index, note in shown:
        lines.append(_format(note, index + 1))
    if len(matches) > len(shown):
        lines.append(f"... shown {len(shown)} of {len(matches)}")
    return "\n".join(lines)


def note_list(arguments: dict[str, Any]) -> str:
    limit = _int_arg(arguments, "limit", 10, 1, 100)
    workspace = workspace_root()
    notes = _load(_notes_path(workspace))
    if not notes:
        return "notes: 0"
    start = max(0, len(notes) - limit)
    lines = [f"notes: {len(notes)}"]
    for index in range(len(notes) - 1, start - 1, -1):
        lines.append(_format(notes[index], index + 1))
    return "\n".join(lines)


TOOLS = (
    ToolSpec(
        name="note_add",
        description=(
            "Append a note with optional tags to .mico/notes.jsonl inside "
            "the workspace. This is the only tool that writes."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "note text",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "optional tags, at most 10",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        handler=note_add,
    ),
    ToolSpec(
        name="note_search",
        description=(
            "Lexical search over notes. All query words must be present; "
            "results are ranked by occurrence count. No embeddings."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "words to find",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 5,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=note_search,
    ),
    ToolSpec(
        name="note_list",
        description=(
            "List the latest notes from .mico/notes.jsonl, newest first. "
            "Read-only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 10,
                }
            },
            "additionalProperties": False,
        },
        handler=note_list,
    ),
)


def main() -> int:
    return run_server("mico-notes", VERSION, TOOLS)


if __name__ == "__main__":
    raise SystemExit(main())
