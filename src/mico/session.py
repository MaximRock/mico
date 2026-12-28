from __future__ import annotations

import json
import os
import secrets
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import Profile

NAME_LIMIT = 60


class SessionError(Exception):
    pass


@dataclass
class Session:
    id: str
    path: Path
    workspace: str
    profile: str
    model: str
    created_at: str
    name: str = ""
    messages: list[dict] = field(default_factory=list)
    chronicle: str = ""
    chronicle_covers: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def _meta(session: Session) -> dict:
    meta = {
        "type": "meta",
        "id": session.id,
        "created_at": session.created_at,
        "workspace": session.workspace,
        "profile": session.profile,
        "model": session.model,
    }
    if session.name:
        meta["name"] = session.name
    return meta


def validate_name(name: str) -> str:
    clean = name.strip()
    if not clean:
        raise SessionError("Имя сессии не может быть пустым.")
    if len(clean) > NAME_LIMIT:
        raise SessionError(
            f"Имя сессии слишком длинное: максимум {NAME_LIMIT} символов."
        )
    if any(not char.isprintable() for char in clean):
        raise SessionError(
            "В имени сессии нельзя использовать переводы строк "
            "и управляющие символы."
        )
    return clean


def _write_atomic(path: Path, content: str) -> None:
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent
        )
    except OSError as error:
        raise SessionError(
            f"Не могу переименовать сессию {path}: {error}"
        ) from error
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        try:
            os.chmod(temporary_path, path.stat().st_mode)
        except OSError:
            pass
        os.replace(temporary_path, path)
    except OSError as error:
        try:
            temporary_path.unlink()
        except OSError:
            pass
        raise SessionError(
            f"Не могу переименовать сессию {path}: {error}"
        ) from error


def _write_name(session: Session, name: str) -> None:
    try:
        lines = session.path.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError as error:
        raise SessionError(
            f"Не могу прочитать сессию {session.path}: {error}"
        ) from error
    updated = False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("type") == "meta":
            if name:
                item["name"] = name
            else:
                item.pop("name", None)
            lines[index] = json.dumps(item, ensure_ascii=False) + "\n"
            updated = True
            break
    if not updated:
        raise SessionError(f"Сессия {session.path}: нет meta-строки")
    _write_atomic(session.path, "".join(lines))
    session.name = name


def rename_session(session: Session, name: str) -> None:
    _write_name(session, validate_name(name))


def clear_session_name(session: Session) -> None:
    _write_name(session, "")


def create_session(session_dir: Path, workspace: Path, profile: Profile) -> Session:
    try:
        session_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SessionError(f"Не могу создать папку сессий {session_dir}: {error}") from error
    session_id = _new_id()
    session = Session(
        id=session_id,
        path=session_dir / f"{session_id}.jsonl",
        workspace=str(workspace),
        profile=profile.name,
        model=profile.model,
        created_at=_now(),
    )
    try:
        with session.path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(_meta(session), ensure_ascii=False) + "\n")
    except OSError as error:
        raise SessionError(f"Не могу создать сессию {session.path}: {error}") from error
    return session


def append_message(session: Session, message: dict) -> None:
    line = json.dumps(
        {"type": "message", "message": message},
        ensure_ascii=False,
    )
    try:
        with session.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as error:
        raise SessionError(f"Не могу записать сессию {session.path}: {error}") from error
    session.messages.append(message)


def append_chronicle(session: Session, text: str, covers: int) -> None:
    if not isinstance(text, str) or not text.strip():
        raise SessionError("Хроника не должна быть пустой.")
    if isinstance(covers, bool) or not isinstance(covers, int) or covers < 0:
        raise SessionError("Число покрытых сообщений должно быть >= 0.")
    event = {
        "type": "chronicle",
        "text": text.strip(),
        "covers": covers,
        "updated_at": _now(),
    }
    line = json.dumps(event, ensure_ascii=False)
    try:
        with session.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as error:
        raise SessionError(
            f"Не могу записать сессию {session.path}: {error}"
        ) from error
    session.chronicle = text.strip()
    session.chronicle_covers = covers


def restore_messages(session: Session) -> list[dict]:
    if not session.chronicle:
        return list(session.messages)
    covers = max(0, min(session.chronicle_covers, len(session.messages)))
    return list(session.messages[covers:])


def delete_session(session: Session) -> None:
    try:
        session.path.unlink()
    except OSError as error:
        raise SessionError(
            f"Не могу удалить сессию {session.path}: {error}"
        ) from error


def list_sessions(session_dir: Path) -> list[Session]:
    if not session_dir.exists():
        return []
    result: list[Session] = []
    for path in session_dir.glob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as handle:
                first = handle.readline()
            meta = json.loads(first)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict) or meta.get("type") != "meta":
            continue
        result.append(
            Session(
                id=str(meta.get("id") or path.stem),
                path=path,
                workspace=str(meta.get("workspace") or ""),
                profile=str(meta.get("profile") or ""),
                model=str(meta.get("model") or ""),
                created_at=str(meta.get("created_at") or ""),
                name=str(meta.get("name") or ""),
            )
        )
    result.sort(key=lambda session: session.path.name, reverse=True)
    return result


def load_session(path: Path) -> Session:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise SessionError(f"Не могу прочитать сессию {path}: {error}") from error
    meta: dict | None = None
    messages: list[dict] = []
    chronicle = ""
    chronicle_covers = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            if index == len(lines) - 1:
                continue
            raise SessionError(f"Сессия {path}: кривая строка {index + 1}: {error}") from error
        if not isinstance(item, dict):
            raise SessionError(f"Сессия {path}: строка {index + 1} не объект JSON")
        if item.get("type") == "meta":
            if meta is None:
                meta = item
        elif item.get("type") == "message":
            message = item.get("message")
            if isinstance(message, dict):
                messages.append(message)
        elif item.get("type") == "chronicle":
            text = item.get("text")
            covers = item.get("covers")
            if (
                isinstance(text, str)
                and text.strip()
                and isinstance(covers, int)
                and not isinstance(covers, bool)
                and covers >= 0
            ):
                chronicle = text.strip()
                chronicle_covers = covers
    if meta is None:
        raise SessionError(f"Сессия {path}: нет meta-строки")
    return Session(
        id=str(meta.get("id") or path.stem),
        path=path,
        workspace=str(meta.get("workspace") or ""),
        profile=str(meta.get("profile") or ""),
        model=str(meta.get("model") or ""),
        created_at=str(meta.get("created_at") or ""),
        name=str(meta.get("name") or ""),
        messages=messages,
        chronicle=chronicle,
        chronicle_covers=chronicle_covers,
    )


def check_workspace(session: Session, workspace: Path) -> None:
    if session.workspace != str(workspace):
        raise SessionError(
            f"Сессия создана в другой папке: {session.workspace}. "
            f"Сейчас открыта: {workspace}."
        )
