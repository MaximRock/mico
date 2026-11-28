from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import Profile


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
    messages: list[dict] = field(default_factory=list)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def _meta(session: Session) -> dict:
    return {
        "type": "meta",
        "id": session.id,
        "created_at": session.created_at,
        "workspace": session.workspace,
        "profile": session.profile,
        "model": session.model,
    }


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
    if meta is None:
        raise SessionError(f"Сессия {path}: нет meta-строки")
    return Session(
        id=str(meta.get("id") or path.stem),
        path=path,
        workspace=str(meta.get("workspace") or ""),
        profile=str(meta.get("profile") or ""),
        model=str(meta.get("model") or ""),
        created_at=str(meta.get("created_at") or ""),
        messages=messages,
    )


def check_workspace(session: Session, workspace: Path) -> None:
    if session.workspace != str(workspace):
        raise SessionError(
            f"Сессия создана в другой папке: {session.workspace}. "
            f"Сейчас открыта: {workspace}."
        )
