from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

if __package__:
    from .common import ToolError, ToolSpec, run_server, workspace_root
else:
    from common import ToolError, ToolSpec, run_server, workspace_root

VERSION = "0.1.0"
IGNORED_DIRS = {
    ".cache",
    ".direnv",
    ".git",
    ".mico",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "result",
    "target",
    "venv",
}
TODO_PATTERN = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
TODO_MAX_BYTES = 256 * 1024
GIT_TIMEOUT = 5.0
GIT_STATUS_LINES = 20
SCAN_LIMIT = 20_000


def _resolve_path(value: object, workspace: Path) -> Path:
    if value is None:
        value = "."
    if not isinstance(value, str) or not value.strip():
        raise ToolError("path должен быть непустой строкой.")
    if "\x00" in value:
        raise ToolError("Некорректный путь.")
    candidate = Path(value).expanduser()
    try:
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (workspace / candidate).resolve()
        )
    except (OSError, RuntimeError) as error:
        raise ToolError(f"Не могу разобрать путь: {error}") from error
    if resolved != workspace and workspace not in resolved.parents:
        raise ToolError("Путь вне workspace.")
    return resolved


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


def _iter_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in IGNORED_DIRS
            and not (current / name).is_symlink()
        )
        for name in sorted(filenames):
            path = current / name
            if path.is_symlink():
                continue
            yield path


def _relative(path: Path, workspace: Path) -> str:
    try:
        return path.relative_to(workspace).as_posix()
    except ValueError:
        return path.name


def project_map(arguments: dict[str, Any]) -> str:
    workspace = workspace_root()
    root = _resolve_path(arguments.get("path", "."), workspace)
    depth = _int_arg(arguments, "depth", 2, 1, 8)
    max_entries = _int_arg(arguments, "max_entries", 200, 1, 2000)
    if not root.exists():
        raise ToolError("Каталог не найден.")
    if not root.is_dir():
        raise ToolError("project_map работает с каталогом.")

    title = _relative(root, workspace) or "."
    lines = [f"root: {title}"]
    state = {"count": 0, "truncated": False}

    def walk(directory: Path, level: int, remaining: int) -> None:
        try:
            children = sorted(
                directory.iterdir(),
                key=lambda path: (
                    0 if path.is_dir() else 1,
                    path.name.lower(),
                ),
            )
        except OSError:
            return
        for child in children:
            if state["count"] >= max_entries:
                state["truncated"] = True
                return
            is_dir = child.is_dir()
            if is_dir and child.name in IGNORED_DIRS:
                continue
            if child.is_symlink():
                lines.append("  " * level + child.name + "@")
                state["count"] += 1
                continue
            if is_dir:
                lines.append("  " * level + child.name + "/")
                state["count"] += 1
                if remaining > 1:
                    walk(child, level + 1, remaining - 1)
            else:
                lines.append("  " * level + child.name)
                state["count"] += 1

    walk(root, 0, depth)
    if state["truncated"]:
        lines.append(f"... truncated at {max_entries} entries")
    lines.append(f"entries: {state['count']}")
    return "\n".join(lines)


def find_todos(arguments: dict[str, Any]) -> str:
    workspace = workspace_root()
    root = _resolve_path(arguments.get("path", "."), workspace)
    limit = _int_arg(arguments, "limit", 100, 1, 500)
    if not root.exists():
        raise ToolError("Путь не найден.")

    results: list[str] = []
    truncated = False
    for path in _iter_files(root):
        try:
            if path.stat().st_size > TODO_MAX_BYTES:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        relative = _relative(path, workspace)
        for number, line in enumerate(text.splitlines(), 1):
            if TODO_PATTERN.search(line) is None:
                continue
            if len(results) >= limit:
                truncated = True
                break
            results.append(f"{relative}:{number}: {line.strip()[:160]}")
        if truncated:
            break

    lines = [f"todos: {len(results)}"]
    lines.extend(results)
    if truncated:
        lines.append(f"... truncated at {limit}")
    return "\n".join(lines)


def _git(workspace: Path, *args: str) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["GIT_PAGER"] = "cat"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        result = subprocess.run(
            ["git", "--no-pager", "-C", str(workspace), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT,
            check=False,
            env=env,
        )
    except FileNotFoundError as error:
        raise ToolError("git не найден.") from error
    except subprocess.TimeoutExpired as error:
        raise ToolError(
            f"git не ответил за {GIT_TIMEOUT:g} с."
        ) from error
    return result.returncode, result.stdout, result.stderr


def git_summary(arguments: dict[str, Any]) -> str:
    workspace = workspace_root()
    code, output, _ = _git(workspace, "rev-parse", "--is-inside-work-tree")
    if code != 0 or output.strip() != "true":
        return "git: no repository"

    code, output, _ = _git(workspace, "rev-parse", "--abbrev-ref", "HEAD")
    branch = output.strip() if code == 0 and output.strip() else "unknown"

    code, output, _ = _git(workspace, "log", "-1", "--format=%h %s")
    head = output.strip()[:160] if code == 0 and output.strip() else ""

    code, output, _ = _git(workspace, "status", "--short")
    status_lines = [line for line in output.splitlines() if line.strip()]
    if code != 0:
        status_lines = []

    code, output, _ = _git(workspace, "log", "--oneline", "-5", "--")
    commits = (
        [line.strip()[:160] for line in output.splitlines() if line.strip()]
        if code == 0
        else []
    )

    lines = ["git: yes", f"branch: {branch}"]
    if head:
        lines.append(f"head: {head}")
    if not status_lines:
        lines.append("status: clean")
    else:
        lines.append(f"status: {len(status_lines)} changed")
        lines.extend(status_lines[:GIT_STATUS_LINES])
        if len(status_lines) > GIT_STATUS_LINES:
            lines.append(
                f"... ещё {len(status_lines) - GIT_STATUS_LINES}"
            )
    if commits:
        lines.append("recent:")
        lines.extend(commits)
    return "\n".join(lines)


def recent_files(arguments: dict[str, Any]) -> str:
    workspace = workspace_root()
    limit = _int_arg(arguments, "limit", 10, 1, 100)
    found: list[tuple[float, str]] = []
    scanned = 0
    for path in _iter_files(workspace):
        scanned += 1
        if scanned > SCAN_LIMIT:
            break
        try:
            modified = path.stat().st_mtime
        except OSError:
            continue
        found.append((modified, _relative(path, workspace)))
    found.sort(key=lambda item: item[0], reverse=True)
    shown = found[:limit]
    lines = [f"recent: {len(shown)}"]
    for modified, relative in shown:
        stamp = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M")
        lines.append(f"{stamp}  {relative}")
    return "\n".join(lines)


TOOLS = (
    ToolSpec(
        name="project_map",
        description=(
            "Compact directory tree of the workspace. Read-only, skips "
            "generated directories, and never leaves the workspace."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "directory inside the workspace",
                    "default": ".",
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 2,
                },
                "max_entries": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "default": 200,
                },
            },
            "additionalProperties": False,
        },
        handler=project_map,
    ),
    ToolSpec(
        name="find_todos",
        description=(
            "Find TODO, FIXME, HACK and XXX comments in text files under "
            "the workspace. Read-only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file or directory inside the workspace",
                    "default": ".",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 100,
                },
            },
            "additionalProperties": False,
        },
        handler=find_todos,
    ),
    ToolSpec(
        name="git_summary",
        description=(
            "Read-only git summary: branch, HEAD, short status and the five "
            "latest commits. Never fetches and never touches the network."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=git_summary,
    ),
    ToolSpec(
        name="recent_files",
        description=(
            "Recently modified files in the workspace, newest first. "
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
        handler=recent_files,
    ),
)


def main() -> int:
    return run_server("mico-project", VERSION, TOOLS)


if __name__ == "__main__":
    raise SystemExit(main())
