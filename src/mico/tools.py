from __future__ import annotations

import difflib
import fnmatch
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .commands import CommandError, run_readonly
from .config import AgentSettings, SSHSettings
from .context import estimate_tokens, truncate_output
from .ssh import (
    INFO_SECTIONS,
    TIMEOUT_MAX,
    TIMEOUT_MIN,
    SSH_OUTPUT_LIMIT,
    SSHError,
    collect_info,
    effective_timeout,
    format_result,
    read_remote,
    run_remote,
    run_script,
    write_remote,
)
from .web import PAGE_TEXT_LIMIT, SEARCH_LIMIT, WebError, fetch_page, format_results, search_web

MAX_LINES = 400
MAX_BYTES = 48 * 1024
MAX_ENTRIES = 300
MAX_MATCHES = 100
MAX_DEPTH = 3
BASH_TIMEOUT = 60
BASH_OUTPUT_LIMIT = 6000
SCHEMA_BUDGET = 4000
PLAN_TITLE_LIMIT = 120
PLAN_CONTENT_LIMIT = 32 * 1024
PLAN_SLUG_LIMIT = 60
DANGEROUS = ("rm -rf", "sudo ", "dd if=", "mkfs", "curl ", "wget ")
SKIP_DIRS = {".git", "__pycache__", ".direnv", ".venv", "node_modules"}


class ToolError(Exception):
    pass


@dataclass
class Approvals:
    auto: bool = False
    turn_approved: bool = False

    def reset_turn(self) -> None:
        self.turn_approved = False

    def reset(self) -> None:
        self.auto = False
        self.turn_approved = False


@dataclass(frozen=True)
class ToolContext:
    workspace: Path
    confirm: Callable[[str], bool] | None = None
    mode: str = "build"
    web: bool = True
    confirm_remote: Callable[[str], bool] | None = None
    confirm_ssh: Callable[[str], bool] | None = None
    agents: AgentSettings = AgentSettings()
    ssh: SSHSettings = SSHSettings()
    plan_dir: Path | None = None
    approvals: Approvals = field(default_factory=Approvals)
    chronicle: str = ""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, ToolContext], str]
    group: str = "core"
    plan_allowed: bool = True
    mutates: bool = False


def _as_int(value: object, name: str, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ToolError(f"{name} должен быть целым числом")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise ToolError(f"{name} должен быть целым числом")


def _resolve_path(context: ToolContext, raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("path должен быть непустой строкой")
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = context.workspace / candidate
    resolved = candidate.resolve()
    if resolved != context.workspace and context.workspace not in resolved.parents:
        raise ToolError(f"Путь вне рабочей папки: {raw}")
    return resolved


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _resolve_read_path(context: ToolContext, raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("path должен быть непустой строкой")
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = context.workspace / candidate
    resolved = candidate.resolve()
    if _inside(resolved, context.workspace):
        return resolved
    if context.plan_dir is not None:
        plan_root = context.plan_dir.expanduser().resolve()
        if _inside(resolved, plan_root):
            return resolved
    raise ToolError(f"Путь вне рабочей папки и папки планов: {raw}")


def _read_file(args: dict, context: ToolContext) -> str:
    path = _resolve_read_path(context, args.get("path"))
    start = _as_int(args.get("start"), "start", 1)
    if start is None:
        start = 1
    end = _as_int(args.get("end"), "end")
    if start < 1:
        raise ToolError("start должен быть >= 1")
    if end is not None and end < start:
        raise ToolError("end должен быть >= start")
    limit = end if end is not None else start + MAX_LINES - 1
    if not path.exists():
        raise ToolError(
            f"Файл не найден: {args.get('path')}. "
            "Проверь путь через list_files или grep."
        )
    if not path.is_file():
        raise ToolError(f"Это не файл: {args.get('path')}")
    lines: list[str] = []
    used = 0
    truncated = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, 1):
                if number < start:
                    continue
                if number > limit:
                    truncated = True
                    break
                clean = line.rstrip("\n")
                piece = f"{number:>5}  {clean}"
                size = len(piece.encode("utf-8"))
                if used + size > MAX_BYTES:
                    truncated = True
                    break
                lines.append(piece)
                used += size
    except OSError as error:
        raise ToolError(f"Не могу прочитать файл: {error}") from error
    if truncated:
        lines.append("...обрезано...")
    return "\n".join(lines) if lines else "(пусто)"


def _read_base(context: ToolContext, path: Path) -> Path:
    if _inside(path, context.workspace):
        return context.workspace
    if context.plan_dir is not None:
        plan_root = context.plan_dir.expanduser().resolve()
        if _inside(path, plan_root):
            return plan_root
    raise ToolError(f"Путь вне рабочей папки и папки планов: {path}")


def _list_files(args: dict, context: ToolContext) -> str:
    path = _resolve_read_path(context, args.get("path", "."))
    depth = _as_int(args.get("depth"), "depth", 2)
    if depth is None:
        depth = 2
    if depth < 1 or depth > MAX_DEPTH:
        raise ToolError(f"depth должен быть от 1 до {MAX_DEPTH}")
    if not path.exists():
        raise ToolError(f"Папка не найдена: {args.get('path')}")
    base = _read_base(context, path)
    if path.is_file():
        return str(path.relative_to(base))
    base_depth = 0 if path == base else len(path.relative_to(base).parts)
    entries: list[str] = []
    for root, dirs, files in os.walk(path, followlinks=False):
        rel_root = Path(root).relative_to(base)
        level = len(rel_root.parts) - base_depth
        dirs[:] = sorted(name for name in dirs if name not in SKIP_DIRS)
        if level >= depth:
            dirs[:] = []
            continue
        for name in dirs:
            entries.append(f"{rel_root / name}/")
            if len(entries) >= MAX_ENTRIES:
                break
        if len(entries) >= MAX_ENTRIES:
            break
        for name in sorted(files):
            entries.append(str(rel_root / name))
            if len(entries) >= MAX_ENTRIES:
                break
        if len(entries) >= MAX_ENTRIES:
            break
    if len(entries) >= MAX_ENTRIES:
        entries.append(f"...показано первые {MAX_ENTRIES} записей...")
    return "\n".join(entries) if entries else "(пусто)"


def _grep_rg(
    context: ToolContext,
    pattern: str,
    path: Path,
    include: str | None,
) -> list[str] | None:
    relative = str(path.relative_to(context.workspace))
    command = [
        "rg",
        "--line-number",
        "--no-heading",
        "--with-filename",
        "--color",
        "never",
        "--no-messages",
        "--max-count",
        str(MAX_MATCHES),
    ]
    if include:
        command.extend(["--glob", include])
    command.extend(["--", pattern, relative])
    try:
        result = subprocess.run(
            command,
            cwd=context.workspace,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, OSError):
        return None
    except subprocess.TimeoutExpired as error:
        raise ToolError("grep: таймаут") from error
    if result.returncode not in (0, 1):
        return None
    return result.stdout.splitlines()


def _grep_python(
    context: ToolContext,
    pattern: str,
    path: Path,
    include: str | None,
) -> list[str]:
    regex = re.compile(pattern)
    files: list[Path] = []
    if path.is_file():
        files = [path]
    else:
        for root, dirs, names in os.walk(path, followlinks=False):
            dirs[:] = sorted(name for name in dirs if name not in SKIP_DIRS)
            for name in sorted(names):
                candidate = Path(root) / name
                if include and not fnmatch.fnmatch(candidate.name, include):
                    continue
                files.append(candidate)
    results: list[str] = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        relative = file.relative_to(context.workspace)
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                results.append(f"{relative}:{number}: {line}")
                if len(results) >= MAX_MATCHES:
                    return results
    return results


def _grep(args: dict, context: ToolContext) -> str:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ToolError("pattern должен быть непустой строкой")
    try:
        re.compile(pattern)
    except re.error as error:
        raise ToolError(f"невалидный regex: {error}") from error
    path = _resolve_path(context, args.get("path", "."))
    include = args.get("include")
    if include is not None and (not isinstance(include, str) or not include):
        raise ToolError("include должен быть непустой строкой")
    lines = _grep_rg(context, pattern, path, include)
    if lines is None:
        lines = _grep_python(context, pattern, path, include)
    formatted: list[str] = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit():
            name = parts[0][2:] if parts[0].startswith("./") else parts[0]
            formatted.append(f"{name}:{parts[1]}: {parts[2].lstrip()}")
        else:
            formatted.append(line)
    formatted = [line for line in formatted if line.strip()][:MAX_MATCHES]
    return "\n".join(formatted) if formatted else "Совпадений нет."


def _confirm(context: ToolContext, prompt: str) -> bool:
    if context.confirm is None:
        return False
    return context.confirm(prompt)


def _make_diff(path: Path, new_content: str) -> str:
    old = ""
    if path.exists() and path.is_file():
        old = path.read_text(encoding="utf-8", errors="replace")
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=str(path.name),
            tofile=str(path.name),
        )
    )
    return diff or "(без изменений)"


def _write_file(args: dict, context: ToolContext) -> str:
    path = _resolve_path(context, args.get("path"))
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content должен быть строкой")
    diff = _make_diff(path, content)
    relative = path.relative_to(context.workspace)
    prompt = f"Записать {relative}?\n{diff}\n"
    if not _confirm(context, prompt):
        raise ToolError("Отказ пользователя: запись отменена.")
    temporary: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=".mico-", suffix=".tmp"
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        if path.exists():
            os.chmod(temporary, path.stat().st_mode)
        os.replace(temporary, path)
        temporary = None
    except OSError as error:
        raise ToolError(f"Не могу записать файл: {error}") from error
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    lines = len(content.splitlines())
    size = len(content.encode("utf-8"))
    return f"Записано: {relative} ({lines} строк, {size} байт)\n{diff}"


def _plan_slug(title: str) -> str:
    slug = re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE)
    slug = slug.strip("-_")[:PLAN_SLUG_LIMIT].strip("-_")
    return slug or "plan"


def _write_plan(args: dict, context: ToolContext) -> str:
    if context.mode != "plan":
        raise ToolError("write_plan доступен только в plan.")
    if context.plan_dir is None:
        raise ToolError("папка планов не настроена.")
    title = args.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ToolError("title должен быть непустой строкой")
    title = title.strip()
    if len(title) > PLAN_TITLE_LIMIT:
        raise ToolError(
            f"title слишком длинный: {len(title)} > {PLAN_TITLE_LIMIT} символов"
        )
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content должен быть строкой")
    if not content.strip():
        raise ToolError("content не должен быть пустым")
    if "\x00" in content:
        raise ToolError("content содержит недопустимый символ")
    size = len(content.encode("utf-8"))
    if size > PLAN_CONTENT_LIMIT:
        raise ToolError(
            f"content слишком длинный: {size} > {PLAN_CONTENT_LIMIT} байт"
        )
    payload = content if content.endswith("\n") else content + "\n"
    plan_dir = context.plan_dir.expanduser()
    try:
        plan_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        plan_dir.chmod(0o700)
    except OSError as error:
        raise ToolError(f"не могу создать папку планов: {error}") from error
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = _plan_slug(title)
    for index in range(100):
        suffix = "" if index == 0 else f"-{index + 1}"
        path = plan_dir / f"{stamp}-{slug}{suffix}.md"
        try:
            descriptor = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            continue
        except OSError as error:
            raise ToolError(f"не могу создать план: {error}") from error
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
        except OSError as error:
            try:
                path.unlink()
            except OSError:
                pass
            raise ToolError(f"не могу записать план: {error}") from error
        return f"План сохранён: {path}"
    raise ToolError("не могу подобрать имя файла плана")


def _bash(args: dict, context: ToolContext) -> str:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command должен быть непустой строкой")
    if context.mode == "plan":
        try:
            result = run_readonly(command, context.workspace, BASH_TIMEOUT)
        except CommandError as error:
            raise ToolError(
                f"plan: {error}. Это plan: для изменений переключите /mode build."
            ) from error
        output = result.stdout + result.stderr
        return (
            f"код: {result.returncode}\n"
            f"{truncate_output(output, BASH_OUTPUT_LIMIT) or '(пусто)'}"
        )
    warning = ""
    if any(pattern in command for pattern in DANGEROUS):
        warning = "\nВНИМАНИЕ: похоже на опасную команду.\n"
    prompt = f"Выполнить в {context.workspace}:\n{command}{warning}\n"
    if not _confirm(context, prompt):
        raise ToolError("Отказ пользователя: команда не выполнена.")
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=context.workspace,
            capture_output=True,
            text=True,
            timeout=BASH_TIMEOUT,
        )
    except subprocess.TimeoutExpired as error:
        raise ToolError(f"bash: таймаут {BASH_TIMEOUT} секунд") from error
    except OSError as error:
        raise ToolError(f"Не могу запустить команду: {error}") from error
    output = (result.stdout or "") + (result.stderr or "")
    return f"код: {result.returncode}\n{truncate_output(output, BASH_OUTPUT_LIMIT) or '(пусто)'}"


def _web_search(args: dict, context: ToolContext) -> str:
    if not context.web:
        raise ToolError("Интернет-поиск отключён (--no-web).")
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query должен быть непустой строкой")
    limit = _as_int(args.get("limit"), "limit")
    if limit is None:
        limit = SEARCH_LIMIT
    cleaned = query.strip()
    try:
        results = search_web(cleaned, limit)
    except WebError as error:
        raise ToolError(str(error)) from error
    return format_results(cleaned, results)


def _fetch_url(args: dict, context: ToolContext) -> str:
    if not context.web:
        raise ToolError("Загрузка страниц отключена (--no-web).")
    url = args.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ToolError("url должен быть непустой строкой")
    limit = _as_int(args.get("limit"), "limit")
    if limit is None:
        limit = PAGE_TEXT_LIMIT
    try:
        return fetch_page(url.strip(), limit)
    except WebError as error:
        raise ToolError(str(error)) from error


def _ssh_timeout(args: dict) -> int | None:
    if args.get("timeout") is None:
        return None
    value = _as_int(args.get("timeout"), "timeout")
    if value is None or not TIMEOUT_MIN <= value <= TIMEOUT_MAX:
        raise ToolError(
            f"timeout должен быть от {TIMEOUT_MIN} до {TIMEOUT_MAX} секунд"
        )
    return value


def _require_confirm_ssh(context: ToolContext) -> Callable[[str], bool]:
    if context.confirm_ssh is None:
        raise ToolError(
            "SSH-подтверждение недоступно в режиме -p: "
            "запустите REPL без -p и повторите команду там"
        )
    return context.confirm_ssh


def _ssh(args: dict, context: ToolContext) -> str:
    if not context.ssh.enabled:
        raise ToolError("SSH отключён (--no-ssh).")
    action = args.get("action")
    if action not in {"info", "read", "run", "write", "script"}:
        raise ToolError("action должен быть info, read, run, write или script")
    host = args.get("host")
    if not isinstance(host, str) or not host.strip():
        raise ToolError("host должен быть непустой строкой")
    try:
        if action == "info":
            section = args.get("section", "base")
            if not isinstance(section, str):
                raise ToolError("section должен быть строкой")
            return format_result(collect_info(context.ssh, host, section))
        if action == "read":
            path = args.get("path")
            if not isinstance(path, str) or not path.strip():
                raise ToolError("для read нужен path")
            content = read_remote(context.ssh, host, path)
            return truncate_output(content, SSH_OUTPUT_LIMIT) or "(пусто)"
        if action == "run":
            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ToolError("для run нужен command")
            timeout = _ssh_timeout(args)
            if context.mode != "plan":
                confirm = _require_confirm_ssh(context)
                wait = effective_timeout(context.ssh, timeout)
                prompt = f"Выполнить на {host} (timeout: {wait:g} с): {command}?"
                if not confirm(prompt):
                    raise ToolError("отказ пользователя: команда отменена")
            result = run_remote(
                context.ssh, host, command, context.mode, timeout=timeout
            )
            return format_result(result)
        if action == "script":
            if context.mode != "build":
                raise ToolError(
                    "ssh script доступен только в build. "
                    "Это plan: переключите /mode build."
                )
            script = args.get("script")
            if not isinstance(script, str) or not script.strip():
                raise ToolError("для script нужен script")
            timeout = _ssh_timeout(args)
            confirm = _require_confirm_ssh(context)
            result = run_script(
                context.ssh, host, script, confirm, timeout=timeout
            )
            return format_result(result)
        if context.mode != "build":
            raise ToolError(
                "ssh write доступен только в build. "
                "Это plan: переключите /mode build."
            )
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ToolError("для write нужен path")
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("для write нужен content")
        confirm = _require_confirm_ssh(context)
        return write_remote(
            context.ssh,
            host,
            path,
            content,
            confirm,
        )
    except SSHError as error:
        raise ToolError(f"ssh: {error}") from error


def ssh_tool(mode: str) -> Tool:
    actions = ["info", "read", "run"]
    if mode != "plan":
        actions.extend(["write", "script"])
    return Tool(
        name="ssh",
        description=(
            "Inspect or manage a host from ssh.hosts. Actions: info (sections), "
            "read, run, write (build only), script (build only)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": actions,
                    "description": "Operation to perform on the host.",
                },
                "host": {
                    "type": "string",
                    "description": "Host name from ssh.hosts in the config.",
                },
                "section": {
                    "type": "string",
                    "enum": list(INFO_SECTIONS),
                    "description": (
                        "Info section, default base. Use network, security, "
                        "packages, services, app or logs for a full survey."
                    ),
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute remote path inside read_roots (read) or "
                        "write_roots (write) of the host."
                    ),
                },
                "command": {
                    "type": "string",
                    "description": "Command to run (run).",
                },
                "content": {
                    "type": "string",
                    "description": "Full new file content (write).",
                },
                "script": {
                    "type": "string",
                    "description": (
                        "Whole shell script to run (script, build only, "
                        "up to 20 KB). The user sees it all before confirming."
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        "Timeout in seconds, 1-900 (run/script). "
                        "Default is command_timeout from the config."
                    ),
                },
            },
            "required": ["action", "host"],
        },
        handler=_ssh,
        group="ssh",
        plan_allowed=True,
        mutates=True,
    )


def _ssh_enabled(value: SSHSettings | bool | None) -> bool:
    if isinstance(value, SSHSettings):
        return value.enabled
    return bool(value)


def default_tools(
    mode: str = "build",
    web: bool = True,
    ssh: SSHSettings | bool | dict[str, Tool] | None = None,
    mcp_tools: dict[str, Tool] | None = None,
    extra_tools: dict[str, Tool] | None = None,
) -> dict[str, Tool]:
    if isinstance(ssh, dict) and extra_tools is None:
        extra_tools = ssh
        ssh = None
    tools = {
        "read_file": Tool(
            name="read_file",
            description="Read a text file, optionally only a range of lines.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside the workspace."},
                    "start": {"type": "integer", "description": "First line, 1-based."},
                    "end": {"type": "integer", "description": "Last line, inclusive."},
                },
                "required": ["path"],
            },
            handler=_read_file,
            group="core",
            plan_allowed=True,
            mutates=False,
        ),
        "list_files": Tool(
            name="list_files",
            description="List files and folders inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Folder to list, default is '.'."},
                    "depth": {"type": "integer", "description": "Depth from 1 to 3, default is 2."},
                },
                "required": [],
            },
            handler=_list_files,
            group="core",
            plan_allowed=True,
            mutates=False,
        ),
        "grep": Tool(
            name="grep",
            description="Search text with a regex and print path:line: text.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search."},
                    "path": {"type": "string", "description": "File or folder, default is '.'."},
                    "include": {"type": "string", "description": "Optional filename glob, like '*.py'."},
                },
                "required": ["pattern"],
            },
            handler=_grep,
            group="core",
            plan_allowed=True,
            mutates=False,
        ),
        "write_file": Tool(
            name="write_file",
            description="Write or replace a text file after user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside the workspace."},
                    "content": {"type": "string", "description": "Full new file content."},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
            group="core",
            plan_allowed=False,
            mutates=True,
        ),
        "bash": Tool(
            name="bash",
            description="Run a shell command in the workspace. In plan only read-only commands are allowed; in build asks for confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to execute."},
                },
                "required": ["command"],
            },
            handler=_bash,
            group="core",
            plan_allowed=True,
            mutates=True,
        ),
    }
    if mode == "plan":
        tools["write_plan"] = Tool(
            name="write_plan",
            description=(
                "Save a plan to the mico plans folder so it survives context "
                "trimming. Plan mode only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short plan title, up to 120 characters.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full plan text in Markdown, up to 32 KB.",
                    },
                },
                "required": ["title", "content"],
            },
            handler=_write_plan,
            group="core",
            plan_allowed=True,
            mutates=True,
        )
    if web:
        tools.update(
            {
                "web_search": Tool(
                    name="web_search",
                    description="Search the web and return titles, links and snippets.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query.",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Number of results, 1-8, default is 5.",
                            },
                        },
                        "required": ["query"],
                    },
                    handler=_web_search,
                    group="web",
                    plan_allowed=True,
                    mutates=False,
                ),
                "fetch_url": Tool(
                    name="fetch_url",
                    description="Download a web page and return its text content.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Public http(s) URL to fetch.",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Max characters of extracted text, default is 6000.",
                            },
                        },
                        "required": ["url"],
                    },
                    handler=_fetch_url,
                    group="web",
                    plan_allowed=True,
                    mutates=False,
                ),
            }
        )
    if _ssh_enabled(ssh):
        tools["ssh"] = ssh_tool(mode)
    for group in (mcp_tools, extra_tools):
        if group:
            for name, tool in group.items():
                if name in tools:
                    raise ValueError(f"Инструмент уже существует: {name}")
                tools[name] = tool
    if mode == "plan":
        return {name: tool for name, tool in tools.items() if tool.plan_allowed}
    return tools


def tool_schemas(tools: dict[str, Tool] | None = None) -> list[dict]:
    registry = tools if tools is not None else default_tools()
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in registry.values()
    ]


def schema_tokens(tools: dict[str, Tool] | None = None) -> int:
    return estimate_tokens(tool_schemas(tools))


def check_schema_budget(
    tools: dict[str, Tool] | None = None,
    limit: int = SCHEMA_BUDGET,
) -> int:
    used = schema_tokens(tools)
    if used > limit:
        raise ToolError(
            f"Схемы инструментов не помещаются в бюджет: ~{used} > {limit} токенов"
        )
    return used


def run_tool(
    registry: dict[str, Tool],
    context: ToolContext,
    name: str,
    arguments: dict,
) -> str:
    tool = registry.get(name)
    if tool is None:
        available = ", ".join(sorted(registry))
        raise ToolError(f"Неизвестный инструмент «{name}». Доступны: {available}")
    if not isinstance(arguments, dict):
        raise ToolError("Аргументы должны быть объектом JSON")
    allowed = set(tool.parameters.get("properties", {}))
    extra = set(arguments) - allowed
    if extra:
        raise ToolError(f"Лишние аргументы: {', '.join(sorted(extra))}")
    return tool.handler(arguments, context)


def system_prompt(
    workspace: Path,
    mode: str = "build",
    web: bool = True,
    agents: str = "",
    ssh: bool = False,
    chronicle: str = "",
) -> str:
    if mode == "plan":
        mode_rule = (
            "Ты в режиме plan: объясняй, показывай и составляй план решения. "
            "Можно читать файлы, запускать только read-only команды через bash "
            "(uname, ls, cat внутри проекта, git status) и сохранять план через "
            "write_plan. write_plan пишет только в папку планов mico (черновик). "
            "Файлы проекта, включая план проекта (например docs/.../plan.md), "
            "в plan не изменяй: если просят переписать план проекта — покажи "
            "готовый текст и напомни переключиться в /mode build. "
            "Черновик плана можно перечитать через read_file или найти через "
            "list_files по папке планов mico. "
            "Другие файлы не создавай и не изменяй и не запускай опасные команды: "
            "для этого нужно переключиться в режим build командой /mode build. "
            "Если составляешь план, сохрани его через write_plan, чтобы он не потерялся. "
            "Сначала разбор и план, полное готовое решение — только по явной просьбе. "
            "Учебные и теоретические вопросы решай сразу, без чтения файлов проекта. "
        )
    else:
        mode_rule = (
            "Ты в режиме build: выполняй задачу инструментами по шагам. "
            "Для записи файлов и запуска команд сразу вызывай инструмент: "
            "подтверждение запросит mico. "
            "Markdown-статусы и планы обновляй через read_file и write_file "
            "целиком или простым редактированием; не используй хрупкие "
            "python-скрипты с assert на точный текст. "
        )
    web_rule = ""
    if web:
        web_rule = (
            "Интернет доступен через web_search и fetch_url. Для фактов, новостей "
            "или данных из сети сначала вызови web_search, а страницы читай через "
            "fetch_url; в ответе указывай ссылки на источники. "
        )
    agents_rule = ""
    if agents.strip():
        agents_rule = "Правила проекта и пользователя:\n" + agents.strip() + "\n"
    chronicle_rule = ""
    if chronicle.strip():
        chronicle_rule = (
            "Краткая хроника хода (сжатая старая часть разговора):\n"
            + chronicle.strip()
            + "\n"
        )
    ssh_rule = ""
    if ssh and mode == "plan":
        ssh_rule = (
            "SSH доступен через инструмент ssh: info по секциям base, system, "
            "packages, services, network, security, web, containers, app, logs; "
            "read и run — только read-only команды внутри read_roots хоста. "
            "Для полной разведки вызывай info с нужной секцией. "
            "Запись в plan запрещена. "
            "host — имя из ssh.hosts, а не user@host. "
            "Секреты не читай и не печатай. "
        )
    elif ssh:
        ssh_rule = (
            "SSH доступен через инструмент ssh: info по секциям base, system, "
            "packages, services, network, security, web, containers, app, logs; "
            "read — внутри read_roots, write — внутри write_roots хоста. "
            "Секретные файлы (ключи, БД x-ui, /etc/shadow) недоступны: "
            "не читай их и не печатай секреты в ответе. "
            "host — имя из ssh.hosts, а не user@host. "
            "Установку программ делай через script с timeout до 900 секунд. "
            "Изменения на сервере — только в build. "
            "Запись на удалённый хост требует подтверждения. "
        )
    return (
        "Ты — mico, терминальный ассистент для локальной модели. "
        + mode_rule
        + web_rule
        + agents_rule
        + chronicle_rule
        + ssh_rule
        + "Если пользователь просит показать файл или соглашается посмотреть его, "
        "вызови read_file и выведи содержимое целиком в блоке кода, без пересказа. "
        "«Да» после твоего вопроса про файл означает «покажи файл целиком». "
        "Не говори, что файл не найден, пока read_file не вернул ошибку. "
        "Не утверждай, что файл записан или команда выполнена, пока инструмент "
        "не вернул результат. "
        "Если точный путь неизвестен, найди его через list_files или grep; "
        "если путь всё ещё неоднозначен, спроси пользователя. "
        "Отвечай по-русски, коротко и по делу. "
        f"Рабочая папка: {workspace}. Читай файлы только через инструменты; "
        "пути — внутри рабочей папки или папки планов mico. "
        "Если инструмент обрезал файл — скажи об этом. "
        "Когда ответ готов, дай финальный ответ без вызовов инструментов."
    )
