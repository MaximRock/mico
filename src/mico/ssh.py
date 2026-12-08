from __future__ import annotations

import difflib
import math
import posixpath
import secrets
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .commands import CommandError, parse_readonly
from .config import SSHHost, SSHSettings
from .context import truncate_output

SSH_OUTPUT_LIMIT = 12000
SSH_MAX_COMMAND = 4000
INFO_SCRIPT = (
    "printf '=== hostname ===\\n'; hostname; "
    "printf '\\n=== uname ===\\n'; uname -a; "
    "printf '\\n=== os-release ===\\n'; cat /etc/os-release 2>&1; "
    "printf '\\n=== uptime ===\\n'; uptime; "
    "printf '\\n=== memory ===\\n'; free -h 2>&1; "
    "printf '\\n=== disks ===\\n'; df -h 2>&1; "
    "printf '\\n=== failed units ===\\n'; systemctl --failed --no-pager 2>&1; "
    "printf '\\n=== nixos-version ===\\n'; nixos-version 2>&1 || true; "
    "printf '\\n=== generations ===\\n'; "
    "nix-env -p /nix/var/nix/profiles/system --list-generations 2>&1 || true; "
    "printf '\\n=== ports ===\\n'; ss -tulpn 2>&1 || true"
)


class SSHError(Exception):
    pass


@dataclass(frozen=True)
class SSHResult:
    returncode: int
    stdout: str
    stderr: str


def get_host(settings: SSHSettings, name: object) -> tuple[str, SSHHost]:
    if not isinstance(name, str) or not name.strip():
        raise SSHError("host должен быть непустой строкой")
    clean = name.strip()
    host = settings.hosts.get(clean)
    if host is None:
        available = ", ".join(sorted(settings.hosts)) or "нет"
        raise SSHError(f"неизвестный хост «{clean}». Доступны: {available}")
    if host.target.startswith("-") or any(char.isspace() for char in host.target):
        raise SSHError(f"недопустимый target хоста «{clean}»")
    return clean, host


def _connect_seconds(value: float) -> int:
    try:
        seconds = int(math.ceil(float(value)))
    except (TypeError, ValueError) as error:
        raise SSHError("connect_timeout должен быть числом") from error
    return max(1, seconds)


def build_argv(
    settings: SSHSettings,
    host_name: object,
    remote_command: str,
) -> list[str]:
    clean, host = get_host(settings, host_name)
    if not isinstance(remote_command, str) or not remote_command.strip():
        raise SSHError("удалённая команда пустая")
    argv = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"ConnectTimeout={_connect_seconds(settings.connect_timeout)}",
        "-p",
        str(host.port),
    ]
    if host.identity:
        argv.extend(["-i", str(Path(host.identity).expanduser())])
    argv.extend([host.target, remote_command])
    return argv


def run_ssh(
    settings: SSHSettings,
    host_name: object,
    remote_command: str,
    timeout: float | None = None,
    input_text: str | None = None,
) -> SSHResult:
    argv = build_argv(settings, host_name, remote_command)
    wait = settings.command_timeout if timeout is None else timeout
    if wait <= 0:
        raise SSHError("command_timeout должен быть больше нуля")
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": wait,
    }
    if input_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = input_text
    try:
        completed = subprocess.run(argv, **kwargs)
    except subprocess.TimeoutExpired as error:
        raise SSHError(f"таймаут {wait:g} секунд") from error
    except OSError as error:
        raise SSHError(f"Не могу запустить ssh: {error}") from error
    return SSHResult(
        completed.returncode,
        completed.stdout or "",
        completed.stderr or "",
    )


def validate_path(path: object, roots: tuple[str, ...], label: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise SSHError("path должен быть непустой строкой")
    clean = path.strip()
    if not clean.startswith("/"):
        raise SSHError(f"путь должен быть абсолютным: {clean}")
    if any(char in clean for char in "\x00\r\n"):
        raise SSHError("путь содержит недопустимые символы")
    normalized = posixpath.normpath(clean)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if not normalized.startswith("/"):
        raise SSHError(f"недопустимый путь: {clean}")
    if not roots:
        raise SSHError(f"для хоста «{label}» не заданы roots")
    for root in roots:
        normalized_root = posixpath.normpath(root)
        if not normalized_root.startswith("/"):
            continue
        if normalized_root == "/":
            return normalized
        if normalized == normalized_root or normalized.startswith(
            normalized_root.rstrip("/") + "/"
        ):
            return normalized
    raise SSHError(f"путь вне roots хоста «{label}»: {clean}")


def parse_remote_readonly(
    command: str,
    host: SSHHost,
    label: str,
) -> list[str]:
    def check(token: str, _program: str) -> None:
        validate_path(token, host.roots, label)

    try:
        return parse_readonly(command, Path("/"), path_check=check)
    except CommandError as error:
        raise SSHError(str(error)) from error


def _read_command(path: str, missing_ok: bool = False) -> str:
    if not missing_ok:
        return f"cat -- {shlex.quote(path)}"
    script = 'if [ -e "$1" ]; then cat -- "$1"; else exit 44; fi'
    return shlex.join(["sh", "-c", script, "sh", path])


def read_remote(
    settings: SSHSettings,
    host_name: object,
    path: str,
    timeout: float | None = None,
    missing_ok: bool = False,
) -> str:
    clean, host = get_host(settings, host_name)
    target = validate_path(path, host.roots, clean)
    result = run_ssh(
        settings,
        clean,
        _read_command(target, missing_ok),
        timeout=timeout,
    )
    if result.returncode == 0:
        return result.stdout
    if missing_ok and result.returncode == 44:
        return ""
    detail = result.stderr.strip() or f"код {result.returncode}"
    raise SSHError(f"не могу прочитать {target}: {detail}")


def collect_info(
    settings: SSHSettings,
    host_name: object,
    timeout: float | None = None,
) -> SSHResult:
    return run_ssh(settings, host_name, INFO_SCRIPT, timeout=timeout)


def run_remote(
    settings: SSHSettings,
    host_name: object,
    command: str,
    mode: str,
    timeout: float | None = None,
) -> SSHResult:
    if not isinstance(command, str) or not command.strip():
        raise SSHError("command должен быть непустой строкой")
    if "\x00" in command:
        raise SSHError("команда содержит недопустимый символ")
    if len(command) > SSH_MAX_COMMAND:
        raise SSHError(f"команда слишком длинная (лимит {SSH_MAX_COMMAND})")
    clean, host = get_host(settings, host_name)
    if mode == "plan":
        argv = parse_remote_readonly(command, host, clean)
        remote_command = shlex.join(argv)
    else:
        remote_command = command.strip()
    return run_ssh(settings, clean, remote_command, timeout=timeout)


def make_diff(path: str, old: str, new: str) -> str:
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=path,
            tofile=path,
        )
    )
    return diff or "(без изменений)"


def write_remote(
    settings: SSHSettings,
    host_name: object,
    path: str,
    content: str,
    confirm,
    timeout: float | None = None,
) -> str:
    clean, host = get_host(settings, host_name)
    if not isinstance(content, str):
        raise SSHError("content должен быть строкой")
    target = validate_path(path, host.roots, clean)
    parent = posixpath.dirname(target) or "/"
    validate_path(parent, host.roots, clean)
    old = read_remote(settings, clean, target, timeout=timeout, missing_ok=True)
    if old == content:
        return f"Без изменений: {clean}:{target}"
    diff = make_diff(target, old, content)
    prompt = f"Записать на {clean}:{target}?\n{diff}\n"
    if not callable(confirm) or not confirm(prompt):
        raise SSHError("отказ пользователя: запись отменена")
    temporary = posixpath.join(
        parent,
        f".mico-{secrets.token_hex(6)}.tmp",
    )
    script = 'umask 077; cat > "$1" && mv "$1" "$2"'
    remote_command = shlex.join(["sh", "-c", script, "sh", temporary, target])
    result = run_ssh(
        settings,
        clean,
        remote_command,
        timeout=timeout,
        input_text=content,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"код {result.returncode}"
        raise SSHError(f"не могу записать {target}: {detail}")
    lines = len(content.splitlines())
    size = len(content.encode("utf-8"))
    return f"Записано на {clean}:{target} ({lines} строк, {size} байт)\n{diff}"


def format_result(result: SSHResult, limit: int = SSH_OUTPUT_LIMIT) -> str:
    output = (result.stdout or "") + (result.stderr or "")
    body = truncate_output(output, limit) or "(пусто)"
    return f"код: {result.returncode}\n{body}"
