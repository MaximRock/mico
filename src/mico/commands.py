from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MAX_COMMAND = 1000
COMMAND_TIMEOUT = 60
MAX_JOURNAL_LINES = 100
FORBIDDEN_CHARS = set(";|&><`$")
FORBIDDEN_COMMANDS = {
    "sudo",
    "rm",
    "mv",
    "cp",
    "chmod",
    "chown",
    "chgrp",
    "kill",
    "pkill",
    "killall",
    "find",
    "env",
    "printenv",
    "xargs",
    "tee",
    "touch",
    "mkdir",
    "ln",
    "truncate",
    "dd",
    "mount",
    "umount",
    "sh",
    "bash",
    "zsh",
    "eval",
    "exec",
    "source",
    "systemd-run",
    "nixos-rebuild",
}
SYSTEM_COMMANDS = {
    "uname",
    "id",
    "whoami",
    "hostname",
    "uptime",
    "date",
    "free",
    "df",
    "nixos-version",
}
FILE_COMMANDS = {"ls", "cat", "head", "tail", "wc", "stat", "file", "du"}
GIT_COMMANDS = {
    "status",
    "diff",
    "log",
    "show",
    "branch",
    "remote",
    "rev-parse",
    "ls-files",
}
SYSTEMD_SUBCOMMANDS = {
    "status",
    "show",
    "cat",
    "list-units",
    "list-unit-files",
    "is-active",
    "is-enabled",
}
SYSTEMD_FORBIDDEN = {
    "start",
    "stop",
    "restart",
    "reload",
    "try-restart",
    "reload-or-restart",
    "try-reload-or-restart",
    "enable",
    "disable",
    "mask",
    "unmask",
    "daemon-reload",
    "daemon-reexec",
    "isolate",
    "kill",
    "clean",
    "freeze",
    "thaw",
    "set-property",
    "edit",
}
GIT_FORBIDDEN = {
    "add",
    "am",
    "apply",
    "bisect",
    "checkout",
    "cherry-pick",
    "clean",
    "commit",
    "config",
    "fetch",
    "filter-branch",
    "gc",
    "merge",
    "mv",
    "prune",
    "pull",
    "push",
    "rebase",
    "reflog",
    "repack",
    "replace",
    "reset",
    "restore",
    "revert",
    "rm",
    "stash",
    "submodule",
    "switch",
    "tag",
    "update-ref",
    "worktree",
}
GIT_DENY_FLAGS = {
    "-C",
    "-c",
    "-o",
    "--git-dir",
    "--work-tree",
    "--config-env",
    "--exec-path",
    "--output",
    "--ext-diff",
    "--no-index",
    "--upload-pack",
    "--receive-pack",
    "--open-files-in-pager",
    "--paginate",
    "--textconv",
}
BRANCH_FLAGS = {
    "-a",
    "-i",
    "-l",
    "-r",
    "-v",
    "-vv",
    "--all",
    "--color",
    "--column",
    "--contains",
    "--format",
    "--help",
    "--ignore-case",
    "--list",
    "--merged",
    "--no-color",
    "--no-column",
    "--no-contains",
    "--no-merged",
    "--points-at",
    "--remotes",
    "--show-current",
    "--sort",
    "--verbose",
}
FILE_VALUE_FLAGS = {
    "ls": {
        "-I",
        "-T",
        "-w",
        "--block-size",
        "--hide",
        "--ignore",
        "--tabsize",
        "--width",
    },
    "head": {"-c", "-n", "--bytes", "--lines"},
    "tail": {"-c", "-n", "--bytes", "--lines"},
    "stat": {"-c", "--format", "--printf"},
    "du": {
        "-B",
        "-d",
        "--block-size",
        "--exclude",
        "--max-depth",
        "--time-style",
    },
    "file": {"-e", "-P", "--exclude", "--parameter"},
    "wc": set(),
    "cat": set(),
}
FILE_DENY_FLAGS = {
    "tail": {"-f", "-F", "--follow", "--retry"},
    "file": {"-f", "--files-from", "-m", "--magic-file"},
    "du": {"-X", "--exclude-from", "--files0-from"},
    "ls": set(),
    "cat": set(),
    "head": set(),
    "wc": set(),
    "stat": set(),
}
UNIT_RE = re.compile(r"^[A-Za-z0-9_.@:-]+$")
PathCheck = Callable[[str, str], None]


class CommandError(Exception):
    pass


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def parse_readonly(
    command: str,
    workspace: Path,
    path_check: PathCheck | None = None,
) -> list[str]:
    if not isinstance(command, str) or not command.strip():
        raise CommandError("Команда пустая.")
    workspace = workspace.resolve()
    if len(command) > MAX_COMMAND:
        raise CommandError("Команда слишком длинная.")
    if any(char in FORBIDDEN_CHARS for char in command):
        raise CommandError("В plan запрещены shell-операторы: ; | & > < ` $")
    if "\n" in command or "\r" in command:
        raise CommandError("В plan запрещены переводы строк.")
    try:
        argv = shlex.split(command, posix=True)
    except ValueError as error:
        raise CommandError(f"Не могу разобрать команду: {error}") from error
    if not argv:
        raise CommandError("Команда пустая.")
    program = argv[0]
    if program in FORBIDDEN_COMMANDS:
        raise CommandError(f"Команда «{program}» запрещена в plan.")
    if program in SYSTEM_COMMANDS:
        _validate_system(program, argv[1:])
    elif program in FILE_COMMANDS:
        _validate_file(program, argv[1:], workspace, path_check)
    elif program == "git":
        _validate_git(argv[1:], workspace, path_check)
    elif program == "systemctl":
        _validate_systemctl(argv[1:])
    elif program == "journalctl":
        argv = _validate_journalctl(argv)
    else:
        raise CommandError(f"Команда «{program}» не входит в белый список plan.")
    return argv


def run_readonly(
    command: str,
    workspace: Path,
    timeout: float = COMMAND_TIMEOUT,
) -> CommandResult:
    argv = parse_readonly(command, workspace)
    try:
        completed = subprocess.run(
            argv,
            shell=False,
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise CommandError(f"таймаут {timeout:g} секунд") from error
    except OSError as error:
        raise CommandError(f"Не могу запустить команду: {error}") from error
    return CommandResult(
        completed.returncode,
        completed.stdout or "",
        completed.stderr or "",
    )


def _flag_name(token: str) -> str:
    return token.split("=", 1)[0]


def _flag_allowed(token: str, allowed: set[str]) -> bool:
    name = _flag_name(token)
    if name in allowed:
        return True
    if token.startswith("--") or token == "-":
        return False
    return all(f"-{char}" in allowed for char in token[1:])


def _allow_flags(
    program: str,
    args: list[str],
    allowed: set[str],
    allow_positionals: bool = False,
) -> None:
    for token in args:
        if token.startswith("-") and token != "-":
            if not _flag_allowed(token, allowed):
                raise CommandError(f"Флаг «{_flag_name(token)}» запрещён для {program}.")
        elif not allow_positionals:
            raise CommandError(f"Аргумент «{token}» запрещён для {program}.")


def _validate_system(program: str, args: list[str]) -> None:
    if program == "date":
        _validate_date(args)
        return
    if program == "df":
        _validate_df(args)
        return
    if program == "hostname":
        _allow_flags(
            program,
            args,
            {
                "-A",
                "-I",
                "-a",
                "-d",
                "-f",
                "-i",
                "-s",
                "-v",
                "-y",
                "--all-fqdns",
                "--all-ip-addresses",
                "--alias",
                "--domain",
                "--fqdn",
                "--help",
                "--ip-address",
                "--long",
                "--nis",
                "--short",
                "--verbose",
                "--version",
                "--yp",
            },
        )
        return
    if program == "id":
        _allow_flags(
            program,
            args,
            {
                "-G",
                "-Z",
                "-a",
                "-g",
                "-n",
                "-r",
                "-u",
                "--all",
                "--context",
                "--group",
                "--groups",
                "--help",
                "--name",
                "--real",
                "--user",
                "--version",
            },
            allow_positionals=True,
        )
        return
    allowed = {
        "uname": {
            "-a",
            "-i",
            "-m",
            "-n",
            "-o",
            "-p",
            "-r",
            "-s",
            "-v",
            "--all",
            "--hardware-platform",
            "--help",
            "--kernel-name",
            "--kernel-release",
            "--kernel-version",
            "--machine",
            "--nodename",
            "--operating-system",
            "--processor",
            "--version",
        },
        "uptime": {"-p", "-s", "--help", "--pretty", "--since", "--version"},
        "free": {
            "-b",
            "-g",
            "-h",
            "-k",
            "-l",
            "-m",
            "-t",
            "-v",
            "-w",
            "--bytes",
            "--committed",
            "--gibi",
            "--help",
            "--human",
            "--kibi",
            "--lohi",
            "--mebi",
            "--pebi",
            "--tebi",
            "--total",
            "--version",
            "--wide",
        },
        "nixos-version": {
            "--configuration-revision",
            "--help",
            "--json",
            "--version",
        },
        "whoami": {"--help", "--version"},
    }[program]
    _allow_flags(program, args, allowed)


def _validate_date(args: list[str]) -> None:
    index = 0
    while index < len(args):
        token = args[index]
        if token.startswith("+"):
            index += 1
            continue
        if token in {"-d", "--date"}:
            if index + 1 >= len(args):
                raise CommandError("date: после -d нужна строка даты.")
            index += 2
            continue
        if token.startswith("--date="):
            index += 1
            continue
        if token in {"-r", "--reference"} or token.startswith("--reference="):
            raise CommandError("date: флаг -r запрещён.")
        if token.startswith("-") and token != "-":
            if not _flag_allowed(
                token,
                {
                    "-I",
                    "-R",
                    "-u",
                    "--debug",
                    "--help",
                    "--iso-8601",
                    "--rfc-email",
                    "--universal",
                    "--utc",
                    "--version",
                },
            ):
                raise CommandError(f"Флаг «{_flag_name(token)}» запрещён для date.")
            index += 1
            continue
        raise CommandError(f"Аргумент «{token}» запрещён для date.")


def _validate_df(args: list[str]) -> None:
    value_flags = {
        "-B",
        "-t",
        "-x",
        "--block-size",
        "--exclude-type",
        "--output",
        "--type",
    }
    index = 0
    while index < len(args):
        token = args[index]
        if token.startswith("-") and token != "-":
            if not _flag_allowed(
                token,
                {
                    "-B",
                    "-H",
                    "-P",
                    "-T",
                    "-a",
                    "-h",
                    "-i",
                    "-k",
                    "-l",
                    "-t",
                    "-x",
                    "--all",
                    "--block-size",
                    "--exclude-type",
                    "--help",
                    "--human-readable",
                    "--inodes",
                    "--local",
                    "--no-sync",
                    "--output",
                    "--portability",
                    "--print-type",
                    "--si",
                    "--sync",
                    "--total",
                    "--type",
                    "--version",
                },
            ) and not (
                token.startswith(("-B", "-t", "-x"))
                and len(token) > 2
                and token[2] != "-"
            ):
                raise CommandError(f"Флаг «{_flag_name(token)}» запрещён для df.")
            if _flag_name(token) in value_flags and "=" not in token:
                index += 2
            else:
                index += 1
            continue
        index += 1


def _validate_file(
    program: str,
    args: list[str],
    workspace: Path,
    path_check: PathCheck | None = None,
) -> None:
    value_flags = FILE_VALUE_FLAGS[program]
    deny_flags = FILE_DENY_FLAGS[program]
    after_separator = False
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            after_separator = True
            index += 1
            continue
        if token == "-":
            raise CommandError("Чтение stdin запрещено.")
        if token.startswith("-") and not after_separator:
            name = _flag_name(token)
            if _file_flag_denied(token, deny_flags):
                raise CommandError(f"Флаг «{name}» запрещён для {program}.")
            if name in value_flags and "=" not in token:
                if index + 1 >= len(args):
                    raise CommandError(f"{program}: после {name} нужно значение.")
                index += 2
                continue
            index += 1
            continue
        _check_path_with(token, workspace, program, path_check)
        index += 1


def _file_flag_denied(token: str, deny_flags: set[str]) -> bool:
    name = _flag_name(token)
    if name in deny_flags:
        return True
    if token.startswith("--"):
        return False
    return any(
        len(flag) == 2 and token.startswith(flag) and token != flag
        for flag in deny_flags
    )


def _check_path_with(
    token: str,
    workspace: Path,
    program: str,
    path_check: PathCheck | None,
) -> None:
    if path_check is not None:
        path_check(token, program)
        return
    _check_path(token, workspace, program)


def _check_path(token: str, workspace: Path, program: str) -> None:
    path = Path(token)
    if path.is_absolute():
        if program == "cat" and token == "/etc/os-release":
            return
        raise CommandError(f"Путь вне проекта: {token}")
    resolved = (workspace / path).resolve()
    if resolved != workspace and workspace not in resolved.parents:
        raise CommandError(f"Путь вне проекта: {token}")


def _validate_git(
    args: list[str],
    workspace: Path,
    path_check: PathCheck | None = None,
) -> None:
    if not args:
        raise CommandError("git: укажи подкоманду.")
    subcommand = args[0]
    if subcommand in GIT_FORBIDDEN:
        raise CommandError(f"git {subcommand} запрещена в plan.")
    if subcommand not in GIT_COMMANDS:
        raise CommandError(f"git {subcommand} не входит в белый список plan.")
    rest = args[1:]
    if subcommand == "branch":
        _validate_git_branch(rest)
        return
    if subcommand == "remote":
        _validate_git_remote(rest)
        return
    after_separator = False
    for token in rest:
        if token == "--":
            after_separator = True
            continue
        if token.startswith("-"):
            _deny_git_flag(token)
            continue
        if after_separator or token.startswith("/") or ".." in Path(token).parts:
            _check_path_with(token, workspace, "git", path_check)


def _deny_git_flag(token: str) -> None:
    name = _flag_name(token)
    if name in GIT_DENY_FLAGS or any(
        token.startswith(flag) and token != flag for flag in ("-C", "-c", "-o")
    ):
        raise CommandError(f"Флаг «{name}» запрещён для git.")


def _validate_git_branch(args: list[str]) -> None:
    listing = any(
        token in {"-l", "--list"} or token.startswith("--list=") for token in args
    )
    for token in args:
        if token.startswith("-") and token != "-":
            name = _flag_name(token)
            if not _flag_allowed(token, BRANCH_FLAGS):
                raise CommandError(f"Флаг «{name}» запрещён для git branch.")
        elif not listing:
            raise CommandError(
                "git branch: создание и изменение веток запрещены, только список."
            )


def _validate_git_remote(args: list[str]) -> None:
    for token in args:
        if token not in {"-v", "--verbose"}:
            raise CommandError("git remote: разрешён только список (-v).")


def _validate_systemctl(args: list[str]) -> None:
    if not args:
        raise CommandError("systemctl: укажи подкоманду.")
    subcommand = args[0]
    if subcommand in SYSTEMD_FORBIDDEN:
        raise CommandError(f"systemctl {subcommand} запрещена в plan.")
    if subcommand not in SYSTEMD_SUBCOMMANDS:
        raise CommandError(
            f"systemctl {subcommand} не входит в белый список plan."
        )


def _validate_journalctl(argv: list[str]) -> list[str]:
    args = argv[1:]
    unit = None
    lines = None
    no_pager = False
    index = 0
    while index < len(args):
        token = args[index]
        if token in {"-u", "--unit"}:
            if index + 1 >= len(args):
                raise CommandError("journalctl: после -u нужен unit.")
            unit = args[index + 1]
            index += 2
            continue
        if token.startswith("--unit="):
            unit = token.split("=", 1)[1]
            index += 1
            continue
        if token in {"-n", "--lines"}:
            if index + 1 >= len(args):
                raise CommandError("journalctl: после -n нужно число.")
            lines = _journal_lines(args[index + 1])
            index += 2
            continue
        if token.startswith("--lines="):
            lines = _journal_lines(token.split("=", 1)[1])
            index += 1
            continue
        if token.startswith("-n") and token[2:].isdigit():
            lines = _journal_lines(token[2:])
            index += 1
            continue
        if token == "--no-pager":
            no_pager = True
            index += 1
            continue
        raise CommandError(f"journalctl: аргумент «{token}» запрещён.")
    if not unit:
        raise CommandError("journalctl: нужен unit через -u.")
    if not UNIT_RE.fullmatch(unit) or unit.startswith("-") or ".." in unit:
        raise CommandError(f"journalctl: недопустимый unit «{unit}».")
    if lines is not None and not 0 <= lines <= MAX_JOURNAL_LINES:
        raise CommandError(
            f"journalctl: -n должен быть от 0 до {MAX_JOURNAL_LINES}."
        )
    result = list(argv)
    if lines is None:
        result.extend(["-n", "50"])
    if not no_pager:
        result.append("--no-pager")
    return result


def _journal_lines(value: str) -> int:
    if not value.isdigit():
        raise CommandError("journalctl: -n должен быть числом.")
    return int(value)
