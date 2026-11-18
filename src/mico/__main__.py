from __future__ import annotations

import argparse
import atexit
import sys
import termios
from pathlib import Path
from typing import Callable

from . import __version__
from .agent import AgentError, AgentResult, run_agent
from .config import Config, ConfigError, Profile, load_config, select_profile
from .context import estimate_messages
from .llm import LLMError
from .session import (
    Session,
    SessionError,
    append_message,
    check_workspace,
    create_session,
    list_sessions,
    load_session,
)
from .tools import Tool, ToolContext, default_tools, run_tool, system_prompt, tool_schemas


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mico",
        description="Терминальный кодинг-агент для малых локальных моделей.",
    )
    parser.add_argument("-p", "--prompt", help="выполнить один запрос и выйти")
    parser.add_argument("--profile", help="имя профиля модели")
    parser.add_argument("--config", help="путь к JSON-конфигу")
    parser.add_argument("--cwd", default=".", help="рабочая папка проекта")
    parser.add_argument(
        "--base-url",
        help="адрес llama-server, например http://127.0.0.1:8080/v1",
    )
    parser.add_argument("--model", help="имя модели или auto")
    parser.add_argument(
        "-y", "--yes", action="store_true", help="подтверждать запись и bash без запроса"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="показывать настройки и токены"
    )
    parser.add_argument("--version", action="version", version=f"mico {__version__}")
    return parser


def _print_answer(message: dict, usage: dict, verbose: bool) -> None:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        print(content.strip())
    elif message.get("tool_calls"):
        print("[модель попросила инструмент, но не дала финального ответа]")
    else:
        print("[пустой ответ]")
    if verbose and usage:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if prompt_tokens is not None or completion_tokens is not None:
            print(
                f"[токены: вход {prompt_tokens or 0}, ответ {completion_tokens or 0}]",
                file=sys.stderr,
            )


def _print_stats(steps: int, tool_calls: int, reason: str) -> None:
    print(
        f"[шаги: {steps}, вызовы инструментов: {tool_calls}, причина: {reason}]",
        file=sys.stderr,
    )


def _confirm_interactive(prompt: str) -> bool:
    print(prompt, file=sys.stderr)
    try:
        answer = input("Подтвердить? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes", "д", "да"}


def _confirm_fixed(allowed: bool) -> Callable[[str], bool]:
    def confirm(prompt: str) -> bool:
        print(prompt, file=sys.stderr)
        return allowed

    return confirm


def _enable_utf8_input() -> list | None:
    try:
        if not sys.stdin.isatty():
            return None
        fd = sys.stdin.fileno()
        attrs = termios.tcgetattr(fd)
        flag = getattr(termios, "IUTF8", 0)
        if not flag or attrs[0] & flag:
            return None
        updated = list(attrs)
        updated[0] |= flag
        termios.tcsetattr(fd, termios.TCSANOW, updated)
        return attrs
    except (AttributeError, OSError, ValueError, termios.error):
        return None


def _restore_terminal(attrs: list | None) -> None:
    if attrs is None:
        return
    try:
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, attrs)
    except (AttributeError, OSError, ValueError, termios.error):
        pass


def _read_line(prompt: str) -> str | None:
    try:
        return input(prompt)
    except UnicodeDecodeError:
        print("Ошибка кодировки ввода. Попробуй ещё раз.", file=sys.stderr)
        return None


def _new_messages(workspace: Path) -> list[dict]:
    return [{"role": "system", "content": system_prompt(workspace)}]


def _ask(
    profile: Profile,
    messages: list[dict],
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
) -> AgentResult:
    def on_event(event: str) -> None:
        print(f"[инструмент: {event}]", file=sys.stderr)

    return run_agent(
        profile,
        messages,
        schemas,
        lambda name, arguments: run_tool(registry, context, name, arguments),
        on_event=on_event,
    )


def _run_once(
    profile: Profile,
    prompt: str,
    verbose: bool,
    workspace: Path,
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
) -> int:
    messages = _new_messages(workspace)
    messages.append({"role": "user", "content": prompt})
    try:
        result = _ask(profile, messages, schemas, context, registry)
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130
    except (AgentError, LLMError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    _print_answer({"content": result.answer}, result.usage, verbose)
    if verbose:
        _print_stats(result.steps, result.tool_calls, result.reason)
    return 0


def _persist(session: Session | None, messages: list[dict], start: int) -> None:
    if session is None:
        return
    for message in messages[start:]:
        try:
            append_message(session, message)
        except SessionError as error:
            print(f"Внимание: {error}", file=sys.stderr)


def _tokens(messages: list[dict], usage: dict, profile: Profile) -> None:
    print(
        f"оценка истории: ~{estimate_messages(messages)} токенов, "
        f"бюджет: {profile.input_budget}"
    )
    if usage:
        print(
            f"последний ответ: вход {usage.get('prompt_tokens', 0)}, "
            f"выход {usage.get('completion_tokens', 0)}"
        )


def _resume(
    config: Config,
    workspace: Path,
    messages: list[dict],
    argument: str,
) -> Session | None:
    sessions = [
        session
        for session in list_sessions(config.session_dir)
        if session.workspace == str(workspace)
    ]
    if not argument:
        if not sessions:
            print("Сессий для этой папки нет.")
            return None
        print("Сессии для текущей папки:")
        for number, session in enumerate(sessions, 1):
            print(
                f"  {number}. {session.id} — {session.created_at} "
                f"({session.profile}/{session.model})"
            )
        print("Загрузить: /resume <номер>")
        return None

    chosen = None
    if argument.isdigit():
        number = int(argument)
        if 1 <= number <= len(sessions):
            chosen = sessions[number - 1]
    if chosen is None:
        for session in list_sessions(config.session_dir):
            if session.id == argument or session.id.startswith(argument):
                chosen = session
                break
    if chosen is None:
        print("Сессия не найдена.")
        return None
    try:
        check_workspace(chosen, workspace)
        loaded = load_session(chosen.path)
    except SessionError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return None
    messages[:] = loaded.messages
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": system_prompt(workspace)})
    print(f"Загружена сессия {loaded.id}: {len(loaded.messages)} сообщений")
    return loaded


def _ensure_session(
    session: Session | None,
    config: Config,
    workspace: Path,
    profile: Profile,
    verbose: bool,
) -> Session | None:
    if session is not None:
        return session
    try:
        created = create_session(config.session_dir, workspace, profile)
    except SessionError as error:
        print(f"Внимание: сессии недоступны: {error}", file=sys.stderr)
        return None
    if verbose:
        print(f"сессия: {created.id}", file=sys.stderr)
    return created


def _run_repl(
    profile: Profile,
    config: Config,
    workspace: Path,
    verbose: bool,
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
) -> int:
    terminal = _enable_utf8_input()
    if terminal is not None:
        atexit.register(_restore_terminal, terminal)
    messages: list[dict] = _new_messages(workspace)
    session: Session | None = None
    last_usage: dict = {}

    while True:
        try:
            text = _read_line("mico> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text is None:
            continue
        text = text.strip()
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            return 0
        if text == "/help":
            print("Команды: /exit, /quit, /help, /new, /resume [номер], /tokens")
            continue
        if text == "/new":
            messages[:] = _new_messages(workspace)
            try:
                session = create_session(config.session_dir, workspace, profile)
                print(f"Новая сессия: {session.id}")
            except SessionError as error:
                print(f"Ошибка: {error}", file=sys.stderr)
                session = None
            continue
        if text == "/resume" or text.startswith("/resume "):
            argument = text[len("/resume") :].strip()
            loaded = _resume(config, workspace, messages, argument)
            if loaded is not None:
                session = loaded
            continue
        if text == "/tokens":
            _tokens(messages, last_usage, profile)
            continue

        session = _ensure_session(session, config, workspace, profile, verbose)
        start = len(messages)
        messages.append({"role": "user", "content": text})
        result = None
        try:
            result = _ask(profile, messages, schemas, context, registry)
        except KeyboardInterrupt:
            print("\nПрервано.", file=sys.stderr)
        except (AgentError, LLMError) as error:
            print(f"Ошибка: {error}", file=sys.stderr)
        finally:
            _persist(session, messages, start)
        if result is None:
            continue
        last_usage = result.usage
        _print_answer({"content": result.answer}, result.usage, verbose)
        if verbose:
            _print_stats(result.steps, result.tool_calls, result.reason)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(Path(args.config) if args.config else None)
        profile = select_profile(
            config,
            name=args.profile,
            base_url=args.base_url,
            model=args.model,
        )
    except ConfigError as error:
        print(f"Ошибка конфига: {error}", file=sys.stderr)
        return 2
    workspace = Path(args.cwd).expanduser().resolve()
    if not workspace.is_dir():
        print(f"Ошибка: папка не найдена: {workspace}", file=sys.stderr)
        return 2
    if args.verbose:
        print(f"профиль: {profile.name}", file=sys.stderr)
        print(f"сервер:  {profile.base_url}", file=sys.stderr)
        print(f"модель:  {profile.model}", file=sys.stderr)
        print(
            f"контекст: {profile.context}, бюджет входа: {profile.input_budget}",
            file=sys.stderr,
        )
        print(f"папка:   {workspace}", file=sys.stderr)
        print(f"конфиг:  {config.source or 'встроенный'}", file=sys.stderr)
    registry = default_tools()
    schemas = tool_schemas(registry)
    if args.prompt is not None:
        confirm = _confirm_fixed(args.yes)
    else:
        confirm = _confirm_interactive
    tool_context = ToolContext(workspace=workspace, confirm=confirm)
    if args.prompt is not None:
        return _run_once(
            profile, args.prompt, args.verbose, workspace, schemas, tool_context, registry
        )
    return _run_repl(
        profile, config, workspace, args.verbose, schemas, tool_context, registry
    )


if __name__ == "__main__":
    raise SystemExit(main())
