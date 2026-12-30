from __future__ import annotations

import argparse
import atexit
import codecs
import datetime
import os
import sys
import termios
import tty
from dataclasses import replace
from pathlib import Path
from typing import Callable

from . import __version__
from .agent import AgentError, AgentResult, run_agent
from .agents import load_agents
from .chronicle import compact_history, should_compact
from .config import (
    MODES,
    Config,
    ConfigError,
    Profile,
    load_config,
    select_agents,
    select_mcp,
    select_mode,
    select_profile,
    select_ssh,
    select_theme,
    select_web,
    state_dir,
)
from .context import estimate_messages, estimate_tokens
from .llm import LLMError, resolve_model
from .mcp import MCPManager
from .memory import (
    latest_plan_path,
    memory_note,
    plan_note,
    recent_paths,
    retrieval_note,
)
from .session import (
    Session,
    SessionError,
    append_chronicle,
    append_llm_call,
    append_message,
    check_workspace,
    clear_session_name,
    create_session,
    delete_session,
    list_sessions,
    load_session,
    rename_session,
    restore_messages,
    utc_now,
    validate_name,
)
from .tools import (
    SCHEMA_BUDGET,
    Approvals,
    Tool,
    ToolContext,
    ToolError,
    check_schema_budget,
    default_tools,
    run_tool,
    schema_tokens,
    system_prompt,
    tool_schemas,
)
from .ui import COLOR_MODES, UI, make_ui


def _selected_width(value: str | None) -> int | None:
    raw = value or os.environ.get("MICO_WIDTH")
    if not raw:
        return None
    try:
        width = int(raw)
    except ValueError as error:
        raise ConfigError(f"Некорректная ширина: {raw}") from error
    if width <= 0:
        raise ConfigError(f"Ширина должна быть больше нуля: {raw}")
    return width


def _model_name_for_header(profile: Profile) -> str:
    try:
        return resolve_model(profile)
    except LLMError:
        return profile.name if profile.model == "auto" else profile.model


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
        help="адрес сервера (llama-server, Strata), например http://127.0.0.1:8080/v1",
    )
    parser.add_argument("--model", help="имя модели или auto")
    parser.add_argument("--theme", help="цветовая тема: terminal или line")
    parser.add_argument(
        "--mode",
        choices=MODES,
        help="режим: plan — объяснения и план, build — выполнение",
    )
    parser.add_argument(
        "--web",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="включить интернет-поиск (--web / --no-web)",
    )
    parser.add_argument(
        "--agents",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="читать mico-agents.md (--agents / --no-agents)",
    )
    parser.add_argument(
        "--ssh",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="включить SSH-инструмент (--ssh / --no-ssh)",
    )
    parser.add_argument(
        "--mcp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="включить MCP-инструменты (--mcp / --no-mcp)",
    )
    parser.add_argument(
        "--force-mcp",
        action="store_true",
        help="оставить MCP, даже если схемы занимают больше 25%% бюджета",
    )
    parser.add_argument(
        "--color",
        choices=COLOR_MODES,
        default="auto",
        help="цвет: auto, always или never",
    )
    parser.add_argument("--width", help="ширина рамки, например 100")
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="не показывать время сообщений",
    )
    parser.add_argument(
        "-y", "--yes", action="store_true", help="подтверждать запись и bash без запроса"
    )
    parser.add_argument(
        "--yes-remote",
        action="store_true",
        help="подтверждать MCP без запроса (SSH всегда спрашивает y/N)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="показывать настройки и токены"
    )
    parser.add_argument("--version", action="version", version=f"mico {__version__}")
    return parser


def _tokens_per_second(usage: dict) -> float | None:
    completion_tokens = usage.get("completion_tokens")
    predicted_ms = usage.get("predicted_ms")
    if (
        isinstance(completion_tokens, (int, float))
        and not isinstance(completion_tokens, bool)
        and completion_tokens > 0
        and isinstance(predicted_ms, (int, float))
        and not isinstance(predicted_ms, bool)
        and predicted_ms > 0
    ):
        return completion_tokens / (predicted_ms / 1000)
    return None


def _print_answer(
    message: dict,
    usage: dict,
    verbose: bool,
    ui: UI,
    timestamp: str | None = None,
) -> None:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        ui.assistant(content.strip(), timestamp)
        if message.get("truncated"):
            ui.info("Внимание: ответ обрезан лимитом max_tokens.")
    elif message.get("tool_calls"):
        ui.assistant(
            "[модель попросила инструмент, но не дала финального ответа]", timestamp
        )
    else:
        ui.assistant("[пустой ответ]", timestamp)
    if verbose and usage:
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if prompt_tokens is not None or completion_tokens is not None:
            line = (
                f"[токены: вход {prompt_tokens or 0}, "
                f"ответ {completion_tokens or 0}"
            )
            speed = _tokens_per_second(usage)
            if speed is not None:
                line += f", скорость {speed:.1f} ток/с"
            ui.info(line + "]")


def _print_stats(steps: int, tool_calls: int, reason: str, ui: UI) -> None:
    ui.stats(steps, tool_calls, reason)


def _confirm_interactive(prompt: str, ui: UI) -> bool:
    print(prompt, file=sys.stderr)
    try:
        answer = input(ui.question("Подтвердить? [y/N] ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes", "д", "да"}


def _confirm_fixed(allowed: bool, ui: UI) -> Callable[[str], bool]:
    def confirm(prompt: str) -> bool:
        ui.info(prompt)
        return allowed

    return confirm


def _approve(approvals: Approvals, ui: UI, prompt: str) -> bool:
    if approvals.auto or approvals.turn_approved:
        return True
    if not _confirm_interactive(prompt, ui):
        return False
    approvals.turn_approved = True
    return True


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


def _read_escape(fd: int) -> str:
    sequence = os.read(fd, 1).decode("utf-8", "ignore")
    while sequence and sequence[-1] not in "ABCDEFGH~":
        chunk = os.read(fd, 1)
        if not chunk:
            break
        sequence += chunk.decode("utf-8", "ignore")
    return sequence


def _normalize_paste(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    return "".join(char for char in text if char == "\n" or char.isprintable())


def _read_paste(fd: int, decoder: codecs.IncrementalDecoder) -> str:
    marker = "\x1b[201~"
    parts: list[str] = []
    tail = ""
    while True:
        raw = os.read(fd, 1)
        if not raw:
            break
        char = decoder.decode(raw)
        if not char:
            continue
        parts.append(char)
        tail = (tail + char)[-len(marker) :]
        if tail == marker:
            del parts[-len(marker) :]
            break
    return _normalize_paste("".join(parts))


def _read_line_interactive(
    ui: UI, line_style: bool = False, mode: str | None = None
) -> str:
    stream = ui.stream
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    decoder = codecs.getincrementaldecoder("utf-8")()
    text = ""
    position = 0
    if line_style:
        make_block = lambda text: ui.line_prompt_block(text, mode)
        get_cursor = lambda text, position: ui.line_prompt_cursor(text, position, mode)
    else:
        make_block = lambda text: ui.input_block(text, mode)
        get_cursor = lambda text, position: ui.input_cursor(text, position, mode)
    block = make_block(text)
    previous = 0
    previous_row = 0
    row, column = get_cursor(text, position)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        stream.write("\x1b[?2004h")
        print(file=stream)
        stream.write(ui.render_input(block, row, column, previous, previous_row))
        stream.flush()
        previous = len(block)
        previous_row = row
        while True:
            raw = os.read(fd, 1)
            if not raw:
                raise EOFError
            try:
                char = decoder.decode(raw)
            except UnicodeDecodeError:
                continue
            if not char:
                continue
            if char in "\r\n":
                break
            if char == "\x03":
                raise KeyboardInterrupt
            if char == "\x04":
                if not text:
                    raise EOFError
                continue
            if char in ("\x7f", "\b"):
                if position > 0:
                    position -= 1
                    text = text[:position] + text[position + 1 :]
            elif char == "\x01":
                position = 0
            elif char == "\x05":
                position = len(text)
            elif char == "\x1b":
                sequence = _read_escape(fd)
                if sequence == "[200~":
                    pasted = _read_paste(fd, decoder)
                    text = text[:position] + pasted + text[position:]
                    position += len(pasted)
                elif sequence == "[D":
                    position = max(0, position - 1)
                elif sequence == "[C":
                    position = min(len(text), position + 1)
                elif sequence in ("[H", "[1~"):
                    position = 0
                elif sequence in ("[F", "[4~"):
                    position = len(text)
                elif sequence == "[3~" and position < len(text):
                    text = text[:position] + text[position + 1 :]
            elif char.isprintable():
                text = text[:position] + char + text[position:]
                position += 1
            block = make_block(text)
            row, column = get_cursor(text, position)
            stream.write(ui.render_input(block, row, column, previous, previous_row))
            stream.flush()
            previous = len(block)
            previous_row = row
    except (KeyboardInterrupt, EOFError):
        stream.write(ui.clear_input(previous, previous_row) + "\r\n")
        stream.flush()
        raise
    finally:
        stream.write("\x1b[?2004l")
        stream.flush()
        termios.tcsetattr(fd, termios.TCSANOW, original)
    stream.write(ui.clear_input(previous, previous_row))
    stream.flush()
    return text


def _read_line_for_ui(
    ui: UI, mode: str | None = None
) -> tuple[str | None, str | None]:
    if sys.stdin.isatty() and ui.theme.style in {"box", "line"} and not ui.plain:
        text = _read_line_interactive(
            ui, line_style=ui.theme.style == "line", mode=mode
        )
        return text, datetime.datetime.now().strftime("%H:%M:%S")
    return _read_line(ui.prompt(mode)), None


def _agent_text(context: ToolContext) -> str:
    if not context.agents.enabled:
        return ""
    rules = load_agents(context.workspace, context.agents.max_bytes)
    parts = [rules.text] if rules.text else []
    parts.extend(rules.warnings)
    return "\n\n".join(parts)


def _system_text(context: ToolContext) -> str:
    return system_prompt(
        context.workspace,
        context.mode,
        context.web,
        agents=_agent_text(context),
        ssh=context.ssh.enabled,
        chronicle=context.chronicle,
    )


def _new_messages(context: ToolContext) -> list[dict]:
    return [
        {
            "role": "system",
            "content": _system_text(context),
        }
    ]


def _refresh_system(messages: list[dict], context: ToolContext) -> None:
    notes: list[str] = []
    if context.plan_dir is not None:
        notes.append(f"Папка планов mico: {context.plan_dir.expanduser()}.")
    plan = latest_plan_path(messages)
    if plan:
        notes.append(plan_note(plan))
    paths = recent_paths(messages)
    if paths:
        notes.append(memory_note(paths))
    query = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            query = content if isinstance(content, str) else ""
            break
    if query:
        found = retrieval_note(messages, query)
        if found:
            notes.append(found)
    content = _system_text(context)
    if notes:
        content += "\n\n" + "\n".join(notes)
    prompt = {"role": "system", "content": content}
    if messages and messages[0].get("role") == "system":
        messages[0] = prompt
    else:
        messages.insert(0, prompt)


def _compact_if_needed(
    profile: Profile,
    messages: list[dict],
    schemas: list[dict],
    context: ToolContext,
    session: Session | None,
    ui: UI,
    *,
    actual_prompt_tokens: int | float | None = None,
) -> ToolContext:
    if not should_compact(
        profile, messages, schemas, actual_prompt_tokens
    ):
        return context
    ui.info("Сжимаю историю…")
    try:
        ui.err_stream.flush()
    except (AttributeError, OSError, ValueError):
        pass
    result = compact_history(
        profile,
        messages,
        schemas,
        previous_chronicle=context.chronicle,
    )
    if result is None:
        return context
    if session is not None:
        covers = session.chronicle_covers + len(result.dropped_messages)
        calls = result.calls or (
            [result.call] if result.call is not None else []
        )
        for call in calls:
            try:
                append_llm_call(session, call)
            except SessionError as error:
                print(f"Внимание: {error}", file=sys.stderr)
        try:
            append_chronicle(session, result.chronicle, covers)
        except SessionError as error:
            ui.error(f"Внимание: не могу сохранить хронику: {error}")
    messages[:] = result.kept_messages
    new_context = replace(context, chronicle=result.chronicle)
    _refresh_system(messages, new_context)
    note = (
        f"Старая часть чата сжата в хронику "
        f"({len(result.dropped_messages)} сообщений)."
    )
    if result.used_fallback:
        note += " Использован запасной вариант."
    ui.info(note)
    return new_context


def _ask(
    profile: Profile,
    messages: list[dict],
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
    ui: UI,
    *,
    session: Session | None = None,
) -> AgentResult:
    _refresh_system(messages, context)

    def on_event(event: str) -> None:
        ui.tool(event)

    def before_model_call(
        current_messages: list[dict],
        available_tools: list[dict] | None,
        last_usage: dict,
    ) -> bool:
        nonlocal context
        actual = last_usage.get("prompt_tokens")
        new_context = _compact_if_needed(
            profile,
            current_messages,
            available_tools or [],
            context,
            session,
            ui,
            actual_prompt_tokens=actual,
        )
        compacted = new_context is not context
        if compacted:
            context = new_context
        return compacted

    return run_agent(
        profile,
        messages,
        schemas,
        lambda name, arguments: run_tool(registry, context, name, arguments),
        on_event=on_event,
        before_model_call=before_model_call,
    )


def _run_once(
    profile: Profile,
    prompt: str,
    verbose: bool,
    workspace: Path,
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
    ui: UI,
    session_dir: Path | None = None,
) -> int:
    messages = _new_messages(context)
    start = len(messages)
    user_at = utc_now()
    messages.append({"role": "user", "content": prompt})
    if not ui.plain:
        print(file=ui.stream)
        ui.user_message(prompt, datetime.datetime.now().strftime("%H:%M:%S"))
    try:
        result = _ask(profile, messages, schemas, context, registry, ui)
    except KeyboardInterrupt:
        ui.error("\nПрервано.")
        return 130
    except (AgentError, LLMError) as error:
        ui.error(f"Ошибка: {error}")
        return 1
    session: Session | None = None
    if session_dir is not None:
        try:
            session = create_session(session_dir, workspace, profile)
        except SessionError as error:
            print(f"Внимание: сессии недоступны: {error}", file=sys.stderr)
    _persist(session, messages, start, at_by_index={start: user_at})
    _persist_llm_calls(session, result.calls)
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    if not ui.plain:
        print(file=ui.stream)
        if ui.theme.style != "box":
            print(ui.message_header("assistant", timestamp), file=ui.stream)
    _print_answer(
        {"content": result.answer, "truncated": result.truncated},
        result.usage,
        verbose,
        ui,
        timestamp,
    )
    if verbose:
        _print_stats(result.steps, result.tool_calls, result.reason, ui)
    return 0


def _persist(
    session: Session | None,
    messages: list[dict],
    start: int,
    at_by_index: dict[int, str] | None = None,
) -> None:
    if session is None:
        return
    for index in range(start, len(messages)):
        message = messages[index]
        at = None
        if at_by_index is not None:
            at = at_by_index.get(index)
        if at is None:
            at = utc_now()
        try:
            append_message(session, message, at=at)
        except SessionError as error:
            print(f"Внимание: {error}", file=sys.stderr)


def _persist_llm_calls(session: Session | None, calls: list[dict]) -> None:
    if session is None:
        return
    for call in calls:
        try:
            append_llm_call(session, call)
        except SessionError as error:
            print(f"Внимание: {error}", file=sys.stderr)


def _tokens(
    messages: list[dict],
    usage: dict,
    profile: Profile,
    schemas: list[dict],
) -> None:
    history = estimate_messages(messages)
    schema_used = estimate_tokens(schemas)
    total = estimate_messages(messages, schemas)
    print(
        f"оценка истории: ~{history} токенов, "
        f"бюджет: {profile.input_budget}"
    )
    print(
        f"схемы инструментов: ~{schema_used} токенов "
        f"({len(schemas)} шт.), всего: ~{total}"
    )
    if usage:
        line = (
            f"последний ответ: вход {usage.get('prompt_tokens', 0)}, "
            f"выход {usage.get('completion_tokens', 0)}"
        )
        speed = _tokens_per_second(usage)
        if speed is not None:
            line += f", скорость {speed:.1f} ток/с"
        print(line)


def _print_tools(registry: dict[str, Tool]) -> None:
    if not registry:
        print("Инструменты не включены.")
        return
    groups: dict[str, list[str]] = {}
    for name, tool in registry.items():
        groups.setdefault(tool.group, []).append(name)
    print(
        f"Инструменты ({len(registry)}), "
        f"схемы: ~{schema_tokens(registry)} токенов"
    )
    for group in sorted(groups):
        print(f"  {group}: {', '.join(sorted(groups[group]))}")


def _workspace_sessions(config: Config, workspace: Path) -> list[Session]:
    return [
        session
        for session in list_sessions(config.session_dir)
        if session.workspace == str(workspace)
    ]


def resolve_session(sessions: list[Session], argument: str) -> Session:
    if not argument:
        raise SessionError("Сессия не найдена.")
    if argument.isdigit():
        number = int(argument)
        if not 1 <= number <= len(sessions):
            hint = ""
            if len(argument) >= 4 and any(
                session.id.startswith(argument) for session in sessions
            ):
                hint = " Похоже на префикс ID: добавь дефис или укажи полный ID."
            raise SessionError(
                f"Сессия не найдена. Нет сессии №{number}: "
                f"всего {len(sessions)}.{hint}"
            )
        return sessions[number - 1]
    exact = [session for session in sessions if session.id == argument]
    if exact:
        return exact[0]
    by_name = [
        session
        for session in sessions
        if session.name and session.name.casefold() == argument.casefold()
    ]
    if len(by_name) == 1:
        return by_name[0]
    if len(by_name) > 1:
        raise SessionError(
            "Неоднозначное имя: подходят "
            + ", ".join(session.id for session in by_name)
            + ". Уточни номер или ID."
        )
    matches = [
        session for session in sessions if session.id.startswith(argument)
    ]
    if not matches:
        raise SessionError("Сессия не найдена.")
    if len(matches) > 1:
        raise SessionError(
            "Неоднозначный ID: подходят "
            + ", ".join(session.id for session in matches)
            + ". Уточни ID."
        )
    return matches[0]


def _last_user_snippet(session: Session, limit: int = 48) -> str:
    try:
        loaded = load_session(session.path)
    except SessionError:
        return ""
    for message in reversed(loaded.messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        clean = " ".join(content.split())
        if not clean:
            continue
        if len(clean) > limit:
            return clean[: limit - 1].rstrip() + "…"
        return clean
    return ""


def _session_line(number: int, session: Session, active: Session | None) -> str:
    line = (
        f"  {number}. {session.id} — {session.created_at} "
        f"({session.profile}/{session.model})"
    )
    if session.name:
        line += f" — {session.name}"
    snippet = _last_user_snippet(session)
    if snippet:
        line += f" — «{snippet}»"
    else:
        line += " — пусто"
    if active is not None and session.path == active.path:
        line += " (текущая)"
    return line


def _print_session_list(sessions: list[Session], active: Session | None) -> None:
    print("Сессии для текущей папки:")
    for number, session in enumerate(sessions, 1):
        print(_session_line(number, session, active))


PREVIEW_MESSAGES = 3
PREVIEW_LIMIT = 200


def _last_text_messages(
    messages: list[dict], limit: int = PREVIEW_MESSAGES
) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for message in reversed(messages):
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        text = " ".join(content.split())
        if not text:
            continue
        if len(text) > PREVIEW_LIMIT:
            text = text[: PREVIEW_LIMIT - 1].rstrip() + "…"
        result.append((role, text))
        if len(result) >= limit:
            break
    result.reverse()
    return result


def _print_session_preview(messages: list[dict]) -> None:
    preview = _last_text_messages(messages)
    if not preview:
        print("Текстовых сообщений нет.")
        return
    print("Последние сообщения:")
    for role, text in preview:
        print(f"  {role.upper()}: {text}")


def _resume(
    config: Config,
    context: ToolContext,
    messages: list[dict],
    argument: str,
    ui: UI,
    active: Session | None = None,
) -> Session | None:
    workspace = context.workspace
    sessions = _workspace_sessions(config, workspace)
    if not argument:
        if not sessions:
            print("Сессий для этой папки нет.")
            return None
        _print_session_list(sessions, active)
        print("Загрузить: /resume <номер>, <ID> или <имя>")
        return None

    try:
        chosen = resolve_session(sessions, argument)
    except SessionError as error:
        print(error)
        return None
    if active is not None and chosen.path == active.path:
        name = f" ({active.name})" if active.name else ""
        print(
            f"Это текущая сессия {active.id}{name}: история уже в памяти "
            f"({len(active.messages)} сообщений)."
        )
        _print_session_preview(messages)
        return active
    try:
        check_workspace(chosen, workspace)
        loaded = load_session(chosen.path)
    except SessionError as error:
        ui.error(f"Ошибка: {error}")
        return None
    working = restore_messages(loaded)
    messages[:] = working
    loaded_context = replace(context, chronicle=loaded.chronicle)
    prompt = {
        "role": "system",
        "content": _system_text(loaded_context),
    }
    if messages and messages[0].get("role") == "system":
        messages[0] = prompt
    else:
        messages.insert(0, prompt)
    name = f" ({loaded.name})" if loaded.name else ""
    print(f"Загружена сессия {loaded.id}{name}: {len(working)} сообщений")
    _print_session_preview(working)
    return loaded


def _delete(
    config: Config,
    workspace: Path,
    active: Session | None,
    argument: str,
    ui: UI,
) -> None:
    sessions = _workspace_sessions(config, workspace)
    if not argument:
        if not sessions:
            print("Сессий для этой папки нет.")
            return
        _print_session_list(sessions, active)
        print("Удалить: /delete <номер>, <ID> или <имя>")
        return

    try:
        chosen = resolve_session(sessions, argument)
    except SessionError as error:
        print(error)
        return
    if active is not None and chosen.path == active.path:
        print("Это текущая сессия. Сначала /new.")
        return
    if not _confirm_interactive(f"Удалить сессию {chosen.id}?", ui):
        print("Удаление отменено.")
        return
    try:
        delete_session(chosen)
    except SessionError as error:
        ui.error(f"Ошибка: {error}")
        return
    print(f"Удалена сессия {chosen.id}")


def _check_session_name(
    sessions: list[Session], chosen: Session, name: str
) -> None:
    if name.isdigit():
        raise SessionError(
            "Имя не может состоять только из цифр: это номер сессии."
        )
    if any(session.id.startswith(name) for session in sessions):
        raise SessionError("Имя не может быть префиксом ID сессии.")
    folded = name.casefold()
    for session in sessions:
        if session.path == chosen.path:
            continue
        if session.name and session.name.casefold() == folded:
            raise SessionError(
                f"Имя «{name}» уже занято сессией {session.id}."
            )


def _rename(
    config: Config,
    workspace: Path,
    active: Session | None,
    argument: str,
) -> None:
    sessions = _workspace_sessions(config, workspace)
    if not argument:
        print(
            "Использование: /rename <имя> | "
            "/rename <номер|ID|имя> <имя> | /rename ... -"
        )
        return

    first, separator, rest = argument.partition(" ")
    chosen: Session | None = None
    name = argument
    if separator:
        target = (
            first.isdigit()
            or any(session.id == first for session in sessions)
            or any(
                session.name and session.name.casefold() == first.casefold()
                for session in sessions
            )
        )
        if target:
            try:
                chosen = resolve_session(sessions, first)
            except SessionError as error:
                print(error)
                return
            name = rest.strip()

    if chosen is None:
        chosen = active
        if chosen is None:
            print("Сначала начни сессию или укажи номер/ID.")
            return
    if not name:
        print("Имя не указано. Пример: /rename 2 python-codewars")
        return

    try:
        if name == "-":
            clear_session_name(chosen)
        else:
            clean = validate_name(name)
            _check_session_name(sessions, chosen, clean)
            rename_session(chosen, clean)
    except SessionError as error:
        print(error)
        return
    if active is not None and chosen.path == active.path:
        active.name = chosen.name
    if name == "-":
        print(f"Имя сессии {chosen.id} очищено.")
    else:
        print(f"Сессия {chosen.id} переименована: {chosen.name}")


def _print_help() -> None:
    print(
        "Команды:\n"
        "  /exit, /quit     — выйти; сессия сохранена, продолжить: /resume <номер|ID|имя>\n"
        "  /new             — начать новую сессию; старая остаётся на диске\n"
        "  /resume [номер|ID|имя] — показать сессии или загрузить выбранную\n"
        "  /delete [номер|ID|имя] — удалить сессию этой папки (с подтверждением)\n"
        "  /rename <имя>    — имя текущей сессии; /rename <номер|ID> <имя>; '-' сбросить\n"
        "  /mode [plan|build] — показать или переключить режим\n"
        "  /auto [on|off]   — автоподтверждение изменений в build без y/N\n"
        "  /tools           — активные инструменты по группам\n"
        "  /tokens          — оценка истории, схем и расход последнего ответа\n"
        "  /help            — эта справка"
    )


def _print_exit_hint(session: Session | None) -> None:
    if session is None or not session.messages:
        return
    name = f" ({session.name})" if session.name else ""
    print(
        f"Сессия сохранена: {session.id}{name}. "
        f"Продолжить: /resume {session.id}"
    )


def _ensure_session(
    session: Session | None,
    config: Config,
    workspace: Path,
    profile: Profile,
    verbose: bool,
    ui: UI,
) -> Session | None:
    if session is not None:
        return session
    try:
        created = create_session(config.session_dir, workspace, profile)
    except SessionError as error:
        ui.error(f"Внимание: сессии недоступны: {error}")
        return None
    if verbose:
        ui.info(f"сессия: {created.id}")
    return created


def _run_repl(
    profile: Profile,
    config: Config,
    workspace: Path,
    verbose: bool,
    schemas: list[dict],
    context: ToolContext,
    registry: dict[str, Tool],
    ui: UI,
    mcp_tools: dict[str, Tool] | None = None,
) -> int:
    mcp_tools = mcp_tools or {}
    terminal = _enable_utf8_input()
    if terminal is not None:
        atexit.register(_restore_terminal, terminal)
    messages: list[dict] = _new_messages(context)
    session: Session | None = None
    last_usage: dict = {}
    last_context_tokens: int | None = None
    other_mode = "build" if context.mode == "plan" else "plan"
    ui.info(f"Режим: {context.mode}. Переключить: /mode {other_mode}")

    while True:
        try:
            text, input_timestamp = _read_line_for_ui(ui, context.mode)
        except KeyboardInterrupt:
            print()
            ui.info("Ввод отменён. Для выхода используй /exit.")
            continue
        except EOFError:
            print()
            _print_exit_hint(session)
            return 0
        if text is None:
            continue
        text = text.strip()
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            _print_exit_hint(session)
            return 0
        if text == "/help":
            _print_help()
            continue
        if text == "/tools":
            _print_tools(registry)
            continue
        if text == "/new":
            was_auto = context.approvals.auto
            context.approvals.reset()
            context = replace(context, chronicle="")
            messages[:] = _new_messages(context)
            last_usage = {}
            last_context_tokens = None
            try:
                session = create_session(config.session_dir, workspace, profile)
                print(f"Новая сессия: {session.id}")
            except SessionError as error:
                ui.error(f"Ошибка: {error}")
                session = None
            if was_auto:
                print("Автоподтверждение выключено.")
            continue
        if text == "/resume" or text.startswith("/resume "):
            argument = text[len("/resume") :].strip()
            loaded = _resume(config, context, messages, argument, ui, session)
            if loaded is not None:
                session = loaded
                context = replace(context, chronicle=loaded.chronicle)
                _refresh_system(messages, context)
                last_usage = {}
                last_context_tokens = None
            continue
        if text == "/delete" or text.startswith("/delete "):
            argument = text[len("/delete") :].strip()
            _delete(config, workspace, session, argument, ui)
            continue
        if text == "/rename" or text.startswith("/rename "):
            argument = text[len("/rename") :].strip()
            _rename(config, workspace, session, argument)
            continue
        if text == "/mode" or text.startswith("/mode "):
            argument = text[len("/mode") :].strip()
            if not argument:
                print(
                    f"Режим: {context.mode}. "
                    f"Переключить: /mode plan или /mode build"
                )
                continue
            if argument not in MODES:
                ui.error(
                    f"Неизвестный режим «{argument}». "
                    f"Доступны: {', '.join(MODES)}"
                )
                continue
            new_registry = default_tools(
                argument,
                context.web,
                ssh=context.ssh,
                mcp_tools=mcp_tools,
            )
            try:
                check_schema_budget(new_registry)
            except ToolError as error:
                ui.error(f"Ошибка: {error}")
                continue
            was_auto = context.approvals.auto
            context = replace(context, mode=argument)
            if argument == "plan":
                context.approvals.reset()
            else:
                context.approvals.reset_turn()
            registry = new_registry
            schemas = tool_schemas(registry)
            _refresh_system(messages, context)
            print(f"Режим: {argument}")
            if argument == "plan" and was_auto:
                print("Автоподтверждение выключено.")
            continue
        if text == "/auto" or text.startswith("/auto "):
            argument = text[len("/auto") :].strip().lower()
            if not argument:
                state = "вкл" if context.approvals.auto else "выкл"
                print(
                    f"Автоподтверждение: {state}. "
                    "Переключить: /auto on или /auto off"
                )
                continue
            if argument not in {"on", "off"}:
                ui.error(
                    f"Неизвестный аргумент /auto «{argument}». "
                    "Доступно: on, off"
                )
                continue
            if argument == "on":
                if context.mode != "build":
                    ui.info(
                        "Автоподтверждение включается только в build. "
                        "Сначала: /mode build"
                    )
                    continue
                context.approvals.auto = True
                context.approvals.reset_turn()
                print(
                    "Автоподтверждение включено: изменения в build выполняются "
                    "без y/N. Выключить: /auto off или /mode plan."
                )
            else:
                context.approvals.reset()
                print(
                    "Автоподтверждение выключено: "
                    "один y/N на сообщение в build."
                )
            continue
        if text == "/tokens":
            _tokens(messages, last_usage, profile, schemas)
            continue

        session = _ensure_session(session, config, workspace, profile, verbose, ui)
        context.approvals.reset_turn()
        try:
            new_context = _compact_if_needed(
                profile,
                messages,
                schemas,
                context,
                session,
                ui,
                actual_prompt_tokens=last_context_tokens,
            )
        except KeyboardInterrupt:
            ui.error("\nСжатие отменено.")
            continue
        if new_context is not context:
            last_context_tokens = None
        context = new_context
        user_at = utc_now()
        user_message = {"role": "user", "content": text}
        messages.append(user_message)
        if not ui.plain:
            if input_timestamp is None:
                print(file=ui.stream)
            ui.user_message(
                text,
                input_timestamp or datetime.datetime.now().strftime("%H:%M:%S"),
            )

        def current_turn_start() -> int:
            for index, item in enumerate(messages):
                if item is user_message:
                    return index
            return len(messages)

        result = None
        try:
            result = _ask(
                profile,
                messages,
                schemas,
                context,
                registry,
                ui,
                session=session,
            )
        except KeyboardInterrupt:
            del messages[current_turn_start() :]
            ui.error("\nХод прерван и не сохранён; предыдущая история сохранена.")
        except (AgentError, LLMError) as error:
            ui.error(f"Ошибка: {error}")
        finally:
            if (
                session is not None
                and session.chronicle
                and session.chronicle != context.chronicle
            ):
                context = replace(context, chronicle=session.chronicle)
                last_context_tokens = None
            turn_start_index = current_turn_start()
            _persist(
                session,
                messages,
                turn_start_index,
                at_by_index={turn_start_index: user_at},
            )
        if result is None:
            continue
        _persist_llm_calls(session, result.calls)
        last_usage = result.usage
        last_context_tokens = result.last_prompt_tokens
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        if not ui.plain:
            print(file=ui.stream)
            if ui.theme.style != "box":
                print(ui.message_header("assistant", timestamp), file=ui.stream)
        _print_answer(
            {"content": result.answer, "truncated": result.truncated},
            result.usage,
            verbose,
            ui,
            timestamp,
        )
        if verbose:
            _print_stats(result.steps, result.tool_calls, result.reason, ui)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        width = _selected_width(args.width)
    except ConfigError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    ui = make_ui(width=width)
    workspace = Path(args.cwd).expanduser().resolve()
    project_mcp = (workspace / ".mico" / "mcp.json").is_file()
    try:
        config = load_config(Path(args.config) if args.config else None)
        theme_name = select_theme(config, args.theme)
        mode = select_mode(config, args.mode)
        web = select_web(config, args.web)
        agents = select_agents(config, args.agents)
        ssh_settings = select_ssh(config, args.ssh)
        mcp_servers = select_mcp(config, args.mcp, project_mcp=project_mcp)
        profile = select_profile(
            config,
            name=args.profile,
            base_url=args.base_url,
            model=args.model,
        )
    except ConfigError as error:
        ui.error(f"Ошибка конфига: {error}")
        return 2
    header_model = _model_name_for_header(profile)
    ui = make_ui(theme_name, args.color, width=width)
    if args.no_timestamps or os.environ.get("MICO_TIMESTAMPS") == "0":
        ui.theme = replace(ui.theme, show_timestamps=False)
    if not workspace.is_dir():
        ui.error(f"Ошибка: папка не найдена: {workspace}")
        return 2
    if args.verbose:
        print(f"профиль: {profile.name}", file=sys.stderr)
        print(f"режим:   {mode}", file=sys.stderr)
        print(f"сервер:  {profile.base_url}", file=sys.stderr)
        print(f"модель:  {profile.model}", file=sys.stderr)
        print(
            f"контекст: {profile.context}, бюджет входа: {profile.input_budget}",
            file=sys.stderr,
        )
        print(f"папка:   {workspace}", file=sys.stderr)
        print(f"сеть:    {'вкл' if web else 'выкл (--no-web)'}", file=sys.stderr)
        print(f"агенты:  {'вкл' if agents else 'выкл'}", file=sys.stderr)
        print(
            f"ssh:     {'вкл' if ssh_settings.enabled else 'выкл'}",
            file=sys.stderr,
        )
        if mcp_servers:
            print(f"mcp:     {', '.join(sorted(mcp_servers))}", file=sys.stderr)
        else:
            print("mcp:     выкл", file=sys.stderr)
        print(f"конфиг:  {config.source or 'встроенный'}", file=sys.stderr)
    mcp_manager: MCPManager | None = None
    mcp_tools: dict[str, Tool] = {}
    if mcp_servers:
        mcp_manager = MCPManager(
            mcp_servers,
            workspace,
            input_budget=profile.input_budget,
            force=args.force_mcp,
        )
        mcp_tools = mcp_manager.start()
        for warning in mcp_manager.warnings:
            print(warning, file=sys.stderr)
    registry = default_tools(
        mode, web, ssh=ssh_settings, mcp_tools=mcp_tools
    )
    try:
        schema_used = check_schema_budget(registry)
    except ToolError as error:
        if mcp_tools and not args.force_mcp:
            print(
                f"Внимание: {error}; MCP отключён.",
                file=sys.stderr,
            )
            if mcp_manager is not None:
                mcp_manager.close()
            mcp_tools = {}
            registry = default_tools(mode, web, ssh=ssh_settings)
            try:
                schema_used = check_schema_budget(registry)
            except ToolError as fallback:
                ui.error(f"Ошибка: {fallback}")
                return 2
        else:
            if mcp_manager is not None:
                mcp_manager.close()
            ui.error(f"Ошибка: {error}")
            return 2
    schemas = tool_schemas(registry)
    if args.verbose:
        print(
            f"схемы:   ~{schema_used} токенов (лимит {SCHEMA_BUDGET})",
            file=sys.stderr,
        )
    if agents:
        for warning in load_agents(workspace, config.agents.max_bytes).warnings:
            print(warning, file=sys.stderr)
    approvals = Approvals()
    if args.prompt is not None:
        ui.app_header(header_model)
        confirm = _confirm_fixed(args.yes, ui)
        # --yes-remote подтверждает только MCP. Для SSH в -p интерактива
        # нет: confirm_ssh=None, и инструмент объясняет про REPL.
        confirm_remote = _confirm_fixed(args.yes_remote, ui)
        confirm_ssh = None
    else:

        def confirm(prompt: str) -> bool:
            return _approve(approvals, ui, prompt)

        confirm_ssh = confirm

        if args.yes_remote:
            confirm_remote = _confirm_fixed(True, ui)
        else:
            confirm_remote = confirm

    tool_context = ToolContext(
        workspace=workspace,
        confirm=confirm,
        mode=mode,
        web=web,
        confirm_remote=confirm_remote,
        confirm_ssh=confirm_ssh,
        agents=replace(config.agents, enabled=agents),
        ssh=ssh_settings,
        plan_dir=state_dir() / "plans",
        approvals=approvals,
    )
    if args.prompt is not None:
        try:
            return _run_once(
                profile,
                args.prompt,
                args.verbose,
                workspace,
                schemas,
                tool_context,
                registry,
                ui,
                session_dir=config.session_dir,
            )
        finally:
            if mcp_manager is not None:
                mcp_manager.close()
    ui.app_header(header_model)
    try:
        return _run_repl(
            profile,
            config,
            workspace,
            args.verbose,
            schemas,
            tool_context,
            registry,
            ui,
            mcp_tools=mcp_tools,
        )
    finally:
        if mcp_manager is not None:
            mcp_manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
