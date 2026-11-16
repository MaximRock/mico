from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config, select_profile
from .llm import LLMError, chat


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
        "--verbose", action="store_true", help="показывать настройки и токены"
    )
    parser.add_argument("--version", action="version", version=f"mico {__version__}")
    return parser


def _print_answer(message: dict, usage: dict, verbose: bool) -> None:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        print(content.strip())
    elif message.get("tool_calls"):
        print("[модель попросила инструмент: в P1 инструменты ещё не подключены]")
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


def _run_once(profile, prompt: str, verbose: bool) -> int:
    messages = [{"role": "user", "content": prompt}]
    try:
        message, usage = chat(profile, messages)
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130
    except LLMError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    _print_answer(message, usage, verbose)
    return 0


def _run_repl(profile, verbose: bool) -> int:
    messages: list[dict] = []
    while True:
        try:
            text = input("mico> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        text = text.strip()
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            return 0
        if text == "/help":
            print("Команды: /exit, /quit, /help")
            continue
        messages.append({"role": "user", "content": text})
        try:
            message, usage = chat(profile, messages)
        except KeyboardInterrupt:
            messages.pop()
            print("\nПрервано.", file=sys.stderr)
            continue
        except LLMError as error:
            messages.pop()
            print(f"Ошибка: {error}", file=sys.stderr)
            continue
        messages.append(message)
        _print_answer(message, usage, verbose)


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
    if args.prompt is not None:
        return _run_once(profile, args.prompt, args.verbose)
    return _run_repl(profile, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
