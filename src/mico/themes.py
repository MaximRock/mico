from __future__ import annotations

from dataclasses import dataclass

DEFAULT_THEME = "terminal"


class ThemeError(Exception):
    pass


@dataclass(frozen=True)
class Theme:
    name: str
    style: str
    user: str
    assistant: str
    tool: str
    error: str
    text: str
    muted: str
    user_border: str
    assistant_border: str
    avatar_user: str
    avatar_assistant: str
    show_timestamps: bool
    code_bg: str
    code_keyword: str
    code_string: str
    code_comment: str
    code_number: str
    code_operator: str
    code_function: str
    mode_label: str = "#c084fc"
    mode_border: str = "#7c3aed"


THEMES: dict[str, Theme] = {
    "terminal": Theme(
        name="terminal",
        style="box",
        user="#60a5fa",
        assistant="#4ade80",
        tool="#facc15",
        error="#ef4444",
        text="#e5e7eb",
        muted="#9ca3af",
        user_border="#2b6cb0",
        assistant_border="#2f7d4f",
        avatar_user="👤",
        avatar_assistant="🤖",
        show_timestamps=True,
        code_bg="#1f2937",
        code_keyword="#c678dd",
        code_string="#98c379",
        code_comment="#5c6370",
        code_number="#d19a66",
        code_operator="#569cd6",
        code_function="#61afef",
        mode_border="#7c3aed",
    ),
    "line": Theme(
        name="line",
        style="line",
        user="#3b82f6",
        assistant="#22c55e",
        tool="#facc15",
        error="#ef4444",
        text="#e5e7eb",
        muted="#9ca3af",
        user_border="#3b82f6",
        assistant_border="#22c55e",
        avatar_user="👤",
        avatar_assistant="🤖",
        show_timestamps=True,
        code_bg="#1f2937",
        code_keyword="#c678dd",
        code_string="#98c379",
        code_comment="#5c6370",
        code_number="#d19a66",
        code_operator="#569cd6",
        code_function="#61afef",
        mode_border="#a855f7",
    ),
}


def theme_names() -> tuple[str, ...]:
    return tuple(THEMES)


def get_theme(name: str) -> Theme:
    theme = THEMES.get(name)
    if theme is None:
        available = ", ".join(theme_names())
        raise ThemeError(f"Неизвестная тема «{name}». Доступны: {available}")
    return theme
