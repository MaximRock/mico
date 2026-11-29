from __future__ import annotations

import datetime
import os
import re
import shutil
import sys
import textwrap
import unicodedata
from dataclasses import dataclass, field
from typing import Mapping, TextIO

from .themes import Theme, get_theme

COLOR_MODES = ("auto", "always", "never")
_ANSI_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

_BASIC_COLORS = {
    "#60a5fa": 94,
    "#4ade80": 92,
    "#3b82f6": 94,
    "#22c55e": 92,
    "#facc15": 93,
    "#ef4444": 91,
    "#e5e7eb": 97,
    "#9ca3af": 90,
    "#2b6cb0": 34,
    "#2f7d4f": 32,
}

_ANSI_TABLE = (
    (30, 0, 0, 0),
    (31, 205, 49, 49),
    (32, 13, 188, 121),
    (33, 229, 229, 16),
    (34, 36, 114, 200),
    (35, 188, 63, 188),
    (36, 17, 168, 205),
    (37, 229, 229, 229),
    (90, 102, 102, 102),
    (91, 241, 76, 76),
    (92, 35, 209, 139),
    (93, 245, 245, 67),
    (94, 59, 142, 234),
    (95, 214, 112, 214),
    (96, 41, 184, 219),
    (97, 255, 255, 255),
)


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    if len(value) != 6:
        raise ValueError(f"Некорректный цвет: {color}")
    try:
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    except ValueError as error:
        raise ValueError(f"Некорректный цвет: {color}") from error


def _nearest_basic(red: int, green: int, blue: int) -> int:
    def distance(item: tuple[int, int, int, int]) -> int:
        return (
            (item[1] - red) ** 2
            + (item[2] - green) ** 2
            + (item[3] - blue) ** 2
        )

    return min(_ANSI_TABLE, key=distance)[0]


def ansi_color(color: str, truecolor: bool = True) -> str:
    red, green, blue = _rgb(color)
    if truecolor:
        return f"\x1b[38;2;{red};{green};{blue}m"
    code = _BASIC_COLORS.get(color.lower())
    if code is None:
        code = _nearest_basic(red, green, blue)
    return f"\x1b[{code}m"


def paint(text: str, color: str, enabled: bool = True, truecolor: bool = True) -> str:
    if not enabled:
        return text
    return f"{ansi_color(color, truecolor)}{text}\x1b[0m"


def ansi_background(color: str, truecolor: bool = True) -> str:
    red, green, blue = _rgb(color)
    if truecolor:
        return f"\x1b[48;2;{red};{green};{blue}m"
    foreground = ansi_color(color, false)
    match = re.fullmatch(r"\x1b\[(\d+)m", foreground)
    if match is None:
        raise ValueError(f"Не удалось подобрать ANSI-цвет: {color}")
    return f"\x1b[{int(match.group(1)) + 10}m"


def paint_background(
    text: str,
    color: str,
    enabled: bool = True,
    truecolor: bool = True,
) -> str:
    if not enabled:
        return text
    background = ansi_background(color, truecolor)
    text = text.replace("\x1b[0m", f"\x1b[0m{background}")
    return f"{background}{text}\x1b[0m"


def display_width(text: str) -> int:
    """Return terminal cell width, not Python string length."""
    plain = _ANSI_SEQUENCE.sub("", text)
    width = 0
    for char in plain:
        codepoint = ord(char)
        category = unicodedata.category(char)
        if (
            category.startswith("M")
            or category in {"Cc", "Cf"}
            or char == "\u200d"
            or 0x1F3FB <= codepoint <= 0x1F3FF
        ):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def color_enabled(
    mode: str,
    stream: TextIO,
    env: Mapping[str, str] | None = None,
) -> bool:
    if mode not in COLOR_MODES:
        raise ValueError(f"Неизвестный режим цвета: {mode}")
    if mode == "never":
        return False
    if mode == "always":
        return True
    values = os.environ if env is None else env
    if "NO_COLOR" in values:
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def detect_truecolor(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    colorterm = values.get("COLORTERM", "").lower()
    term = values.get("TERM", "").lower()
    return (
        colorterm in {"truecolor", "24bit"}
        or "truecolor" in term
        or "24bit" in term
        or "direct" in term
    )


def _wrap_line(line: str, width: int, offset: int) -> list[tuple[int, str]]:
    chunks: list[tuple[int, str]] = []
    start = 0
    while len(line) - start > width:
        window = line[start : start + width + 1]
        cut = window.rfind(" ")
        if cut > 0:
            chunks.append((offset + start, line[start : start + cut]))
            start += cut + 1
        else:
            chunks.append((offset + start, line[start : start + width]))
            start += width
    chunks.append((offset + start, line[start:]))
    return chunks


def _wrap_chunks(text: str, width: int) -> list[tuple[int, str]]:
    width = max(1, width)
    chunks: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        chunks.extend(_wrap_line(line, width, offset))
        offset += len(line) + 1
    return chunks or [(0, "")]


def _chunk_cursor(
    chunks: list[tuple[int, str]], pos: int, pad: int
) -> tuple[int, int]:
    pos = max(0, pos)
    for index, (start, chunk) in enumerate(chunks):
        if pos <= start + len(chunk):
            return index, pad + max(0, min(len(chunk), pos - start))
    chunk = chunks[-1][1]
    return len(chunks) - 1, pad + len(chunk)


def mode_pad(mode: str | None) -> int:
    """Width in terminal cells of the input prefix for a mode label."""
    if not mode:
        return 4
    return 4 + display_width(mode) + 1


def _mode_width(width: int, pad: int) -> int:
    return max(1, width - (pad - 4))


def input_chunks(text: str, width: int) -> list[str]:
    inner = max(1, width - 6)
    return [chunk for _, chunk in _wrap_chunks(text, inner)]


def input_cursor(
    text: str, pos: int, width: int, pad: int = 4
) -> tuple[int, int]:
    inner = max(1, width - 6)
    return _chunk_cursor(_wrap_chunks(text, inner), pos, pad)


def line_input_chunks(text: str, width: int) -> list[str]:
    inner = max(1, width - 4)
    return [chunk for _, chunk in _wrap_chunks(text, inner)]


def line_input_cursor(
    text: str, pos: int, width: int, pad: int = 4
) -> tuple[int, int]:
    inner = max(1, width - 4)
    return _chunk_cursor(_wrap_chunks(text, inner), pos, pad)


def wrap_text(text: str, width: int) -> list[str]:
    width = max(1, width)
    lines: list[str] = []
    for line in text.split("\n"):
        content = line.lstrip()
        if not content:
            lines.append("")
            continue
        indent = line[: len(line) - len(content)]
        parts = textwrap.wrap(
            content,
            width=width,
            initial_indent=indent,
            subsequent_indent=indent,
            replace_whitespace=False,
            drop_whitespace=False,
            break_long_words=True,
            break_on_hyphens=False,
        )
        lines.extend(part.rstrip() for part in parts)
    return lines


def short_model_name(model_name: str) -> str:
    short = model_name.rstrip("/").rsplit("/", 1)[-1]
    short = re.sub(r"\.gguf$", "", short, flags=re.IGNORECASE)
    short = re.sub(r"-Q\d(?:_[A-Z0-9]+)*$", "", short, flags=re.IGNORECASE)
    short = re.sub(r"-Instruct$", "", short, flags=re.IGNORECASE)
    return short or model_name


_LANG_ALIASES = {
    "python": "python",
    "py": "python",
    "javascript": "js",
    "js": "js",
    "typescript": "ts",
    "ts": "ts",
    "css": "css",
}

_CODE_KEYWORDS = {
    "python": {
        "def", "class", "import", "from", "return", "if", "else", "elif",
        "for", "while", "try", "except", "with", "as", "True", "False",
        "None", "and", "or", "not", "in", "is", "lambda", "yield",
        "break", "continue", "pass", "raise", "assert", "del", "global",
        "nonlocal", "async", "await",
    },
    "js": {
        "function", "const", "let", "var", "if", "else", "for", "while",
        "do", "while", "try", "catch", "finally", "throw", "return",
        "typeof", "instanceof", "new", "delete", "in", "of",
        "true", "false", "null", "undefined", "this", "class",
        "extends", "import", "export", "default", "switch", "case",
        "break", "continue", "async", "await", "yield",
    },
    "ts": {
        "function", "const", "let", "var", "if", "else", "for", "while",
        "do", "while", "try", "catch", "finally", "throw", "return",
        "typeof", "instanceof", "new", "delete", "in", "of",
        "true", "false", "null", "undefined", "this", "class",
        "extends", "import", "export", "default", "switch", "case",
        "break", "continue", "async", "await", "yield",
        "interface", "type", "enum", "namespace", "module", "declare",
        "public", "private", "protected", "readonly", "static", "abstract",
        "implements", "any", "void", "never", "unknown",
        "string", "number", "boolean", "object", "symbol", "bigint",
    },
    "css": {
        "@media", "@import", "@font-face", "@keyframes", "@supports",
        "@page", "@charset", "@namespace", "@layer", "@container",
        "@viewport",
    },
}

_CODE_STRINGS = {
    "python": [r'"([^"\\]*(?:\\.[^"\\]*)*)"', r"'([^'\\]*(?:\\.[^'\\]*)*)'"],
    "js": [
        r'"([^"\\]*(?:\\.[^"\\]*)*)"',
        r"'([^'\\]*(?:\\.[^'\\]*)*)'",
        r"`([^`\\]*(?:\\.[^`\\]*)*)`",
    ],
    "ts": [
        r'"([^"\\]*(?:\\.[^"\\]*)*)"',
        r"'([^'\\]*(?:\\.[^'\\]*)*)'",
        r"`([^`\\]*(?:\\.[^`\\]*)*)`",
    ],
    "css": [r'"([^"\\]*(?:\\.[^"\\]*)*)"', r"'([^'\\]*(?:\\.[^'\\]*)*)'"],
}

_CODE_NUMBERS = {
    "python": r"\b\d+(?:\.\d+)?\b",
    "js": r"\b\d+(?:\.\d+)?\b",
    "ts": r"\b\d+(?:\.\d+)?\b",
    "css": r"\b\d+(?:\.\d+)?(?:px|em|rem|%|ex|ch|vw|vh|vmin|vmax|pt|pc|in|cm|mm|s|ms|deg|rad|grad|turn)?\b",
}

_CODE_OPERATORS = {
    "python": r"[\[\]{}(),:;+\-*/%<>=!&|^~@.]",
    "js": r"[\[\]{}(),:;+\-*/%<>=!&|^~@.]",
    "ts": r"[\[\]{}(),:;+\-*/%<>=!&|^~@.]",
    "css": r"[\[\]{}(),:;+\-*/%<>=!&|^~@.]",
}

_CODE_FUNCTIONS = {
    "python": r"\b([A-Za-z_]\w*)\s*\(",
    "js": r"\b([A-Za-z_$]\w*)\s*\(",
    "ts": r"\b([A-Za-z_$]\w*)\s*\(",
    "css": None,
}

_CODE_PROPS = {
    "css": r"\b([a-zA-Z_][a-zA-Z0-9-]*)\s*:",
}

_CODE_COMMENTS = {
    "python": {"line": "#", "block": None},
    "js": {"line": "//", "block": ("/*", "*/")},
    "ts": {"line": "//", "block": ("/*", "*/")},
    "css": {"line": None, "block": ("/*", "*/")},
}

_CODE_COLORS = {
    "keyword": "code_keyword",
    "string": "code_string",
    "number": "code_number",
    "operator": "code_operator",
    "function": "code_function",
    "comment": "code_comment",
}

_CODE_CONFIGS = {
    name: {
        "keywords": _CODE_KEYWORDS[name],
        "strings": _CODE_STRINGS[name],
        "numbers": _CODE_NUMBERS[name],
        "operators": _CODE_OPERATORS[name],
        "functions": _CODE_FUNCTIONS[name],
        "props": _CODE_PROPS.get(name),
        "comment": _CODE_COMMENTS[name],
        "colors": _CODE_COLORS,
    }
    for name in _LANG_ALIASES.values()
}


@dataclass
class UI:
    theme: Theme
    color: bool = True
    truecolor: bool = False
    plain: bool = False
    stream: TextIO = field(default_factory=lambda: sys.stdout)
    err_stream: TextIO = field(default_factory=lambda: sys.stderr)
    width: int | None = None

    def _paint(self, text: str, color: str) -> str:
        return paint(text, color, self.color, self.truecolor)

    def _line_width(self) -> int:
        if self.width is not None:
            return max(20, self.width)
        return max(20, shutil.get_terminal_size((80, 24)).columns)

    def _top(self, label: str, color: str) -> str:
        name = f" {label} "
        fill = max(0, self._line_width() - 3 - display_width(name))
        return self._paint(f"╭─{name}{'─' * fill}╮", color)

    def _bottom(self, color: str) -> str:
        return self._paint(f"╰{'─' * (self._line_width() - 2)}╯", color)

    def user_start(self) -> None:
        if self.plain or self.theme.style != "box":
            return
        print(self._top("Вы", self.theme.user_border), file=self.stream)

    def prompt(self, mode: str | None = None) -> str:
        if self.plain:
            return f"mico [{mode}]> " if mode else "mico> "
        if self.theme.style == "box":
            prefix = f"{mode} › " if mode else "› "
            return self._paint(f"│ {prefix}", self.theme.user)
        if mode:
            return self._paint(f"▌ {mode} › ", self.theme.user)
        return self._paint("▌ ", self.theme.user)

    def user_end(self) -> None:
        if self.plain or self.theme.style != "box":
            return
        print(self._bottom(self.theme.user_border), file=self.stream)

    def assistant(self, text: str, timestamp: str | None = None) -> None:
        body = text.rstrip("\n")
        if self.plain:
            print(body, file=self.stream)
            return
        if self.theme.style == "box":
            width = self._line_width()
            inner = max(1, width - 4)
            left = self._paint("│ ", self.theme.assistant_border)
            right = self._paint(" │", self.theme.assistant_border)
            label = f"{self.theme.avatar_assistant} ASSISTANT"
            if timestamp and self.theme.show_timestamps:
                label += f"  {timestamp}"
            print(self._top(label, self.theme.assistant_border), file=self.stream)
            for segment in self._split_code_blocks(body):
                if segment["type"] == "code":
                    self._print_code_box(
                        segment["content"], segment.get("lang", ""), inner, left, right
                    )
                else:
                    for line in wrap_text(segment["content"], inner):
                        padded = line + " " * max(0, inner - display_width(line))
                        content = paint(padded, self.theme.text, self.color, self.truecolor)
                        print(f"{left}{content}{right}", file=self.stream)
            print(self._bottom(self.theme.assistant_border), file=self.stream)
            return
        bar = self._paint("▌   ", self.theme.assistant)
        width = self._line_width()
        inner = max(1, width - 4)
        for segment in self._split_code_blocks(body):
            if segment["type"] == "code":
                for source_line in wrap_text(segment["content"], inner):
                    highlighted = self._highlight_code(
                        source_line, segment.get("lang", "")
                    )[0]
                    print(f"{bar}{highlighted}", file=self.stream)
            else:
                for line in wrap_text(segment["content"], inner):
                    content = paint(
                        line, self.theme.text, self.color, self.truecolor
                    )
                    print(f"{bar}{content}", file=self.stream)

    def user_message(self, text: str, timestamp: str) -> None:
        if self.plain:
            print(text, file=self.stream)
            return
        if self.theme.style == "box":
            width = self._line_width()
            inner = max(1, width - 4)
            label = f"{self.theme.avatar_user} USER"
            if timestamp and self.theme.show_timestamps:
                label += f"  {timestamp}"
            left = self._paint("│ ", self.theme.user_border)
            right = self._paint(" │", self.theme.user_border)
            print(self._top(label, self.theme.user_border), file=self.stream)
            for line in wrap_text(text, inner):
                padded = line + " " * max(0, inner - display_width(line))
                content = paint(padded, self.theme.text, self.color, self.truecolor)
                print(f"{left}{content}{right}", file=self.stream)
            print(self._bottom(self.theme.user_border), file=self.stream)
            return
        print(self.message_header("user", timestamp), file=self.stream)
        prefix = self._paint("▌   ", self.theme.user)
        inner = max(1, self._line_width() - 4)
        for line in wrap_text(text, inner):
            content = paint(line, self.theme.text, self.color, self.truecolor)
            print(f"{prefix}{content}", file=self.stream)

    def line_prompt_block(self, text: str, mode: str | None = None) -> list[str]:
        pad = mode_pad(mode)
        width = _mode_width(self._line_width(), pad)
        inner = max(1, width - 4)
        label = f"▌ {mode} › " if mode else "▌ › "
        prefix_color = (
            self.theme.mode_label if mode == "build" else self.theme.user
        )
        if not text:
            prefix = self._paint(label, prefix_color)
            placeholder = self._paint("Ваш запрос…", self.theme.muted)
            return [prefix + placeholder]
        lines = []
        continuation = "▌" + " " * (pad - 1)
        for index, chunk in enumerate(line_input_chunks(text, width)):
            prefix = label if index == 0 else continuation
            lines.append(self._paint(prefix, prefix_color) + chunk.ljust(inner))
        return lines

    def line_prompt_cursor(
        self, text: str, pos: int, mode: str | None = None
    ) -> tuple[int, int]:
        pad = mode_pad(mode)
        return line_input_cursor(
            text, pos, _mode_width(self._line_width(), pad), pad
        )

    def _split_code_blocks(self, text: str) -> list[dict]:
        segments: list[dict] = []
        pattern = re.compile(r"```(\w+)?\n(.*?)```", re.DOTALL)
        position = 0
        for match in pattern.finditer(text):
            if match.start() > position:
                segments.append({"type": "text", "content": text[position : match.start()]})
            segments.append(
                {
                    "type": "code",
                    "content": match.group(2),
                    "lang": match.group(1) or "",
                }
            )
            position = match.end()
        if position < len(text):
            segments.append({"type": "text", "content": text[position:]})
        return segments or [{"type": "text", "content": text}]

    def _lang_key(self, lang: str) -> str | None:
        if not lang:
            return "python"
        return _LANG_ALIASES.get(lang.lower())

    def _theme_color(self, cfg: dict, name: str) -> str:
        return getattr(self.theme, cfg["colors"][name])

    def _paint_code_tokens(self, code: str, cfg: dict) -> str:
        # Последовательный обход строки слева направо. Каждый фрагмент окрашивается
        # не более одного раза, уже окрашенные ANSI-последовательности не затрагиваются.
        # Приоритет: строки, ключевые слова, числа, функции, свойства, операторы.
        patterns: list[tuple[re.Pattern[str], str]] = []
        for pat in cfg["strings"]:
            patterns.append((re.compile(pat), "string"))
        for keyword in sorted(cfg["keywords"], key=len, reverse=True):
            patterns.append((re.compile(rf"\b{re.escape(keyword)}\b"), "keyword"))
        if cfg["numbers"]:
            patterns.append((re.compile(cfg["numbers"]), "number"))
        if cfg["functions"]:
            patterns.append((re.compile(cfg["functions"]), "function"))
        if cfg["props"]:
            patterns.append((re.compile(cfg["props"]), "function"))
        if cfg["operators"]:
            patterns.append((re.compile(cfg["operators"]), "operator"))

        result: list[str] = []
        i = 0
        n = len(code)
        while i < n:
            matched = False
            for regex, color_name in patterns:
                m = regex.match(code, i)
                if not m:
                    continue
                if color_name == "function" and m.lastindex and m.lastindex >= 1:
                    name_start = m.start(1)
                    name_end = m.end(1)
                    if name_start > i:
                        result.append(code[i:name_start])
                    result.append(
                        self._paint(
                            m.group(1), self._theme_color(cfg, color_name)
                        )
                    )
                    i = name_end
                else:
                    if m.start() > i:
                        result.append(code[i : m.start()])
                    result.append(
                        self._paint(m.group(0), self._theme_color(cfg, color_name))
                    )
                    i = m.end()
                matched = True
                break
            if not matched:
                result.append(code[i])
                i += 1
        return "".join(result)

    def _highlight_line(
        self, line: str, cfg: dict, in_block: bool
    ) -> tuple[str, bool]:
        comment = cfg["comment"]
        block = comment["block"]
        line_c = comment["line"]
        comment_color = self._theme_color(cfg, "comment")

        # Продолжение блочного комментария с предыдущей строки.
        if in_block:
            end_idx = line.find(block[1])
            if end_idx < 0:
                return self._paint(line, comment_color), True
            end = end_idx + len(block[1])
            rest = line[end:]
            return (
                self._paint(line[:end], comment_color)
                + self._paint_code_tokens(rest, cfg)
            ), False

        # Блочный комментарий /* ... */ на текущей строке.
        if block:
            start_idx = line.find(block[0])
            if start_idx >= 0:
                end_idx = line.find(block[1], start_idx + len(block[0]))
                if end_idx < 0:
                    before = line[:start_idx]
                    return (
                        self._paint_code_tokens(before, cfg)
                        + self._paint(line[start_idx:], comment_color)
                    ), True
                before = line[:start_idx]
                painted_block = self._paint(
                    line[start_idx : end_idx + len(block[1])], comment_color
                )
                after = line[end_idx + len(block[1]) :]
                return (
                    self._paint_code_tokens(before, cfg)
                    + painted_block
                    + self._paint_code_tokens(after, cfg)
                ), False

        # Строчный комментарий // или #.
        if line_c:
            idx = line.find(line_c)
            if idx >= 0:
                code_part = self._paint_code_tokens(line[:idx], cfg)
                painted_comment = self._paint(line[idx:], comment_color)
                return code_part + painted_comment, False

        # Обычный код без комментариев.
        return self._paint_code_tokens(line, cfg), False

    def _highlight_code(self, code: str, lang: str) -> list[str]:
        key = self._lang_key(lang)
        if key is None:
            return [code]
        cfg = _CODE_CONFIGS[key]
        lines: list[str] = []
        in_block = False
        for line in code.split("\n"):
            highlighted, in_block = self._highlight_line(line, cfg, in_block)
            lines.append(highlighted)
        return lines

    def _print_code_box(
        self, code: str, lang: str, inner: int, left: str, right: str
    ) -> None:
        code = code.removesuffix("\n")
        source_lines = wrap_text(code, max(1, inner - 2))
        for source_line in source_lines:
            highlighted = self._highlight_code(source_line, lang)[0]
            padding = max(0, inner - display_width(highlighted) - 2)
            code_line = f" {highlighted}{' ' * padding} "
            background = paint_background(
                code_line, self.theme.code_bg, self.color, self.truecolor
            )
            print(f"{left}{background}{right}", file=self.stream)

    def app_header(self, model_name: str) -> None:
        if self.plain:
            return
        now = datetime.datetime.now().strftime("%H:%M:%S")
        status_text = "● Online"
        status = self._paint(status_text, self.theme.assistant)
        short = short_model_name(model_name)
        width = self._line_width()
        if self.theme.style == "box":
            left_text = f">_ {short}"
            right_text = f"{status_text} {now}"
            fill = max(
                1,
                width - display_width(left_text) - display_width(right_text),
            )
            header = (
                self._paint(left_text, self.theme.muted)
                + " " * fill
                + status
                + f" {now}"
            )
            print(header, file=self.stream)
            print(self._paint("─" * width, self.theme.muted), file=self.stream)
            return
        left = f" {short} "
        right = f" {status} {now} "
        right_width = display_width(f" {status_text} {now} ")
        fill = max(0, width - display_width(left) - right_width)
        line = left + " " * fill + right
        print(self._paint(line, self.theme.muted), file=self.stream)

    def message_header(self, role: str, timestamp: str | None = None) -> str:
        if self.theme.style == "box":
            avatar = self.theme.avatar_user if role == "user" else self.theme.avatar_assistant
            color = self.theme.user if role == "user" else self.theme.assistant
            label = f"{avatar} {role.upper()}"
            if timestamp and self.theme.show_timestamps:
                label += f"  {timestamp}"
            painted = self._paint(label, color)
            return f"{painted}"
        avatar = self.theme.avatar_user if role == "user" else self.theme.avatar_assistant
        color = self.theme.user if role == "user" else self.theme.assistant
        label = f"{avatar} {role.upper()}"
        if timestamp and self.theme.show_timestamps:
            label += f"  {timestamp}"
        return self._paint(f"▌   {label}", color)

    def tool(self, event: str) -> None:
        if self.theme.style == "line" and not self.plain:
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(
                self._paint(f"▌   🔧 TOOL  {timestamp}", self.theme.tool),
                file=self.err_stream,
            )
            prefix = self._paint("▌     ", self.theme.tool)
            inner = max(1, self._line_width() - 6)
            for line in wrap_text(event, inner):
                content = paint(line, self.theme.text, self.color, self.truecolor)
                print(f"{prefix}{content}", file=self.err_stream)
            return
        message = self._paint(f"[инструмент: {event}]", self.theme.tool)
        print(message, file=self.err_stream)

    def error(self, message: str) -> None:
        print(self._paint(message, self.theme.error), file=self.err_stream)

    def info(self, message: str) -> None:
        print(self._paint(message, self.theme.muted), file=self.err_stream)

    def question(self, text: str) -> str:
        return self._paint(text, self.theme.tool)

    def input_lines(self, text: str, mode: str | None = None) -> list[str]:
        pad = mode_pad(mode)
        width = _mode_width(self._line_width(), pad)
        inner = max(1, width - 6)
        build = mode == "build"
        prefix_color = self.theme.mode_label if build else self.theme.user
        border_color = self.theme.mode_border if build else self.theme.user_border
        label = f"│ {mode} › " if mode else "│ › "
        continuation = "│" + " " * (pad - 1)
        lines = []
        for index, chunk in enumerate(input_chunks(text, width)):
            prefix = label if index == 0 else continuation
            if not text:
                placeholder = "Введите сообщение…"[:inner]
                body = self._paint(placeholder, self.theme.muted)
                padding = " " * max(0, inner - display_width(placeholder))
            else:
                body = chunk
                padding = " " * max(0, inner - display_width(chunk))
            lines.append(
                self._paint(prefix, prefix_color)
                + body
                + padding
                + self._paint(" │", border_color)
            )
        return lines

    def input_block(self, text: str, mode: str | None = None) -> list[str]:
        width = self._line_width()
        body = self.input_lines(text, mode)
        build = mode == "build"
        border = self.theme.mode_border if build else self.theme.user_border
        top = self._top("Вы", border)
        bottom = self._bottom(border)
        return [top, *body, bottom]

    def input_cursor(
        self, text: str, pos: int, mode: str | None = None
    ) -> tuple[int, int]:
        pad = mode_pad(mode)
        row, column = input_cursor(
            text, pos, _mode_width(self._line_width(), pad), pad
        )
        return row + 1, column

    def clear_input(self, count: int, row: int = 0) -> str:
        if count <= 0:
            return ""
        out = ""
        if row > 0:
            out += f"\x1b[{row}A"
        for index in range(count):
            out += "\r\x1b[2K"
            if index < count - 1:
                out += "\x1b[1B"
        if count > 1:
            out += f"\x1b[{count - 1}A"
        out += "\r"
        return out

    def render_input(
        self, lines: list[str], row: int, col: int, previous: int, previous_row: int = 0
    ) -> str:
        out = self.clear_input(previous, previous_row)
        out += "\n".join(lines)
        up = len(lines) - 1 - row
        if up > 0:
            out += f"\x1b[{up}A"
        out += "\r"
        if col > 0:
            out += f"\x1b[{col}C"
        return out

    def stats(self, steps: int, tool_calls: int, reason: str) -> None:
        self.info(
            f"[шаги: {steps}, вызовы инструментов: {tool_calls}, причина: {reason}]"
        )


def make_ui(
    theme_name: str = "terminal",
    color_mode: str = "auto",
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    width: int | None = None,
    plain: bool | None = None,
) -> UI:
    output = sys.stdout if stream is None else stream
    errors = sys.stderr if err_stream is None else err_stream
    enabled = color_enabled(color_mode, output, env)
    if plain is None:
        plain = not bool(getattr(output, "isatty", lambda: False)())
    return UI(
        theme=get_theme(theme_name),
        color=enabled,
        truecolor=enabled and detect_truecolor(env),
        plain=plain,
        stream=output,
        err_stream=errors,
        width=width,
    )
