from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_AGENTS_MAX_BYTES


@dataclass(frozen=True)
class AgentRules:
    text: str
    warnings: tuple[str, ...] = ()


def agent_paths(
    workspace: Path,
    home: Path | None = None,
) -> list[tuple[str, Path]]:
    base = home if home is not None else Path.home()
    return [
        ("глобальные", base / ".config" / "mico" / "mico-agents.md"),
        ("проект", workspace / "mico-agents.md"),
    ]


def _read_rules(path: Path, label: str, max_bytes: int) -> tuple[str, str]:
    if not path.is_file():
        return "", ""
    try:
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except OSError as error:
        return "", f"Внимание: не могу прочитать правила ({label}): {error}"
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace").strip()
    warning = ""
    if truncated:
        warning = f"Внимание: правила ({label}) обрезаны до {max_bytes} байт."
    return text, warning


def load_agents(
    workspace: Path,
    max_bytes: int = DEFAULT_AGENTS_MAX_BYTES,
    home: Path | None = None,
) -> AgentRules:
    parts: list[str] = []
    warnings: list[str] = []
    for label, path in agent_paths(workspace, home):
        text, warning = _read_rules(path, label, max_bytes)
        if text:
            parts.append(f"Правила ({label}):\n{text}")
        if warning:
            warnings.append(warning)
    return AgentRules("\n\n".join(parts), tuple(warnings))
