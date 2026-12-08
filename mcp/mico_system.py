from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from .common import ToolError, ToolSpec, run_server
else:
    from common import ToolError, ToolSpec, run_server

VERSION = "0.1.0"
PROFILES = Path("/nix/var/nix/profiles")
CURRENT_SYSTEM = Path("/run/current-system")
SYSTEMCTL_TIMEOUT = 5.0
SYSTEMCTL_PROPERTIES = (
    "LoadState",
    "ActiveState",
    "SubState",
    "Description",
    "ActiveEnterTimestamp",
    "MainPID",
    "UnitFileState",
)
UNIT_PATTERN = re.compile(r"[A-Za-z0-9@_.:-]+")


@dataclass(frozen=True)
class Generation:
    number: int
    target: str
    created: float
    current: bool


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _parse_os_release(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _format_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{int(size)} B"


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes = remainder // 60
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def _cpu_info() -> tuple[str, int]:
    text = _read_text(Path("/proc/cpuinfo")) or ""
    model = ""
    for line in text.splitlines():
        if line.lower().startswith("model name"):
            _, _, value = line.partition(":")
            if value.strip():
                model = value.strip()
                break
    if not model:
        model = platform.processor() or "unknown"
    return model[:80], os.cpu_count() or 0


def _memory_info() -> tuple[int, int] | None:
    text = _read_text(Path("/proc/meminfo"))
    if not text:
        return None
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parts = value.strip().split()
        if parts and parts[0].isdigit():
            values[key.strip()] = int(parts[0]) * 1024
    total = values.get("MemTotal")
    if not total:
        return None
    available = values.get("MemAvailable", values.get("MemFree", total))
    return total, max(0, total - available)


def _uptime_seconds() -> float | None:
    text = _read_text(Path("/proc/uptime"))
    if not text:
        return None
    try:
        return float(text.split()[0])
    except (IndexError, ValueError):
        return None


def _nixos_version(current: Path = CURRENT_SYSTEM) -> str | None:
    version = _read_text(current / "nixos-version")
    if version and version.strip():
        return version.strip()
    release_text = _read_text(Path("/etc/os-release"))
    if not release_text:
        return None
    release = _parse_os_release(release_text)
    name = release.get("NAME", "")
    identifier = release.get("ID", "")
    if "nixos" not in name.lower() and "nixos" not in identifier.lower():
        return None
    return (
        release.get("VERSION_ID")
        or release.get("VERSION")
        or release.get("PRETTY_NAME")
    )


def generation_entries(
    profiles: Path = PROFILES,
    current: Path = CURRENT_SYSTEM,
) -> list[Generation]:
    try:
        current_target = current.resolve()
    except OSError:
        current_target = None
    entries: list[Generation] = []
    try:
        links = list(profiles.glob("system-*-link"))
    except OSError:
        links = []
    for link in links:
        match = re.fullmatch(r"system-(\d+)-link", link.name)
        if match is None:
            continue
        try:
            target = link.resolve()
            created = link.lstat().st_mtime
        except OSError:
            continue
        entries.append(
            Generation(
                number=int(match.group(1)),
                target=target.name,
                created=created,
                current=(
                    current_target is not None and target == current_target
                ),
            )
        )
    entries.sort(key=lambda entry: entry.number)
    return entries


def current_generation(
    profiles: Path = PROFILES,
    current: Path = CURRENT_SYSTEM,
) -> int | None:
    entries = generation_entries(profiles, current)
    if not entries:
        return None
    for entry in entries:
        if entry.current:
            return entry.number
    return entries[-1].number


def collect_generations(
    limit: int = 10,
    profiles: Path = PROFILES,
    current: Path = CURRENT_SYSTEM,
) -> str:
    entries = generation_entries(profiles, current)
    if not entries:
        raise ToolError("Поколения NixOS не найдены: нет system-*-link.")
    lines: list[str] = []
    for entry in entries[-limit:]:
        stamp = datetime.fromtimestamp(entry.created).strftime("%Y-%m-%d")
        mark = " *" if entry.current else ""
        lines.append(
            f"{entry.number}{mark}  {stamp}  {entry.target[:100]}"
        )
    return "\n".join(lines)


def system_info(arguments: dict[str, Any]) -> str:
    release_text = _read_text(Path("/etc/os-release")) or ""
    release = _parse_os_release(release_text)
    os_name = (
        release.get("PRETTY_NAME")
        or release.get("NAME")
        or platform.system()
    )
    cpu, cpus = _cpu_info()
    lines = [
        f"os: {os_name}",
        f"kernel: {platform.release()}",
        f"cpu: {cpu} ({cpus} cpus)",
    ]
    memory = _memory_info()
    if memory is not None:
        total, used = memory
        lines.append(
            f"memory: {_format_bytes(used)} used / "
            f"{_format_bytes(total)} total"
        )
    try:
        usage = shutil.disk_usage("/")
    except OSError:
        usage = None
    if usage is not None:
        percent = 100 * usage.used / usage.total if usage.total else 0
        lines.append(
            f"disk /: {_format_bytes(usage.used)} used / "
            f"{_format_bytes(usage.total)} total ({percent:.0f}%)"
        )
    uptime = _uptime_seconds()
    if uptime is not None:
        lines.append(f"uptime: {_format_duration(uptime)}")
    version = _nixos_version()
    if version:
        lines.append(f"nixos: {version}")
    generation = current_generation()
    if generation is not None:
        lines.append(f"generation: {generation}")
    return "\n".join(lines)


def _systemctl(*args: str) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["SYSTEMD_COLORS"] = "0"
    env["SYSTEMD_PAGER"] = ""
    try:
        result = subprocess.run(
            ["systemctl", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SYSTEMCTL_TIMEOUT,
            check=False,
            env=env,
        )
    except FileNotFoundError as error:
        raise ToolError(
            "systemctl не найден: сервер не видит systemd."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise ToolError(
            f"systemctl не ответил за {SYSTEMCTL_TIMEOUT:g} с."
        ) from error
    return result.returncode, result.stdout, result.stderr


def _systemctl_error(action: str, code: int, stderr: str) -> str:
    detail = " ".join(stderr.split())[:300]
    if detail:
        return f"{action}: код {code}: {detail}"
    return f"{action}: код {code}"


def _unit_name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError("Нужен параметр unit.")
    unit = value.strip()
    if UNIT_PATTERN.fullmatch(unit) is None:
        raise ToolError("Некорректное имя unit.")
    if "." not in unit:
        unit += ".service"
    return unit


def service_status(arguments: dict[str, Any]) -> str:
    unit = _unit_name(arguments.get("unit"))
    properties = ",".join(SYSTEMCTL_PROPERTIES)
    code, output, error = _systemctl(
        "show",
        unit,
        "--no-pager",
        f"--property={properties}",
    )
    if code != 0 and not output.strip():
        raise ToolError(_systemctl_error("systemctl show", code, error))
    values: dict[str, str] = {}
    for line in output.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    if values.get("LoadState") == "not-found":
        return f"unit: {unit}\nload: not-found"
    active = values.get("ActiveState", "unknown")
    sub = values.get("SubState", "")
    lines = [
        f"unit: {unit}",
        f"load: {values.get('LoadState', 'unknown')}",
        f"active: {active}" + (f" ({sub})" if sub else ""),
    ]
    for key, label in (
        ("UnitFileState", "file"),
        ("ActiveEnterTimestamp", "since"),
        ("MainPID", "pid"),
        ("Description", "description"),
    ):
        value = values.get(key, "")
        if value and not (key == "MainPID" and value == "0"):
            lines.append(f"{label}: {value[:200]}")
    return "\n".join(lines)


def failed_services(arguments: dict[str, Any]) -> str:
    code, output, error = _systemctl(
        "--failed",
        "--no-legend",
        "--no-pager",
        "--plain",
    )
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if code != 0 and not lines:
        raise ToolError(_systemctl_error("systemctl --failed", code, error))
    if not lines:
        return "failed: 0"
    result = [f"failed: {len(lines)}"]
    shown = lines[:20]
    result.extend(line[:160] for line in shown)
    if len(lines) > len(shown):
        result.append(f"... ещё {len(lines) - len(shown)}")
    return "\n".join(result)


def list_generations(arguments: dict[str, Any]) -> str:
    limit = arguments.get("limit", 10)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ToolError("limit должен быть целым числом.")
    if not 1 <= limit <= 100:
        raise ToolError("limit должен быть от 1 до 100.")
    return collect_generations(limit)


TOOLS = (
    ToolSpec(
        name="system_info",
        description=(
            "Compact read-only report about the local system: OS, kernel, "
            "CPU, memory, disk, uptime, NixOS version and generation."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=system_info,
    ),
    ToolSpec(
        name="service_status",
        description=(
            "Read-only status of a systemd unit. Accepts a unit name such as "
            "sshd or nginx.service. Does not use sudo."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "unit": {
                    "type": "string",
                    "description": "systemd unit name, e.g. sshd.service",
                }
            },
            "required": ["unit"],
            "additionalProperties": False,
        },
        handler=service_status,
    ),
    ToolSpec(
        name="failed_services",
        description="List failed systemd units. Read-only, no sudo.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=failed_services,
    ),
    ToolSpec(
        name="list_generations",
        description=(
            "List NixOS system generations from the system profile, newest "
            "last. The current generation is marked with *."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "how many latest generations to show",
                }
            },
            "additionalProperties": False,
        },
        handler=list_generations,
    ),
)


def main() -> int:
    return run_server("mico-system", VERSION, TOOLS)


if __name__ == "__main__":
    raise SystemExit(main())
