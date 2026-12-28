from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .themes import DEFAULT_THEME, ThemeError, get_theme

DEFAULT_PROFILE = "strata-qwen4"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_TEMPLATE_KWARGS = {"enable_thinking": False}
DEFAULT_AGENTS_MAX_BYTES = 4096
MODES = ("plan", "build")
MCP_TYPES = ("stdio", "http")
DEFAULT_MODE = "plan"

_STRING_FIELDS = {"base_url", "model"}
_INT_FIELDS = {"context", "input_budget", "max_tokens", "max_steps"}
_FLOAT_FIELDS = {"temperature", "timeout_connect", "timeout_read"}
_ALLOWED_TOP_LEVEL = {
    "default_profile",
    "profiles",
    "session_dir",
    "theme",
    "mode",
    "web",
    "agents",
    "ssh",
    "mcp",
}
_AGENT_FIELDS = {"enabled", "max_bytes"}
_SSH_FIELDS = {"enabled", "hosts", "connect_timeout", "command_timeout"}
_SSH_HOST_FIELDS = {"target", "port", "identity", "roots", "read_roots", "write_roots"}
_MCP_FIELDS = {
    "type",
    "command",
    "url",
    "headers",
    "enabled",
    "read_only",
    "tools",
    "timeout",
    "allow_insecure",
}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Profile:
    name: str
    base_url: str = DEFAULT_BASE_URL
    model: str = "auto"
    context: int = 16384
    input_budget: int = 11000
    max_tokens: int = 1536
    max_steps: int = 8
    temperature: float = 0.3
    timeout_connect: float = 10.0
    timeout_read: float = 600.0
    template_kwargs: dict = field(default_factory=lambda: dict(DEFAULT_TEMPLATE_KWARGS))


@dataclass(frozen=True)
class AgentSettings:
    enabled: bool = True
    max_bytes: int = DEFAULT_AGENTS_MAX_BYTES


@dataclass(frozen=True)
class SSHHost:
    target: str
    port: int = 22
    identity: str | None = None
    roots: tuple[str, ...] = ()
    read_roots: tuple[str, ...] | None = None
    write_roots: tuple[str, ...] | None = None

    @property
    def effective_read_roots(self) -> tuple[str, ...]:
        return self.roots if self.read_roots is None else self.read_roots

    @property
    def effective_write_roots(self) -> tuple[str, ...]:
        return self.roots if self.write_roots is None else self.write_roots


@dataclass(frozen=True)
class SSHSettings:
    enabled: bool = False
    hosts: dict[str, SSHHost] = field(default_factory=dict)
    connect_timeout: float = 10.0
    command_timeout: float = 60.0


@dataclass(frozen=True)
class MCPServer:
    name: str
    type: str = "stdio"
    command: tuple[str, ...] = ()
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    read_only: bool = False
    tools: tuple[str, ...] = ()
    timeout: float = 60.0
    allow_insecure: bool = False


@dataclass(frozen=True)
class Config:
    default_profile: str
    session_dir: Path
    profiles: dict[str, Profile]
    theme: str = DEFAULT_THEME
    mode: str = DEFAULT_MODE
    web: bool = True
    agents: AgentSettings = field(default_factory=AgentSettings)
    ssh: SSHSettings = field(default_factory=SSHSettings)
    mcp: dict[str, MCPServer] = field(default_factory=dict)
    source: Path | None = None


def default_profiles() -> dict[str, Profile]:
    return {
        "ornith-35b": Profile(name="ornith-35b"),
        "qwen35-9b": Profile(
            name="qwen35-9b",
            max_tokens=1024,
            timeout_read=300.0,
        ),
        "qwen3-coder-30b": Profile(name="qwen3-coder-30b"),
        "qwen36-35b": Profile(name="qwen36-35b"),
        "inkling-mini": Profile(
            name="inkling-mini",
            # reasoning_effort нужен шаблону Inkling, enable_thinking — остальным
            # (Inkling его игнорирует, Qwen без него включил бы thinking).
            template_kwargs={"reasoning_effort": 0.0, "enable_thinking": False},
        ),
        "strata-qwen4": Profile(
            name="strata-qwen4",
            base_url="http://127.0.0.1:8080/v1",
            context=65536,
            input_budget=40000,
            max_tokens=4096,
            template_kwargs={"enable_thinking": False},
        ),
    }


def config_path() -> Path:
    env = os.environ.get("MICO_CONFIG")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / "mico" / "config.json"


def state_dir() -> Path:
    env = os.environ.get("MICO_STATE_DIR")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / "mico"


def _checked_mode(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} должен быть непустой строкой")
    mode = value.strip()
    if mode not in MODES:
        raise ConfigError(
            f"Неизвестный режим «{mode}». Доступны: {', '.join(MODES)}"
        )
    return mode


def _checked_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} должен быть true или false")
    return value


def _checked_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} должен быть целым числом")
    return value


def _checked_positive_int(value: object, label: str) -> int:
    number = _checked_int(value, label)
    if number <= 0:
        raise ConfigError(f"{label} должен быть больше нуля")
    return number


def _checked_positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} должен быть числом")
    number = float(value)
    if number <= 0:
        raise ConfigError(f"{label} должен быть больше нуля")
    return number


def _checked_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} должен быть непустой строкой")
    return value.strip()


def _checked_name(value: object, label: str) -> str:
    text = _checked_string(value, label)
    if any(char.isspace() or ord(char) < 32 for char in text):
        raise ConfigError(
            f"{label} не должен содержать пробелов и управляющих символов"
        )
    return text


def _checked_roots(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{label} должен быть списком")
    roots: list[str] = []
    for index, item in enumerate(value):
        root = _checked_string(item, f"{label}[{index}]")
        if not root.startswith("/"):
            raise ConfigError(f"{label}[{index}] должен быть абсолютным путём")
        roots.append(root)
    return tuple(roots)


def _agents_from_dict(raw: object, label: str) -> AgentSettings:
    if isinstance(raw, bool):
        return AgentSettings(enabled=raw)
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} должен быть true/false или объектом")
    unknown = set(raw) - _AGENT_FIELDS
    if unknown:
        raise ConfigError(
            f"{label}: неизвестные поля: {', '.join(sorted(unknown))}"
        )
    enabled = _checked_bool(raw.get("enabled", True), f"{label}.enabled")
    max_bytes = _checked_positive_int(
        raw.get("max_bytes", DEFAULT_AGENTS_MAX_BYTES), f"{label}.max_bytes"
    )
    return AgentSettings(enabled=enabled, max_bytes=max_bytes)


def _ssh_host_from_dict(raw: object, label: str) -> SSHHost:
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} должен быть объектом")
    unknown = set(raw) - _SSH_HOST_FIELDS
    if unknown:
        raise ConfigError(
            f"{label}: неизвестные поля: {', '.join(sorted(unknown))}"
        )
    target = _checked_string(raw.get("target"), f"{label}.target")
    if target.startswith("-") or any(char.isspace() for char in target):
        raise ConfigError(
            f"{label}.target не должен начинаться с дефиса и содержать пробелы"
        )
    port = _checked_int(raw.get("port", 22), f"{label}.port")
    if not 1 <= port <= 65535:
        raise ConfigError(f"{label}.port должен быть от 1 до 65535")
    identity_raw = raw.get("identity")
    identity = None
    if identity_raw is not None:
        identity = _checked_string(identity_raw, f"{label}.identity")
    roots = _checked_roots(raw.get("roots", []), f"{label}.roots")
    read_roots = (
        _checked_roots(raw["read_roots"], f"{label}.read_roots")
        if "read_roots" in raw
        else None
    )
    write_roots = (
        _checked_roots(raw["write_roots"], f"{label}.write_roots")
        if "write_roots" in raw
        else None
    )
    return SSHHost(
        target=target,
        port=port,
        identity=identity,
        roots=roots,
        read_roots=read_roots,
        write_roots=write_roots,
    )


def _ssh_from_dict(raw: object, label: str) -> SSHSettings:
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} должен быть объектом")
    unknown = set(raw) - _SSH_FIELDS
    if unknown:
        raise ConfigError(
            f"{label}: неизвестные поля: {', '.join(sorted(unknown))}"
        )
    enabled = _checked_bool(raw.get("enabled", False), f"{label}.enabled")
    hosts_raw = raw.get("hosts", {})
    if not isinstance(hosts_raw, dict):
        raise ConfigError(f"{label}.hosts должен быть объектом")
    hosts: dict[str, SSHHost] = {}
    for name, host_raw in hosts_raw.items():
        clean = _checked_name(name, f"{label}.hosts: имя хоста")
        hosts[clean] = _ssh_host_from_dict(host_raw, f"{label}.hosts.{clean}")
    connect_timeout = _checked_positive_number(
        raw.get("connect_timeout", 10.0), f"{label}.connect_timeout"
    )
    command_timeout = _checked_positive_number(
        raw.get("command_timeout", 60.0), f"{label}.command_timeout"
    )
    return SSHSettings(
        enabled=enabled,
        hosts=hosts,
        connect_timeout=connect_timeout,
        command_timeout=command_timeout,
    )


def _mcp_server_from_dict(name: str, raw: object, label: str) -> MCPServer:
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} должен быть объектом")
    unknown = set(raw) - _MCP_FIELDS
    if unknown:
        raise ConfigError(
            f"{label}: неизвестные поля: {', '.join(sorted(unknown))}"
        )
    mcp_type = raw.get("type")
    if mcp_type is None:
        if "command" in raw and "url" not in raw:
            mcp_type = "stdio"
        elif "url" in raw and "command" not in raw:
            mcp_type = "http"
        else:
            raise ConfigError(f"{label}: укажи type: stdio или http")
    mcp_type = _checked_string(mcp_type, f"{label}.type")
    if mcp_type not in MCP_TYPES:
        raise ConfigError(
            f"{label}.type должен быть одним из: {', '.join(MCP_TYPES)}"
        )
    command: tuple[str, ...] = ()
    if "command" in raw:
        raw_command = raw["command"]
        if not isinstance(raw_command, list) or not raw_command:
            raise ConfigError(f"{label}.command должен быть непустым списком")
        command = tuple(
            _checked_string(item, f"{label}.command[{index}]")
            for index, item in enumerate(raw_command)
        )
    url: str | None = None
    if "url" in raw:
        url = _checked_string(raw["url"], f"{label}.url")
        if not url.startswith(("http://", "https://")):
            raise ConfigError(
                f"{label}.url должен начинаться с http:// или https://"
            )
    headers: dict[str, str] = {}
    if "headers" in raw:
        raw_headers = raw["headers"]
        if not isinstance(raw_headers, dict):
            raise ConfigError(f"{label}.headers должен быть объектом")
        for key, value in raw_headers.items():
            header = _checked_string(key, f"{label}.headers: имя")
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"{label}.headers.{header} должен быть непустой строкой"
                )
            headers[header] = value
    enabled = _checked_bool(raw.get("enabled", True), f"{label}.enabled")
    read_only = _checked_bool(raw.get("read_only", False), f"{label}.read_only")
    tools: tuple[str, ...] = ()
    if "tools" in raw:
        raw_tools = raw["tools"]
        if not isinstance(raw_tools, list):
            raise ConfigError(f"{label}.tools должен быть списком")
        tools = tuple(
            _checked_string(item, f"{label}.tools[{index}]")
            for index, item in enumerate(raw_tools)
        )
    timeout = _checked_positive_number(raw.get("timeout", 60.0), f"{label}.timeout")
    allow_insecure = _checked_bool(
        raw.get("allow_insecure", False), f"{label}.allow_insecure"
    )
    if mcp_type == "stdio":
        if not command:
            raise ConfigError(f"{label}: для stdio нужен command")
        if url is not None:
            raise ConfigError(f"{label}: для stdio не нужен url")
        if headers:
            raise ConfigError(f"{label}: headers поддерживаются только для http")
    else:
        if not url:
            raise ConfigError(f"{label}: для http нужен url")
        if command:
            raise ConfigError(f"{label}: для http не нужен command")
    return MCPServer(
        name=name,
        type=mcp_type,
        command=command,
        url=url,
        headers=headers,
        enabled=enabled,
        read_only=read_only,
        tools=tools,
        timeout=timeout,
        allow_insecure=allow_insecure,
    )


def _mcp_from_dict(raw: object, label: str) -> dict[str, MCPServer]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} должен быть объектом")
    servers: dict[str, MCPServer] = {}
    for name, server_raw in raw.items():
        clean = _checked_name(name, f"{label}: имя сервера")
        servers[clean] = _mcp_server_from_dict(
            clean, server_raw, f"{label}.{clean}"
        )
    return servers


def _validate_profile(profile: Profile) -> None:
    label = f"Профиль «{profile.name}»"
    if not profile.base_url or not profile.base_url.startswith(("http://", "https://")):
        raise ConfigError(f"{label}: base_url должен начинаться с http:// или https://")
    if not profile.model:
        raise ConfigError(f"{label}: model не может быть пустым")
    for key in ("context", "input_budget", "max_tokens", "max_steps"):
        value = getattr(profile, key)
        if value <= 0:
            raise ConfigError(f"{label}: {key} должен быть больше нуля")
    if profile.input_budget >= profile.context:
        raise ConfigError(
            f"{label}: input_budget ({profile.input_budget}) должен быть меньше context ({profile.context})"
        )
    if profile.input_budget + profile.max_tokens >= profile.context:
        raise ConfigError(
            f"{label}: input_budget + max_tokens должны быть меньше context ({profile.context})"
        )
    if profile.temperature < 0:
        raise ConfigError(f"{label}: temperature не может быть отрицательным")
    for key in ("timeout_connect", "timeout_read"):
        if getattr(profile, key) <= 0:
            raise ConfigError(f"{label}: {key} должен быть больше нуля")


def _profile_from_dict(name: str, raw: object, base: Profile) -> Profile:
    if not isinstance(raw, dict):
        raise ConfigError(f"Профиль «{name}» должен быть объектом JSON")
    allowed = {f.name for f in fields(Profile)} - {"name"}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(
            f"Профиль «{name}»: неизвестные поля: {', '.join(sorted(unknown))}"
        )
    values: dict = {"name": name}
    for key, value in raw.items():
        if key in _STRING_FIELDS:
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"Профиль «{name}»: {key} должен быть непустой строкой"
                )
            values[key] = value.strip()
        elif key in _INT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"Профиль «{name}»: {key} должен быть целым числом")
            values[key] = value
        elif key in _FLOAT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"Профиль «{name}»: {key} должен быть числом")
            values[key] = float(value)
        elif key == "template_kwargs":
            if not isinstance(value, dict):
                raise ConfigError(
                    f"Профиль «{name}»: template_kwargs должен быть объектом"
                )
            merged = dict(base.template_kwargs)
            merged.update(value)
            values[key] = merged
    profile = replace(base, **values)
    profile = replace(profile, base_url=profile.base_url.rstrip("/"))
    _validate_profile(profile)
    return profile


def load_config(path: Path | None = None) -> Config:
    explicit = path is not None
    source = Path(path).expanduser() if explicit else config_path()
    profiles = default_profiles()
    default_profile = DEFAULT_PROFILE
    theme = DEFAULT_THEME
    mode = DEFAULT_MODE
    web = True
    agents = AgentSettings()
    ssh_settings = SSHSettings()
    mcp_servers: dict[str, MCPServer] = {}
    session_dir = state_dir() / "sessions"
    exists = source.exists()
    if exists:
        try:
            data = json.loads(source.read_text())
        except OSError as error:
            raise ConfigError(f"Не могу прочитать конфиг {source}: {error}") from error
        except json.JSONDecodeError as error:
            raise ConfigError(f"Конфиг {source}: невалидный JSON: {error}") from error
        if not isinstance(data, dict):
            raise ConfigError(f"Конфиг {source}: ожидался объект JSON")
        unknown = set(data) - _ALLOWED_TOP_LEVEL
        if unknown:
            raise ConfigError(
                f"Конфиг {source}: неизвестные поля: {', '.join(sorted(unknown))}"
            )
        raw_profiles = data.get("profiles", {})
        if not isinstance(raw_profiles, dict):
            raise ConfigError(f"Конфиг {source}: profiles должен быть объектом")
        for name, raw in raw_profiles.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(
                    f"Конфиг {source}: имя профиля должно быть непустой строкой"
                )
            name = name.strip()
            base = profiles.get(name, Profile(name=name))
            profiles[name] = _profile_from_dict(name, raw, base)
        if "default_profile" in data:
            default_profile = data["default_profile"]
            if not isinstance(default_profile, str) or not default_profile:
                raise ConfigError(
                    f"Конфиг {source}: default_profile должен быть строкой"
                )
            if default_profile not in profiles:
                raise ConfigError(
                    f"Конфиг {source}: профиль по умолчанию не найден: {default_profile}"
                )
        if "session_dir" in data:
            raw_dir = data["session_dir"]
            if not isinstance(raw_dir, str) or not raw_dir.strip():
                raise ConfigError(f"Конфиг {source}: session_dir должен быть строкой")
            session_dir = Path(raw_dir).expanduser()
        if "theme" in data:
            theme = data["theme"]
            if not isinstance(theme, str) or not theme.strip():
                raise ConfigError(
                    f"Конфиг {source}: theme должен быть непустой строкой"
                )
            theme = theme.strip()
            try:
                get_theme(theme)
            except ThemeError as error:
                raise ConfigError(f"Конфиг {source}: {error}") from error
        if "mode" in data:
            mode = _checked_mode(data["mode"], f"Конфиг {source}: mode")
        if "web" in data:
            raw_web = data["web"]
            if not isinstance(raw_web, bool):
                raise ConfigError(f"Конфиг {source}: web должен быть true или false")
            web = raw_web
        if "agents" in data:
            agents = _agents_from_dict(data["agents"], f"Конфиг {source}: agents")
        if "ssh" in data:
            ssh_settings = _ssh_from_dict(data["ssh"], f"Конфиг {source}: ssh")
        if "mcp" in data:
            mcp_servers = _mcp_from_dict(data["mcp"], f"Конфиг {source}: mcp")
    elif explicit:
        raise ConfigError(f"Конфиг не найден: {source}")
    return Config(
        default_profile=default_profile,
        session_dir=session_dir,
        profiles=profiles,
        theme=theme,
        mode=mode,
        web=web,
        agents=agents,
        ssh=ssh_settings,
        mcp=mcp_servers,
        source=source if exists else None,
    )


def select_profile(
    config: Config,
    name: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> Profile:
    profile_name = name or os.environ.get("MICO_PROFILE") or config.default_profile
    profile = config.profiles.get(profile_name)
    if profile is None:
        available = ", ".join(sorted(config.profiles))
        raise ConfigError(
            f"Неизвестный профиль «{profile_name}». Доступны: {available}"
        )
    updates: dict = {}
    env_base_url = os.environ.get("MICO_BASE_URL")
    env_model = os.environ.get("MICO_MODEL")
    if env_base_url:
        updates["base_url"] = env_base_url
    if env_model:
        updates["model"] = env_model
    if base_url:
        updates["base_url"] = base_url
    if model:
        updates["model"] = model
    if updates:
        profile = replace(profile, **updates)
    profile = replace(profile, base_url=profile.base_url.rstrip("/"))
    _validate_profile(profile)
    return profile


def select_theme(config: Config, name: str | None = None) -> str:
    theme_name = name or os.environ.get("MICO_THEME") or config.theme
    try:
        get_theme(theme_name)
    except ThemeError as error:
        raise ConfigError(str(error)) from error
    return theme_name


def select_mode(config: Config, name: str | None = None) -> str:
    mode = name or os.environ.get("MICO_MODE") or config.mode
    return _checked_mode(mode, "Режим")


_ENV_TRUE = {"1", "true", "yes", "on"}
_ENV_FALSE = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> bool:
    env = os.environ.get(name)
    if not env:
        return default
    normalized = env.strip().lower()
    if normalized in _ENV_TRUE:
        return True
    if normalized in _ENV_FALSE:
        return False
    raise ConfigError(
        f"{name} должен быть 1/true/yes/on или 0/false/no/off"
    )


def select_web(config: Config, flag: bool | None = None) -> bool:
    if flag is not None:
        return flag
    return _env_bool("MICO_WEB", config.web)


def select_agents(config: Config, flag: bool | None = None) -> bool:
    if flag is not None:
        return flag
    return _env_bool("MICO_AGENTS", config.agents.enabled)


def select_ssh(config: Config, flag: bool | None = None) -> SSHSettings:
    if flag is not None:
        enabled = flag
    else:
        enabled = _env_bool("MICO_SSH", config.ssh.enabled)
    return replace(config.ssh, enabled=enabled)


def select_mcp(
    config: Config,
    flag: bool | None = None,
    project_mcp: bool = False,
) -> dict[str, MCPServer]:
    if flag is not None:
        enabled = flag
    else:
        env = os.environ.get("MICO_MCP")
        enabled = _env_bool("MICO_MCP", False) if env else project_mcp
    if not enabled:
        return {}
    return {
        name: server for name, server in config.mcp.items() if server.enabled
    }
