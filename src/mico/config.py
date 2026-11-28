from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .themes import DEFAULT_THEME, ThemeError, get_theme

DEFAULT_PROFILE = "ornith-35b"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_TEMPLATE_KWARGS = {"enable_thinking": False}
MODES = ("plan", "build")
DEFAULT_MODE = "plan"

_STRING_FIELDS = {"base_url", "model"}
_INT_FIELDS = {"context", "input_budget", "max_tokens", "max_steps"}
_FLOAT_FIELDS = {"temperature", "timeout_connect", "timeout_read"}
_ALLOWED_TOP_LEVEL = {"default_profile", "profiles", "session_dir", "theme", "mode", "web"}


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
class Config:
    default_profile: str
    session_dir: Path
    profiles: dict[str, Profile]
    theme: str = DEFAULT_THEME
    mode: str = DEFAULT_MODE
    web: bool = True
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
    elif explicit:
        raise ConfigError(f"Конфиг не найден: {source}")
    return Config(
        default_profile=default_profile,
        session_dir=session_dir,
        profiles=profiles,
        theme=theme,
        mode=mode,
        web=web,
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


_WEB_ENV_TRUE = {"1", "true", "yes", "on"}
_WEB_ENV_FALSE = {"0", "false", "no", "off"}


def select_web(config: Config, flag: bool | None = None) -> bool:
    if flag is not None:
        return flag
    env = os.environ.get("MICO_WEB")
    if env:
        normalized = env.strip().lower()
        if normalized in _WEB_ENV_TRUE:
            return True
        if normalized in _WEB_ENV_FALSE:
            return False
        raise ConfigError(
            "MICO_WEB должен быть 1/true/yes/on или 0/false/no/off"
        )
    return config.web
