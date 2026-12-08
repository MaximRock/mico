from __future__ import annotations

import copy
import ipaddress
import json
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests

from . import __version__
from .config import MCPServer
from .tools import Tool, ToolError, schema_tokens, truncate_output

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_MAX_TOOLS = 6
MCP_DESCRIPTION_LIMIT = 300
MCP_SCHEMA_STRING_LIMIT = 200
MCP_OUTPUT_LIMIT = 12000
MCP_STDERR_LINES = 20
MCP_MAX_PAGES = 20
MCP_BUDGET_SHARE = 0.25
MCP_HTTP_ERROR_LIMIT = 300
MCP_HTTP_DELETE_TIMEOUT = 2.0
PROJECT_MCP_PATH = Path(".mico") / "mcp.json"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPError(Exception):
    """Ошибка MCP-сервера или его ответа."""


@dataclass(frozen=True)
class MCPSelection:
    """Выбор серверов и инструментов из проекта."""

    servers: tuple[str, ...] | None = None
    tools: dict[str, tuple[str, ...]] = field(default_factory=dict)
    any_tools: tuple[str, ...] | None = None
    warnings: tuple[str, ...] = ()


def _checked_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MCPError(f"{label} должен быть непустой строкой")
    return value.strip()


def _name_list(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise MCPError(f"{label} должен быть списком имён")
    names: list[str] = []
    for index, item in enumerate(value):
        name = _checked_name(item, f"{label}[{index}]")
        if name not in names:
            names.append(name)
    return tuple(names)


def _reject_remote_fields(value: object, path: str = "конфиг") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"command", "url", "headers", "allow_insecure"}:
                raise MCPError(
                    f"Проектный MCP-конфиг не должен объявлять {key}."
                )
            _reject_remote_fields(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_remote_fields(item, f"{path}[{index}]")


def load_project_mcp(workspace: Path) -> MCPSelection:
    """Прочитать .mico/mcp.json: только выбор серверов и инструментов."""

    path = Path(workspace) / PROJECT_MCP_PATH
    if not path.exists():
        return MCPSelection()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise MCPError(f"Не могу прочитать {path}: {error}") from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise MCPError(f"{path}: невалидный JSON: {error}") from error
    if not isinstance(data, dict):
        raise MCPError(f"{path}: ожидался объект JSON")
    _reject_remote_fields(data)

    warnings: list[str] = []
    servers: tuple[str, ...] | None = None
    tools: dict[str, tuple[str, ...]] = {}

    if "servers" in data:
        raw_servers = data["servers"]
        if isinstance(raw_servers, list):
            servers = _name_list(raw_servers, f"{path}: servers")
        elif isinstance(raw_servers, dict):
            selected: list[str] = []
            for raw_name, raw_value in raw_servers.items():
                name = _checked_name(raw_name, f"{path}: имя сервера")
                if raw_value is False:
                    continue
                if raw_value is True or raw_value is None:
                    selected.append(name)
                    continue
                if isinstance(raw_value, list):
                    selected.append(name)
                    tools[name] = _name_list(
                        raw_value, f"{path}: servers.{name}"
                    )
                    continue
                if isinstance(raw_value, dict):
                    unknown = set(raw_value) - {"tools", "enabled"}
                    if unknown:
                        raise MCPError(
                            f"{path}: servers.{name}: неизвестные поля: "
                            f"{', '.join(sorted(unknown))}"
                        )
                    enabled = raw_value.get("enabled", True)
                    if not isinstance(enabled, bool):
                        raise MCPError(
                            f"{path}: servers.{name}.enabled должен быть "
                            "true или false"
                        )
                    if not enabled:
                        continue
                    selected.append(name)
                    if "tools" in raw_value:
                        tools[name] = _name_list(
                            raw_value["tools"], f"{path}: servers.{name}.tools"
                        )
                    continue
                raise MCPError(
                    f"{path}: servers.{name} должен быть true/false, "
                    "списком инструментов или объектом"
                )
            servers = tuple(dict.fromkeys(selected))
        else:
            raise MCPError(f"{path}: servers должен быть списком или объектом")

    any_tools: tuple[str, ...] | None = None
    if "tools" in data:
        raw_tools = data["tools"]
        if isinstance(raw_tools, list):
            any_tools = _name_list(raw_tools, f"{path}: tools")
        elif isinstance(raw_tools, dict):
            for raw_name, raw_value in raw_tools.items():
                name = _checked_name(raw_name, f"{path}: имя сервера")
                names = _name_list(raw_value, f"{path}: tools.{name}")
                if name in tools:
                    old = set(tools[name])
                    tools[name] = tuple(item for item in names if item in old)
                else:
                    tools[name] = names
        else:
            raise MCPError(f"{path}: tools должен быть списком или объектом")

    unknown = set(data) - {"servers", "tools"}
    if unknown:
        warnings.append(
            f"Внимание: {path}: неизвестные поля: {', '.join(sorted(unknown))}."
        )
    return MCPSelection(
        servers=servers,
        tools=tools,
        any_tools=any_tools,
        warnings=tuple(warnings),
    )


def mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Имя инструмента в реестре mico: mcp_<server>_<tool>."""

    server = re.sub(r"[^A-Za-z0-9_-]+", "_", server_name).strip("_") or "server"
    tool = re.sub(r"[^A-Za-z0-9_-]+", "_", tool_name).strip("_") or "tool"
    if tool == server or tool.startswith(server + "_"):
        name = f"mcp_{tool}"
    else:
        name = f"mcp_{server}_{tool}"
    return name[:64]


def _trim_text(value: str, limit: int = MCP_DESCRIPTION_LIMIT) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "…"


def _trim_schema(value: object, key: str = "") -> object:
    if isinstance(value, dict):
        return {
            name: _trim_schema(item, str(name))
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [_trim_schema(item, key) for item in value]
    if isinstance(value, str) and key in {"description", "title"}:
        return _trim_text(value, MCP_SCHEMA_STRING_LIMIT)
    return value


def _format_error(error: object) -> str:
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        return json.dumps(error, ensure_ascii=False)
    return str(error)


def _format_content(result: dict) -> str:
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            if item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif item.get("type") == "resource":
                resource = item.get("resource")
                if isinstance(resource, dict):
                    text = resource.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                    else:
                        parts.append(json.dumps(resource, ensure_ascii=False))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    if not parts and "structuredContent" in result:
        parts.append(
            json.dumps(result["structuredContent"], ensure_ascii=False)
        )
    text = "\n".join(part for part in parts if part).strip()
    return truncate_output(text or "(пусто)", MCP_OUTPUT_LIMIT)


def _safe_url(url: str) -> str:
    """URL для сообщений об ошибке: без query, fragment и пароля."""

    parsed = urlparse(url)
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def check_http_url(url: str, allow_insecure: bool = False) -> None:
    """HTTPS или localhost; HTTP наружу — только с allow_insecure."""

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise MCPError("URL MCP должен начинаться с http:// или https://")
    if parsed.scheme == "https" or allow_insecure:
        return
    host = parsed.hostname
    if host == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise MCPError(
        f"HTTP без TLS разрешён только для localhost: {_safe_url(url)}. "
        "Добавь \"allow_insecure\": true, если доверяешь сети."
    )


def _resolve_headers(
    server: MCPServer,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Подставить ${ENV_VAR} в заголовки, не раскрывая значения в ошибках."""

    resolved: dict[str, str] = {}
    secrets: list[str] = []

    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        secret = os.environ.get(variable)
        if not secret:
            raise MCPError(
                f"MCP «{server.name}»: не задана переменная окружения "
                f"{variable} для заголовка {header}"
            )
        secrets.append(secret)
        return secret

    for header, value in server.headers.items():
        resolved[header] = _ENV_PATTERN.sub(replace, value)
    return resolved, tuple(secrets)


def _redact(text: str, values: tuple[str, ...]) -> str:
    for value in values:
        if len(value) >= 4 and value in text:
            text = text.replace(value, "***")
    return text


class MCPClient:
    """Один MCP-сервер: JSON-RPC через stdio или Streamable HTTP."""

    def __init__(
        self,
        server: MCPServer,
        cwd: Path | None = None,
    ) -> None:
        self.server = server
        self.cwd = Path(cwd) if cwd is not None else None
        self.process: subprocess.Popen | None = None
        self._messages: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=MCP_STDERR_LINES)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._request_id = 0
        self._closed = False
        self._started = False
        self.protocol_version = MCP_PROTOCOL_VERSION
        self.session_id: str | None = None
        self._headers: dict[str, str] = {}
        self._secrets: tuple[str, ...] = ()
        self._http: requests.Session | None = None
        self._http_lock = threading.Lock()

    def start(self) -> None:
        if self._closed:
            raise MCPError(f"MCP «{self.server.name}» уже закрыт")
        if self._started:
            return
        if self.server.type == "http":
            self._start_http()
        elif self.server.type == "stdio":
            self._start_stdio()
        else:
            raise MCPError(
                f"MCP «{self.server.name}»: неизвестный тип {self.server.type}"
            )

    def _start_stdio(self) -> None:
        if not self.server.command:
            raise MCPError(f"MCP «{self.server.name}»: пустой command")
        try:
            self.process = subprocess.Popen(
                list(self.server.command),
                cwd=str(self.cwd) if self.cwd is not None else None,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise MCPError(
                f"MCP «{self.server.name}»: не могу запустить: {error}"
            ) from error
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            name=f"mcp-{self.server.name}-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            name=f"mcp-{self.server.name}-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        self._started = True
        try:
            self.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "mico",
                        "version": __version__,
                    },
                },
            )
            self.notify("notifications/initialized")
        except Exception:
            self.close()
            raise

    def _start_http(self) -> None:
        if not self.server.url:
            raise MCPError(f"MCP «{self.server.name}»: пустой url")
        check_http_url(self.server.url, self.server.allow_insecure)
        self._headers, self._secrets = _resolve_headers(self.server)
        self._http = requests.Session()
        self._started = True
        try:
            result = self.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "mico",
                        "version": __version__,
                    },
                },
            )
            version = result.get("protocolVersion")
            if isinstance(version, str) and version.strip():
                self.protocol_version = version.strip()
            self.notify("notifications/initialized")
        except Exception:
            self.close()
            raise

    def _http_headers(self) -> dict[str, str]:
        headers = dict(self._headers)
        headers["Accept"] = "application/json, text/event-stream"
        headers["Content-Type"] = "application/json"
        headers["MCP-Protocol-Version"] = self.protocol_version
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _http_text(self, response: requests.Response) -> str:
        try:
            data = response.raw.read(
                MCP_HTTP_ERROR_LIMIT + 1, decode_content=True
            )
        except (OSError, ValueError):
            data = b""
        try:
            text = data.decode(
                response.encoding or "utf-8", errors="replace"
            )
        except LookupError:
            text = data.decode("utf-8", errors="replace")
        values = tuple(self._headers.values()) + self._secrets
        parts = tuple(
            part
            for value in values
            for part in value.replace(",", " ").split()
            if len(part) >= 8
        )
        text = _redact(text.strip(), values + parts)
        return truncate_output(text, MCP_HTTP_ERROR_LIMIT) if text else "(пусто)"

    def _http_post(
        self,
        message: dict,
        request_id: int | None,
    ) -> dict | None:
        session = self._http
        if session is None or self._closed or not self.server.url:
            raise self._error("сервер не запущен")
        try:
            response = session.post(
                self.server.url,
                json=message,
                headers=self._http_headers(),
                timeout=self.server.timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout as error:
            raise self._error(
                f"таймаут HTTP-запроса (>{self.server.timeout:g} с)"
            ) from error
        except (requests.RequestException, UnicodeError, ValueError) as error:
            raise self._error(
                "не могу подключиться к "
                f"{_safe_url(self.server.url)}"
            ) from error

        with response:
            session_id = response.headers.get("Mcp-Session-Id")
            if session_id:
                self.session_id = session_id
            status = response.status_code
            if 300 <= status < 400:
                raise self._error(
                    f"HTTP {status}: перенаправление запрещено"
                )
            if status >= 400:
                raise self._error(
                    f"HTTP {status}: {self._http_text(response)}"
                )
            if request_id is None:
                return None
            content_type = response.headers.get("Content-Type", "")
            if content_type.split(";", 1)[0].strip().lower() == "text/event-stream":
                return self._read_sse(response, request_id)
            try:
                text = response.text
            except requests.RequestException as error:
                raise self._error("не могу прочитать ответ") from error
            if not text.strip():
                raise self._error("пустой ответ на запрос")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as error:
                raise self._error(f"ответ не JSON: {error}") from error
            result = self._match(payload, request_id)
            if result is None:
                raise self._error("ответ не содержит результата запроса")
            return result

    def _match(
        self,
        payload: object,
        request_id: int,
        required: bool = True,
    ) -> dict | None:
        messages = payload if isinstance(payload, list) else [payload]
        for message in messages:
            if not isinstance(message, dict) or message.get("id") != request_id:
                continue
            if "error" in message:
                raise self._error(_format_error(message["error"]))
            result = message.get("result", {})
            if not isinstance(result, dict):
                raise self._error("ответ result должен быть объектом")
            return result
        if required:
            raise self._error("ответ не содержит результата запроса")
        return None

    def _read_sse(
        self,
        response: requests.Response,
        request_id: int,
    ) -> dict:
        deadline = time.monotonic() + self.server.timeout
        data_lines: list[str] = []
        try:
            for raw_line in response.iter_lines(decode_unicode=False):
                if time.monotonic() > deadline:
                    raise self._error(
                        f"таймаут SSE (>{self.server.timeout:g} с)"
                    )
                if raw_line is None:
                    continue
                line = raw_line.decode("utf-8", errors="replace")
                if line == "":
                    if not data_lines:
                        continue
                    payload = "\n".join(data_lines)
                    data_lines = []
                    try:
                        message = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    result = self._match(
                        message, request_id, required=False
                    )
                    if result is not None:
                        return result
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    value = line[5:]
                    if value.startswith(" "):
                        value = value[1:]
                    data_lines.append(value)
        except requests.RequestException as error:
            raise self._error("не могу прочитать SSE-ответ") from error
        raise self._error("SSE завершился без ответа")

    def _http_notify(self, method: str, params: dict | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        with self._http_lock:
            self._http_post(message, None)

    def _http_request(self, method: str, params: dict | None = None) -> dict:
        with self._id_lock:
            self._request_id += 1
            request_id = self._request_id
        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            message["params"] = params
        with self._http_lock:
            result = self._http_post(message, request_id)
        if result is None:
            raise self._error("пустой ответ на запрос")
        return result

    def _read_stdout(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            self._messages.put(None)
            return
        try:
            for line in process.stdout:
                self._messages.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._messages.put(None)

    def _read_stderr(self) -> None:
        process = self.process
        if process is None or process.stderr is None:
            return
        try:
            for line in process.stderr:
                self._stderr.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    def _stderr_tail(self) -> str:
        text = " | ".join(line for line in self._stderr if line.strip())
        return text[-500:]

    def _error(self, message: str) -> MCPError:
        tail = self._stderr_tail()
        if tail:
            return MCPError(
                f"MCP «{self.server.name}»: {message} (stderr: {tail})"
            )
        return MCPError(f"MCP «{self.server.name}»: {message}")

    def _send(self, message: dict) -> None:
        process = self.process
        if process is None or process.stdin is None or self._closed:
            raise self._error("сервер не запущен")
        data = json.dumps(message, ensure_ascii=False) + "\n"
        try:
            with self._write_lock:
                process.stdin.write(data)
                process.stdin.flush()
        except (OSError, ValueError) as error:
            raise self._error(f"не могу записать запрос: {error}") from error

    def notify(self, method: str, params: dict | None = None) -> None:
        if self.server.type == "http":
            self._http_notify(method, params)
            return
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def request(self, method: str, params: dict | None = None) -> dict:
        if self.server.type == "http":
            return self._http_request(method, params)
        with self._id_lock:
            self._request_id += 1
            request_id = self._request_id
        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            message["params"] = params
        self._send(message)
        return self._wait_for(request_id)

    def _wait_for(self, request_id: int) -> dict:
        deadline = time.monotonic() + self.server.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._error(
                    f"таймаут ответа на запрос (>{self.server.timeout:g} с)"
                )
            try:
                line = self._messages.get(timeout=remaining)
            except queue.Empty:
                raise self._error(
                    f"таймаут ответа на запрос (>{self.server.timeout:g} с)"
                ) from None
            if line is None:
                raise self._error("сервер закрыл stdout")
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict):
                continue
            if message.get("id") == request_id:
                if "error" in message:
                    raise self._error(_format_error(message["error"]))
                result = message.get("result", {})
                if not isinstance(result, dict):
                    raise self._error("ответ result должен быть объектом")
                return result
            if "method" in message and "id" in message:
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {
                            "code": -32601,
                            "message": "method not found",
                        },
                    }
                )

    def list_tools(self) -> list[dict]:
        tools: list[dict] = []
        cursor: str | None = None
        for _page in range(MCP_MAX_PAGES):
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self.request("tools/list", params)
            raw_tools = result.get("tools")
            if not isinstance(raw_tools, list):
                raise self._error("tools/list не вернул список tools")
            tools.extend(item for item in raw_tools if isinstance(item, dict))
            next_cursor = result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            cursor = next_cursor
        return tools

    def call_tool(self, name: str, arguments: dict) -> str:
        if not isinstance(arguments, dict):
            raise MCPError("аргументы MCP-инструмента должны быть объектом")
        result = self.request(
            "tools/call",
            {"name": name, "arguments": arguments},
        )
        text = _format_content(result)
        if result.get("isError"):
            raise self._error(f"инструмент {name}: {text}")
        return text

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.server.type == "http":
            self._close_http()
            return
        process = self.process
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except (OSError, ValueError):
                pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=1)

    def _close_http(self) -> None:
        session = self._http
        if session is None:
            return
        if self.session_id and self.server.url:
            try:
                session.delete(
                    self.server.url,
                    headers=self._http_headers(),
                    timeout=min(
                        MCP_HTTP_DELETE_TIMEOUT, self.server.timeout
                    ),
                    allow_redirects=False,
                )
            except (requests.RequestException, UnicodeError, ValueError):
                pass
        session.close()
        self._http = None


class MCPManager:
    """Подключение выбранных MCP-серверов и сборка Tool-обёрток."""

    def __init__(
        self,
        servers: dict[str, MCPServer],
        workspace: Path,
        input_budget: int | None = None,
        force: bool = False,
    ) -> None:
        self.servers = servers
        self.workspace = Path(workspace)
        self.input_budget = input_budget
        self.force = force
        self.clients: dict[str, MCPClient] = {}
        self.tools: dict[str, Tool] = {}
        self.warnings: list[str] = []
        self._closed = False

    def start(self) -> dict[str, Tool]:
        if self._closed:
            return {}
        try:
            selection = load_project_mcp(self.workspace)
        except MCPError as error:
            self.warnings.append(f"Внимание: MCP: {error}")
            return {}
        self.warnings.extend(selection.warnings)
        selected = self._selected_servers(selection)
        limit_reached = False
        for server_name in selected:
            if limit_reached:
                break
            server = self.servers.get(server_name)
            if server is None:
                self.warnings.append(
                    f"Внимание: MCP: неизвестный сервер «{server_name}»."
                )
                continue
            client = MCPClient(server, cwd=self.workspace)
            try:
                client.start()
                raw_tools = client.list_tools()
            except MCPError as error:
                client.close()
                self.warnings.append(f"Внимание: {error}")
                continue
            allowed = self._allowed_tools(server_name, server, selection)
            added = 0
            for raw_tool in raw_tools:
                raw_name = raw_tool.get("name")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    continue
                raw_name = raw_name.strip()
                if allowed is not None and not self._is_allowed(
                    server_name, raw_name, allowed
                ):
                    continue
                if len(self.tools) >= MCP_MAX_TOOLS:
                    self.warnings.append(
                        "Внимание: MCP: подключено не больше "
                        f"{MCP_MAX_TOOLS} инструментов."
                    )
                    limit_reached = True
                    break
                name = mcp_tool_name(server_name, raw_name)
                if name in self.tools:
                    self.warnings.append(
                        f"Внимание: MCP: имя инструмента «{name}» уже занято."
                    )
                    continue
                self.tools[name] = self._make_tool(
                    server_name, server, client, raw_name, raw_tool, name
                )
                added += 1
            if added == 0:
                client.close()
                if allowed is not None:
                    self.warnings.append(
                        f"Внимание: MCP «{server_name}»: не выбрано ни одного "
                        "инструмента."
                    )
            else:
                self.clients[server_name] = client

        if (
            self.input_budget is not None
            and not self.force
            and self.tools
        ):
            used = schema_tokens(self.tools)
            limit = max(1, int(self.input_budget * MCP_BUDGET_SHARE))
            if used > limit:
                self.warnings.append(
                    f"Внимание: MCP-схемы занимают ~{used} токенов "
                    f"(больше 25% бюджета {self.input_budget}); MCP отключён. "
                    "Добавь --force-mcp, чтобы оставить."
                )
                self._close_clients()
                self.tools = {}
        return dict(self.tools)

    def _selected_servers(self, selection: MCPSelection) -> list[str]:
        if selection.servers is None:
            names = list(self.servers)
        else:
            names = list(selection.servers)
        result: list[str] = []
        for name in names:
            server = self.servers.get(name)
            if server is None:
                self.warnings.append(
                    f"Внимание: MCP: неизвестный сервер «{name}»."
                )
                continue
            if not server.enabled:
                continue
            result.append(name)
        return result

    def _allowed_tools(
        self,
        server_name: str,
        server: MCPServer,
        selection: MCPSelection,
    ) -> set[str] | None:
        restrictions: list[set[str]] = []
        if server.tools:
            restrictions.append(set(server.tools))
        if selection.any_tools is not None:
            restrictions.append(set(selection.any_tools))
        if server_name in selection.tools:
            restrictions.append(set(selection.tools[server_name]))
        if not restrictions:
            return None
        allowed = set.intersection(*restrictions)
        return allowed

    @staticmethod
    def _is_allowed(
        server_name: str, raw_name: str, allowed: set[str]
    ) -> bool:
        return (
            raw_name in allowed
            or mcp_tool_name(server_name, raw_name) in allowed
        )

    def _make_tool(
        self,
        server_name: str,
        server: MCPServer,
        client: MCPClient,
        raw_name: str,
        raw_tool: dict,
        name: str,
    ) -> Tool:
        description = raw_tool.get("description")
        if not isinstance(description, str) or not description.strip():
            description = f"MCP-инструмент {raw_name} сервера {server_name}."
        description = _trim_text(description.strip())
        schema = raw_tool.get("inputSchema")
        if schema is None:
            schema = raw_tool.get("input_schema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        schema = copy.deepcopy(schema)
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        if not isinstance(schema.get("properties"), dict):
            schema["properties"] = {}
        schema = _trim_schema(schema)

        def handler(arguments: dict, context) -> str:
            if not server.read_only and context.mode == "plan":
                raise ToolError("MCP-инструмент доступен только в build.")
            if not server.read_only:
                prompt = (
                    f"MCP «{server_name}»: вызвать {raw_name}?"
                )
                if context.confirm_remote is None or not context.confirm_remote(
                    prompt
                ):
                    raise ToolError(
                        "отказ пользователя: MCP-вызов отменён"
                    )
            try:
                return client.call_tool(raw_name, arguments)
            except MCPError as error:
                raise ToolError(str(error)) from error

        return Tool(
            name=name,
            description=description,
            parameters=schema,
            handler=handler,
            group=f"mcp:{server_name}",
            plan_allowed=server.read_only,
            mutates=not server.read_only,
        )

    def _close_clients(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_clients()
