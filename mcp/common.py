from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

PROTOCOL_VERSION = "2024-11-05"


def workspace_root() -> Path:
    """Корень workspace — каталог, в котором mico запустил сервер."""

    return Path.cwd().resolve()


class ToolError(Exception):
    """Ошибка выполнения инструмента: вернуть isError, не роняя сервер."""


class RPCError(Exception):
    """Ошибка JSON-RPC: вернуть код и сообщение."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


def _write(payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _error(request_id: object, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _result(request_id: object, result: object) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _initialize(
    params: object,
    name: str,
    version: str,
) -> dict[str, Any]:
    data = params if isinstance(params, dict) else {}
    requested = data.get("protocolVersion")
    protocol = (
        requested
        if isinstance(requested, str) and requested.strip()
        else PROTOCOL_VERSION
    )
    return {
        "protocolVersion": protocol,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": name, "version": version},
    }


def _call_tool(
    params: object,
    tools: dict[str, ToolSpec],
) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise RPCError(-32602, "Invalid params")
    name = params.get("name")
    arguments = params.get("arguments", {})
    if not isinstance(name, str) or not name.strip():
        raise RPCError(-32602, "Tool name is required")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise RPCError(-32602, "Tool arguments must be an object")
    tool = tools.get(name.strip())
    if tool is None:
        raise RPCError(-32602, f"Unknown tool: {name}")
    try:
        text = tool.handler(arguments)
    except ToolError as error:
        return {
            "content": [{"type": "text", "text": str(error)}],
            "isError": True,
        }
    except Exception as error:
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"internal error: {error}",
                }
            ],
            "isError": True,
        }
    return {"content": [{"type": "text", "text": str(text)}]}


def _dispatch(
    method: str,
    params: object,
    name: str,
    version: str,
    tools: dict[str, ToolSpec],
) -> object | None:
    if method == "initialize":
        return _initialize(params, name, version)
    if method == "notifications/initialized":
        return None
    if method == "notifications/cancelled":
        return None
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [tool.as_dict() for tool in tools.values()]}
    if method == "tools/call":
        return _call_tool(params, tools)
    raise RPCError(-32601, f"Method not found: {method}")


def _handle(
    message: object,
    name: str,
    version: str,
    tools: dict[str, ToolSpec],
) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return _error(None, -32600, "Invalid Request")
    request_id = message.get("id")
    notification = "id" not in message
    method = message.get("method")
    if not isinstance(method, str) or not method:
        if notification:
            return None
        return _error(request_id, -32600, "Invalid Request")
    try:
        result = _dispatch(method, message.get("params"), name, version, tools)
    except RPCError as error:
        if notification:
            return None
        return _error(request_id, error.code, error.message)
    except Exception as error:
        if notification:
            return None
        return _error(request_id, -32603, f"Internal error: {error}")
    if result is None:
        return None
    return _result(request_id, result)


def run_server(
    name: str,
    version: str,
    tools: Iterable[ToolSpec],
) -> int:
    """Читать JSON-RPC из stdin и отвечать в stdout, пока не закроют вход."""

    registry = {tool.name: tool for tool in tools}
    while True:
        try:
            raw = sys.stdin.buffer.readline()
        except KeyboardInterrupt:
            return 0
        if not raw:
            return 0
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            _write(_error(None, -32700, "Parse error"))
            continue
        response = _handle(message, name, version, registry)
        if response is not None:
            try:
                _write(response)
            except BrokenPipeError:
                return 0
