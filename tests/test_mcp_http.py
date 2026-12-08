from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from mico.config import MCPServer
from mico.mcp import (
    MCPClient,
    MCPError,
    MCPManager,
    check_http_url,
)
from mico.tools import ToolContext, run_tool


TOOLS = [
    {
        "name": "echo",
        "description": "Echo arguments.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    },
    {
        "name": "fail",
        "description": "Always fails.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class State:
    def __init__(self) -> None:
        self.mode = "json"
        self.protocol = "2024-11-05"
        self.token: str | None = None
        self.delay = 0.0
        self.fail_status: int | None = None
        self.redirect: int | None = None
        self.echo_auth_on_error = False
        self.posts: list[dict] = []
        self.deletes: list[dict] = []
        self.sessions = 0


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FakeMCP/1"

    def log_message(self, *args: object) -> None:
        pass

    @property
    def state(self) -> State:
        return self.server.state  # type: ignore[attr-defined]

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _write(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send(
        self,
        status: int,
        payload: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        data = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if data:
            self._write(data)

    def _send_sse(self, messages: list[dict]) -> None:
        parts: list[str] = []
        for message in messages:
            parts.append(": keepalive\n\n")
            parts.append("data: " + json.dumps(message) + "\n\n")
        data = "".join(parts).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self._write(data)
        self.close_connection = True

    def do_POST(self) -> None:
        message = self._read_json()
        self.state.posts.append(
            {"headers": dict(self.headers), "body": message}
        )
        if self.state.delay:
            time.sleep(self.state.delay)
        if self.state.fail_status is not None:
            payload: dict = {"error": "boom"}
            if self.state.echo_auth_on_error:
                auth = self.headers.get("Authorization", "")
                payload["auth"] = auth.split(" ", 1)[-1]
            self._send(self.state.fail_status, payload)
            return
        if self.state.redirect is not None:
            self.send_response(self.state.redirect)
            self.send_header("Location", "http://127.0.0.1:1/other")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.state.token and self.headers.get("Authorization") != self.state.token:
            self._send(401, {"error": "unauthorized"})
            return

        method = message.get("method")
        if method == "initialize":
            self.state.sessions += 1
            session = f"session-{self.state.sessions}"
            self._send(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": self.state.protocol,
                        "capabilities": {},
                        "serverInfo": {"name": "fake", "version": "1"},
                    },
                },
                headers={"Mcp-Session-Id": session},
            )
        elif method == "notifications/initialized":
            self._send(202)
        elif method == "tools/list":
            self._send(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"tools": TOOLS},
                },
            )
        elif method == "tools/call":
            name = message["params"]["name"]
            arguments = message["params"].get("arguments", {})
            if name == "fail":
                result = {
                    "isError": True,
                    "content": [{"type": "text", "text": "tool failed"}],
                }
            else:
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": "echo:" + json.dumps(arguments),
                        }
                    ]
                }
            payload = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": result,
            }
            if self.state.mode == "sse":
                notice = {
                    "jsonrpc": "2.0",
                    "method": "notifications/message",
                    "params": {"level": "info"},
                }
                self._send_sse([notice, payload])
            else:
                self._send(200, payload)
        else:
            self._send(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": -32601, "message": "unknown method"},
                },
            )

    def do_DELETE(self) -> None:
        self.state.deletes.append(dict(self.headers))
        self._send(204)


class FakeHTTPServer:
    def __init__(self) -> None:
        self.state = State()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.httpd.state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/mcp"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class TestURLSecurity(unittest.TestCase):
    def test_https_allowed(self) -> None:
        check_http_url("https://example.org/mcp")

    def test_loopback_http_allowed(self) -> None:
        for url in (
            "http://localhost:8080/mcp",
            "http://127.0.0.1:8080/mcp",
            "http://[::1]:8080/mcp",
        ):
            with self.subTest(url=url):
                check_http_url(url)

    def test_remote_http_rejected(self) -> None:
        with self.assertRaisesRegex(MCPError, "HTTP без TLS"):
            check_http_url("http://example.org/mcp")

    def test_allow_insecure(self) -> None:
        check_http_url("http://example.org/mcp", allow_insecure=True)

    def test_client_rejects_before_connecting(self) -> None:
        server = MCPServer(
            name="remote",
            type="http",
            url="http://example.org/mcp",
            timeout=1,
        )
        with self.assertRaisesRegex(MCPError, "HTTP без TLS"):
            MCPClient(server).start()

    def test_bad_scheme(self) -> None:
        with self.assertRaisesRegex(MCPError, "http://"):
            check_http_url("ftp://example.org/mcp")


class TestHTTPClient(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeHTTPServer()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.server.close()
        self.temp.cleanup()

    def settings(self, **overrides) -> MCPServer:
        values = {
            "name": "remote",
            "type": "http",
            "url": self.server.url,
            "timeout": 5.0,
            "read_only": True,
        }
        values.update(overrides)
        return MCPServer(**values)

    def test_json_initialize_list_call_and_delete(self) -> None:
        client = MCPClient(self.settings())
        try:
            client.start()
            tools = client.list_tools()
            self.assertEqual([item["name"] for item in tools], ["echo", "fail"])
            self.assertEqual(
                client.call_tool("echo", {"text": "hi"}),
                'echo:{"text": "hi"}',
            )
            self.assertEqual(client.session_id, "session-1")
        finally:
            client.close()

        self.assertEqual(len(self.server.state.deletes), 1)
        self.assertEqual(
            self.server.state.deletes[0].get("Mcp-Session-Id"),
            "session-1",
        )
        initialize = self.server.state.posts[0]
        self.assertEqual(
            initialize["headers"].get("Accept"),
            "application/json, text/event-stream",
        )
        self.assertEqual(
            initialize["headers"].get("MCP-Protocol-Version"),
            "2024-11-05",
        )
        listed = [
            post
            for post in self.server.state.posts
            if post["body"].get("method") == "tools/list"
        ]
        self.assertEqual(
            listed[0]["headers"].get("Mcp-Session-Id"),
            "session-1",
        )

    def test_sse_response(self) -> None:
        self.server.state.mode = "sse"
        client = MCPClient(self.settings())
        try:
            client.start()
            result = client.call_tool("echo", {"text": "sse"})
        finally:
            client.close()
        self.assertEqual(result, 'echo:{"text": "sse"}')

    def test_protocol_version_is_negotiated(self) -> None:
        self.server.state.protocol = "2025-03-26"
        client = MCPClient(self.settings())
        try:
            client.start()
            self.assertEqual(client.protocol_version, "2025-03-26")
            client.list_tools()
        finally:
            client.close()
        listed = [
            post
            for post in self.server.state.posts
            if post["body"].get("method") == "tools/list"
        ]
        self.assertEqual(
            listed[0]["headers"].get("MCP-Protocol-Version"),
            "2025-03-26",
        )

    def test_tool_error(self) -> None:
        client = MCPClient(self.settings())
        try:
            client.start()
            with self.assertRaisesRegex(MCPError, "tool failed"):
                client.call_tool("fail", {})
        finally:
            client.close()

    def test_headers_from_environment(self) -> None:
        self.server.state.token = "Bearer secret-token"
        server = self.settings(
            headers={"Authorization": "Bearer ${MCP_TEST_TOKEN}"}
        )
        with patch.dict(os.environ, {"MCP_TEST_TOKEN": "secret-token"}):
            client = MCPClient(server)
            try:
                client.start()
                self.assertEqual(
                    client.call_tool("echo", {"text": "auth"}),
                    'echo:{"text": "auth"}',
                )
            finally:
                client.close()
        initialize = self.server.state.posts[0]
        self.assertEqual(
            initialize["headers"].get("Authorization"),
            "Bearer secret-token",
        )

    def test_missing_environment_variable(self) -> None:
        server = self.settings(
            headers={"Authorization": "Bearer ${MCP_TEST_MISSING}"}
        )
        with patch.dict(os.environ, {"MCP_TEST_MISSING": ""}):
            with self.assertRaisesRegex(MCPError, "MCP_TEST_MISSING"):
                MCPClient(server).start()

    def test_errors_do_not_leak_headers(self) -> None:
        self.server.state.fail_status = 500
        self.server.state.echo_auth_on_error = True
        cases = (
            ({"Authorization": "Bearer literal-secret"}, {}),
            (
                {"Authorization": "Bearer ${MCP_TEST_TOKEN}"},
                {"MCP_TEST_TOKEN": "env-secret-value"},
            ),
        )
        for headers, env in cases:
            with self.subTest(headers=headers):
                server = self.settings(headers=headers)
                with patch.dict(os.environ, env):
                    with self.assertRaises(MCPError) as caught:
                        MCPClient(server).start()
                message = str(caught.exception)
                self.assertIn("HTTP 500", message)
                secret = (
                    env["MCP_TEST_TOKEN"]
                    if env
                    else "literal-secret"
                )
                self.assertNotIn(secret, message)

    def test_redirect_rejected(self) -> None:
        self.server.state.redirect = 302
        client = MCPClient(self.settings())
        with self.assertRaisesRegex(MCPError, "перенаправление запрещено"):
            client.start()
        client.close()

    def test_timeout(self) -> None:
        self.server.state.delay = 2.0
        client = MCPClient(self.settings(timeout=0.2))
        with self.assertRaisesRegex(MCPError, "таймаут"):
            client.start()
        client.close()


class TestManagerHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeHTTPServer()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = MCPServer(
            name="remote",
            type="http",
            url=self.server.url,
            timeout=5.0,
            read_only=True,
        )

    def tearDown(self) -> None:
        self.server.close()
        self.temp.cleanup()

    def test_manager_builds_tool_and_closes_session(self) -> None:
        manager = MCPManager({"remote": self.settings}, self.root)
        try:
            tools = manager.start()
            self.assertIn("mcp_remote_echo", tools)
            context = ToolContext(workspace=self.root, mode="plan")
            result = run_tool(
                tools,
                context,
                "mcp_remote_echo",
                {"text": "manager"},
            )
            self.assertEqual(result, 'echo:{"text": "manager"}')
        finally:
            manager.close()
        self.assertEqual(len(self.server.state.deletes), 1)

    def test_unsafe_url_is_a_warning(self) -> None:
        server = MCPServer(
            name="bad",
            type="http",
            url="http://example.org/mcp",
            timeout=1,
            read_only=True,
        )
        manager = MCPManager({"bad": server}, self.root)
        try:
            tools = manager.start()
            self.assertEqual(tools, {})
            self.assertTrue(
                any("HTTP без TLS" in warning for warning in manager.warnings)
            )
        finally:
            manager.close()

    def test_server_error_is_a_warning(self) -> None:
        self.server.state.fail_status = 500
        manager = MCPManager({"remote": self.settings}, self.root)
        try:
            tools = manager.start()
            self.assertEqual(tools, {})
            self.assertTrue(
                any("HTTP 500" in warning for warning in manager.warnings)
            )
        finally:
            manager.close()
