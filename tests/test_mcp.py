from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mico.__main__ import main
from mico.config import MCPServer
from mico.mcp import (
    MCP_DESCRIPTION_LIMIT,
    MCP_MAX_TOOLS,
    MCPClient,
    MCPError,
    MCPManager,
    load_project_mcp,
    mcp_tool_name,
)
from mico.tools import ToolContext, ToolError, default_tools, run_tool


FAKE_SERVER = r'''
import json
import sys
import time

TOOLS = []
for index in range(8):
    description = ("Long description %d " % index) * 40
    TOOLS.append({
        "name": "tool%d" % index,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text " + ("x" * 400),
                }
            },
        },
    })

for line in sys.stdin:
    try:
        message = json.loads(line)
    except json.JSONDecodeError:
        continue
    method = message.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "serverInfo": {"name": "fake", "version": "1"},
            },
        }), flush=True)
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {"tools": TOOLS},
        }), flush=True)
    elif method == "tools/call":
        name = message["params"]["name"]
        arguments = message["params"].get("arguments", {})
        if name == "slow":
            time.sleep(5)
        if name == "fail":
            result = {
                "isError": True,
                "content": [{"type": "text", "text": "tool failed"}],
            }
        else:
            result = {
                "content": [{
                    "type": "text",
                    "text": name + ":" + json.dumps(arguments, ensure_ascii=False),
                }]
            }
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": result,
        }), flush=True)
'''

ERROR_SERVER = r'''
import json
import sys
for line in sys.stdin:
    message = json.loads(line)
    if message.get("method") == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }), flush=True)
    elif message.get("method") == "tools/list":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {"code": -32601, "message": "no tools here"},
        }), flush=True)
'''

SLOW_SERVER = r'''
import json
import sys
import time
for line in sys.stdin:
    message = json.loads(line)
    if message.get("method") == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {"protocolVersion": "2024-11-05", "capabilities": {}},
        }), flush=True)
    elif message.get("method") == "tools/list":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {"tools": [{"name": "slow", "inputSchema": {"type": "object", "properties": {}}}]},
        }), flush=True)
    elif message.get("method") == "tools/call":
        time.sleep(5)
'''


def fake_server(**overrides) -> MCPServer:
    values = {
        "name": "fake",
        "type": "stdio",
        "command": (sys.executable, "-u", "-c", FAKE_SERVER),
        "timeout": 5.0,
        "read_only": True,
    }
    values.update(overrides)
    return MCPServer(**values)


class TestProjectConfig(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, data) -> None:
        path = self.root / ".mico" / "mcp.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_text(json.dumps(data), encoding="utf-8")

    def test_missing(self):
        selection = load_project_mcp(self.root)
        self.assertIsNone(selection.servers)
        self.assertEqual(selection.tools, {})

    def test_servers_and_tools(self):
        self.write(
            {
                "servers": ["graft"],
                "tools": {"graft": ["graft_find_code"]},
            }
        )
        selection = load_project_mcp(self.root)
        self.assertEqual(selection.servers, ("graft",))
        self.assertEqual(selection.tools["graft"], ("graft_find_code",))

    def test_server_dict(self):
        self.write({"servers": {"graft": ["a", "b"], "other": False}})
        selection = load_project_mcp(self.root)
        self.assertEqual(selection.servers, ("graft",))
        self.assertEqual(selection.tools["graft"], ("a", "b"))

    def test_global_tools(self):
        self.write({"tools": ["mcp_graft_find_code"]})
        selection = load_project_mcp(self.root)
        self.assertIsNone(selection.servers)
        self.assertEqual(selection.any_tools, ("mcp_graft_find_code",))

    def test_forbidden_command_and_url(self):
        for key in ("command", "url", "headers", "allow_insecure"):
            with self.subTest(key=key):
                self.write({"servers": ["graft"], key: ["x"]})
                with self.assertRaisesRegex(MCPError, "не должен объявлять"):
                    load_project_mcp(self.root)

    def test_invalid_json(self):
        self.write("{")
        with self.assertRaisesRegex(MCPError, "невалидный JSON"):
            load_project_mcp(self.root)


class TestToolName(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(
            mcp_tool_name("graft", "find_code"),
            "mcp_graft_find_code",
        )

    def test_sanitize(self):
        self.assertEqual(
            mcp_tool_name("my server", "find.code"),
            "mcp_my_server_find_code",
        )

    def test_does_not_duplicate_server_prefix(self):
        self.assertEqual(
            mcp_tool_name("graft", "graft_find_code"),
            "mcp_graft_find_code",
        )


class TestClient(unittest.TestCase):
    def test_initialize_list_call_and_close(self):
        client = MCPClient(fake_server(), cwd=Path.cwd())
        try:
            client.start()
            tools = client.list_tools()
            self.assertEqual(len(tools), 8)
            self.assertEqual(tools[0]["name"], "tool0")
            self.assertEqual(
                client.call_tool("tool0", {"text": "hello"}),
                'tool0:{"text": "hello"}',
            )
            self.assertIsNotNone(client.process)
            self.assertIsNone(client.process.poll())
        finally:
            client.close()
        self.assertIsNotNone(client.process)
        self.assertIsNotNone(client.process.poll())

    def test_json_rpc_error(self):
        server = fake_server(command=(sys.executable, "-u", "-c", ERROR_SERVER))
        client = MCPClient(server, cwd=Path.cwd())
        try:
            client.start()
            with self.assertRaisesRegex(MCPError, "no tools here"):
                client.list_tools()
        finally:
            client.close()

    def test_timeout(self):
        server = fake_server(
            command=(sys.executable, "-u", "-c", SLOW_SERVER),
            timeout=0.2,
        )
        client = MCPClient(server, cwd=Path.cwd())
        try:
            client.start()
            with self.assertRaisesRegex(MCPError, "таймаут"):
                client.call_tool("slow", {})
        finally:
            client.close()

    def test_missing_command(self):
        server = fake_server(command=("/no/such/mcp-server",))
        with self.assertRaisesRegex(MCPError, "не могу запустить"):
            MCPClient(server).start()

    def test_tool_error(self):
        client = MCPClient(fake_server(), cwd=Path.cwd())
        try:
            client.start()
            with self.assertRaisesRegex(MCPError, "tool failed"):
                client.call_tool("fail", {})
        finally:
            client.close()


class TestManager(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.server = fake_server()

    def tearDown(self):
        self.temp.cleanup()

    def manager(self, servers=None, **kwargs):
        return MCPManager(
            servers or {"fake": self.server},
            self.root,
            **kwargs,
        )

    def test_tools_are_prefixed_and_trimmed(self):
        manager = self.manager()
        tools = manager.start()
        try:
            self.assertEqual(len(tools), MCP_MAX_TOOLS)
            self.assertIn("mcp_fake_tool0", tools)
            tool = tools["mcp_fake_tool0"]
            self.assertEqual(tool.group, "mcp:fake")
            self.assertTrue(tool.plan_allowed)
            self.assertFalse(tool.mutates)
            self.assertLessEqual(len(tool.description), MCP_DESCRIPTION_LIMIT)
            schema_text = json.dumps(tool.parameters)
            self.assertLess(len(schema_text), 1000)
            self.assertTrue(manager.warnings)
        finally:
            manager.close()

    def test_read_only_tool_runs_in_plan_without_confirm(self):
        manager = self.manager()
        tools = manager.start()
        try:
            context = ToolContext(
                workspace=self.root,
                mode="plan",
                confirm_remote=None,
            )
            result = run_tool(
                tools,
                context,
                "mcp_fake_tool0",
                {"text": "hello"},
            )
            self.assertIn("hello", result)
        finally:
            manager.close()

    def test_mutating_tool_is_build_only_and_confirms(self):
        server = fake_server(read_only=False)
        manager = self.manager({"fake": server})
        tools = manager.start()
        try:
            tool = tools["mcp_fake_tool0"]
            self.assertFalse(tool.plan_allowed)
            self.assertTrue(tool.mutates)
            plan = default_tools("plan", mcp_tools=tools)
            self.assertNotIn("mcp_fake_tool0", plan)
            build = default_tools("build", mcp_tools=tools)
            self.assertIn("mcp_fake_tool0", build)
            plan_context = ToolContext(
                workspace=self.root,
                mode="plan",
                confirm_remote=lambda _prompt: True,
            )
            with self.assertRaisesRegex(ToolError, "только в build"):
                run_tool(
                    tools,
                    plan_context,
                    "mcp_fake_tool0",
                    {"text": "x"},
                )
            calls: list[str] = []

            def confirm(prompt: str) -> bool:
                calls.append(prompt)
                return True

            build_context = ToolContext(
                workspace=self.root,
                mode="build",
                confirm_remote=confirm,
            )
            result = run_tool(
                tools,
                build_context,
                "mcp_fake_tool0",
                {"text": "x"},
            )
            self.assertIn("tool0", result)
            self.assertEqual(len(calls), 1)
        finally:
            manager.close()

    def test_mutating_tool_refused(self):
        manager = self.manager({"fake": fake_server(read_only=False)})
        tools = manager.start()
        try:
            context = ToolContext(
                workspace=self.root,
                mode="build",
                confirm_remote=lambda _prompt: False,
            )
            with self.assertRaisesRegex(ToolError, "отказ"):
                run_tool(
                    tools,
                    context,
                    "mcp_fake_tool0",
                    {"text": "x"},
                )
        finally:
            manager.close()

    def test_server_tools_allowlist(self):
        manager = self.manager({"fake": fake_server(tools=("tool1",))})
        tools = manager.start()
        try:
            self.assertEqual(set(tools), {"mcp_fake_tool1"})
        finally:
            manager.close()

    def test_project_selection(self):
        (self.root / ".mico").mkdir()
        (self.root / ".mico" / "mcp.json").write_text(
            json.dumps(
                {
                    "servers": ["fake"],
                    "tools": {"fake": ["tool0"]},
                }
            ),
            encoding="utf-8",
        )
        manager = self.manager()
        tools = manager.start()
        try:
            self.assertEqual(set(tools), {"mcp_fake_tool0"})
        finally:
            manager.close()

    def test_unknown_server(self):
        (self.root / ".mico").mkdir()
        (self.root / ".mico" / "mcp.json").write_text(
            '{"servers": ["missing"]}',
            encoding="utf-8",
        )
        manager = self.manager()
        tools = manager.start()
        try:
            self.assertEqual(tools, {})
            self.assertTrue(any("неизвестный" in w for w in manager.warnings))
        finally:
            manager.close()

    def test_project_command_rejected(self):
        (self.root / ".mico").mkdir()
        (self.root / ".mico" / "mcp.json").write_text(
            '{"servers": ["fake"], "command": ["x"]}',
            encoding="utf-8",
        )
        manager = self.manager()
        tools = manager.start()
        try:
            self.assertEqual(tools, {})
            self.assertTrue(any("не должен" in w for w in manager.warnings))
        finally:
            manager.close()

    def test_budget_drops_mcp(self):
        manager = self.manager(input_budget=10)
        tools = manager.start()
        try:
            self.assertEqual(tools, {})
            self.assertTrue(any("MCP отключён" in w for w in manager.warnings))
        finally:
            manager.close()

    def test_budget_force_keeps_mcp(self):
        manager = self.manager(input_budget=10, force=True)
        tools = manager.start()
        try:
            self.assertTrue(tools)
        finally:
            manager.close()

    def test_server_error_does_not_raise(self):
        manager = MCPManager(
            {"bad": fake_server(command=("/no/such/mcp-server",))},
            self.root,
        )
        tools = manager.start()
        try:
            self.assertEqual(tools, {})
            self.assertTrue(any("не могу запустить" in w for w in manager.warnings))
        finally:
            manager.close()

    def test_close(self):
        manager = self.manager()
        manager.start()
        manager.close()
        manager.close()


class TestMainMCP(unittest.TestCase):
    def test_main_connects_and_closes_fake_mcp(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".mico").mkdir()
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "mcp": {
                            "fake": {
                                "command": [
                                    sys.executable,
                                    "-u",
                                    "-c",
                                    FAKE_SERVER,
                                ],
                                "timeout": 5,
                                "read_only": True,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (root / ".mico" / "mcp.json").write_text(
                json.dumps(
                    {
                        "servers": ["fake"],
                        "tools": {"fake": ["tool0"]},
                    }
                ),
                encoding="utf-8",
            )
            captured: dict = {}

            def fake_run_once(
                profile,
                prompt,
                verbose,
                workspace,
                schemas,
                context,
                registry,
                ui,
                session_dir=None,
            ):
                captured["registry"] = registry
                captured["context"] = context
                return 0

            output = io.StringIO()
            with patch(
                "mico.__main__._run_once",
                side_effect=fake_run_once,
            ), redirect_stdout(output), redirect_stderr(output):
                code = main(
                    [
                        "--config",
                        str(config),
                        "--cwd",
                        str(root),
                        "--mcp",
                        "-p",
                        "привет",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("mcp_fake_tool0", captured["registry"])
            self.assertEqual(captured["context"].mode, "plan")


class TestMainFlag(unittest.TestCase):
    def test_force_mcp_flag(self):
        from mico.__main__ import _build_parser

        self.assertTrue(_build_parser().parse_args(["--force-mcp"]).force_mcp)

    def test_help_formats_percent(self):
        from mico.__main__ import _build_parser

        text = _build_parser().format_help()
        self.assertIn("--force-mcp", text)
        self.assertIn("25%", text)
