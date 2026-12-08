from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from mcp import mico_notes, mico_project, mico_system
from mcp.common import PROTOCOL_VERSION, ToolError

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "mcp" / "mico_system.py"
PROJECT_SERVER = ROOT / "mcp" / "mico_project.py"
NOTES_SERVER = ROOT / "mcp" / "mico_notes.py"

FAKE_SYSTEMCTL = """#!{python}
import sys

args = sys.argv[1:]
if args[:1] == ["show"]:
    print("LoadState=loaded")
    print("ActiveState=active")
    print("SubState=running")
    print("Description=Fake service")
    print("ActiveEnterTimestamp=Mon 2026-12-08 10:00:00 UTC")
    print("MainPID=123")
    print("UnitFileState=enabled")
elif args[:1] == ["--failed"]:
    print("cron.service loaded failed failed [Cron]")
else:
    print("")
"""


class ServerProcess:
    def __init__(
        self,
        server: Path = SERVER,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(server)],
            cwd=str(cwd if cwd is not None else server.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def send(self, message: dict) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def read(self, timeout: float = 5.0) -> dict:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError("MCP-сервер не ответил вовремя") from None
        if line is None:
            raise AssertionError("MCP-сервер закрыл stdout")
        return json.loads(line)

    def request(
        self,
        request_id: int,
        method: str,
        params: dict | None = None,
    ) -> dict:
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        return self.read()

    def close(self) -> None:
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.reader.join(timeout=1)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()


class TestServerProcess(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ServerProcess()

    def tearDown(self) -> None:
        self.server.close()

    def test_initialize(self) -> None:
        response = self.server.request(
            1,
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION},
        )
        result = response["result"]
        self.assertEqual(result["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(result["serverInfo"]["name"], "mico-system")
        self.assertIn("tools", result["capabilities"])

    def test_tools_list(self) -> None:
        self.server.request(1, "initialize", {})
        response = self.server.request(2, "tools/list")
        tools = response["result"]["tools"]
        self.assertEqual(
            [tool["name"] for tool in tools],
            [
                "system_info",
                "service_status",
                "failed_services",
                "list_generations",
            ],
        )
        for tool in tools:
            self.assertIn("description", tool)
            self.assertIn("inputSchema", tool)

    def test_system_info(self) -> None:
        self.server.request(1, "initialize", {})
        response = self.server.request(
            2,
            "tools/call",
            {"name": "system_info", "arguments": {}},
        )
        result = response["result"]
        self.assertFalse(result.get("isError", False))
        text = result["content"][0]["text"]
        for key in ("os:", "kernel:", "cpu:", "memory:", "disk /:"):
            self.assertIn(key, text)

    def test_unknown_method(self) -> None:
        response = self.server.request(1, "no/such/method")
        self.assertEqual(response["error"]["code"], -32601)

    def test_unknown_tool(self) -> None:
        response = self.server.request(
            1,
            "tools/call",
            {"name": "no-such-tool", "arguments": {}},
        )
        self.assertEqual(response["error"]["code"], -32602)

    def test_notification_does_not_reply(self) -> None:
        self.server.send(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        response = self.server.request(2, "ping")
        self.assertEqual(response["id"], 2)

    def test_tool_error_returns_is_error(self) -> None:
        response = self.server.request(
            1,
            "tools/call",
            {"name": "service_status", "arguments": {}},
        )
        result = response["result"]
        self.assertTrue(result["isError"])
        self.assertIn("unit", result["content"][0]["text"])


class TestSystemctlTools(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        script = self.bin / "systemctl"
        script.write_text(
            FAKE_SYSTEMCTL.format(python=sys.executable),
            encoding="utf-8",
        )
        script.chmod(0o755)
        env = dict(os.environ)
        env["PATH"] = f"{self.bin}:{env.get('PATH', '')}"
        self.server = ServerProcess(env=env)

    def tearDown(self) -> None:
        self.server.close()
        self.temp.cleanup()

    def call(self, name: str, arguments: dict) -> str:
        self.server.request(1, "initialize", {})
        response = self.server.request(
            2,
            "tools/call",
            {"name": name, "arguments": arguments},
        )
        result = response["result"]
        self.assertFalse(result.get("isError", False))
        return result["content"][0]["text"]

    def test_service_status(self) -> None:
        text = self.call("service_status", {"unit": "fake"})
        self.assertIn("unit: fake.service", text)
        self.assertIn("load: loaded", text)
        self.assertIn("active: active (running)", text)
        self.assertIn("description: Fake service", text)

    def test_failed_services(self) -> None:
        text = self.call("failed_services", {})
        self.assertIn("failed: 1", text)
        self.assertIn("cron.service", text)

    def test_invalid_unit_is_rejected(self) -> None:
        with self.assertRaisesRegex(ToolError, "Некорректное имя"):
            mico_system.service_status({"unit": "foo; rm -rf /"})


class TestGenerations(unittest.TestCase):
    def test_entries_and_current_mark(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profiles = root / "profiles"
            profiles.mkdir()
            current = root / "current"
            (profiles / "system-1-link").symlink_to(
                "/nix/store/aaa-nixos-system-one"
            )
            (profiles / "system-2-link").symlink_to(
                "/nix/store/bbb-nixos-system-two"
            )
            current.symlink_to("/nix/store/bbb-nixos-system-two")
            entries = mico_system.generation_entries(profiles, current)
            self.assertEqual([entry.number for entry in entries], [1, 2])
            self.assertEqual(
                mico_system.current_generation(profiles, current),
                2,
            )
            text = mico_system.collect_generations(1, profiles, current)
            self.assertIn("2 *", text)
            self.assertIn("nixos-system-two", text)
            self.assertNotIn("nixos-system-one", text)

    def test_no_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ToolError, "не найдены"):
                mico_system.collect_generations(10, root, root / "current")


class TestHelpers(unittest.TestCase):
    def test_parse_os_release(self) -> None:
        values = mico_system._parse_os_release(
            'NAME="NixOS"\nVERSION_ID=26.11\n# comment\n'
        )
        self.assertEqual(values["NAME"], "NixOS")
        self.assertEqual(values["VERSION_ID"], "26.11")

    def test_format_duration(self) -> None:
        self.assertEqual(mico_system._format_duration(59), "0m")
        self.assertEqual(mico_system._format_duration(3660), "1h 1m")
        self.assertEqual(mico_system._format_duration(90061), "1d 1h 1m")

    def test_list_generations_limit(self) -> None:
        with self.assertRaisesRegex(ToolError, "целым"):
            mico_system.list_generations({"limit": "10"})
        with self.assertRaisesRegex(ToolError, "от 1 до 100"):
            mico_system.list_generations({"limit": 0})


class TestProjectServer(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "src" / "deep").mkdir(parents=True)
        (self.root / "node_modules").mkdir()
        (self.root / "README.md").write_text(
            "# Demo\n\nTODO: write docs\n",
            encoding="utf-8",
        )
        (self.root / "src" / "app.py").write_text(
            "print('hi')\n# FIXME: broken\n",
            encoding="utf-8",
        )
        (self.root / "src" / "deep" / "nested.py").write_text(
            "# XXX: hidden at depth 2\n",
            encoding="utf-8",
        )
        (self.root / "node_modules" / "lib.js").write_text(
            "// TODO: skipped\n",
            encoding="utf-8",
        )
        (self.root / "docs").mkdir()
        (self.root / "docs" / "guide.md").write_text(
            "HACK: later\n",
            encoding="utf-8",
        )
        os.utime(self.root / "README.md", (1000, 1000))
        os.utime(self.root / "src" / "app.py", (2000, 2000))
        self.server = ServerProcess(PROJECT_SERVER, cwd=self.root)
        self.server.request(1, "initialize", {})

    def tearDown(self) -> None:
        self.server.close()
        self.temp.cleanup()

    def call(self, name: str, arguments: dict | None = None) -> dict:
        return self.server.request(
            2,
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )["result"]

    def test_tools_list(self) -> None:
        response = self.server.request(2, "tools/list")
        names = [tool["name"] for tool in response["result"]["tools"]]
        self.assertEqual(
            names,
            ["project_map", "find_todos", "git_summary", "recent_files"],
        )

    def test_project_map(self) -> None:
        result = self.call("project_map", {"depth": 2})
        self.assertFalse(result.get("isError", False))
        text = result["content"][0]["text"]
        self.assertIn("root: .", text)
        self.assertIn("src/", text)
        self.assertIn("  app.py", text)
        self.assertIn("  deep/", text)
        self.assertIn("README.md", text)
        self.assertNotIn("nested.py", text)
        self.assertNotIn("node_modules", text)
        self.assertIn("entries:", text)

    def test_project_map_limit(self) -> None:
        text = self.call(
            "project_map",
            {"max_entries": 2},
        )["content"][0]["text"]
        self.assertIn("truncated at 2", text)
        self.assertIn("entries: 2", text)

    def test_project_map_rejects_escape(self) -> None:
        result = self.call("project_map", {"path": ".."})
        self.assertTrue(result["isError"])
        self.assertIn("вне workspace", result["content"][0]["text"])

    def test_project_map_skips_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "secret.txt").write_text(
                "secret",
                encoding="utf-8",
            )
            (self.root / "outside").symlink_to(outside)
            text = self.call("project_map", {"depth": 3})["content"][0]["text"]
        self.assertIn("outside@", text)
        self.assertNotIn("secret.txt", text)

    def test_find_todos(self) -> None:
        text = self.call("find_todos")["content"][0]["text"]
        self.assertIn("todos: 4", text)
        self.assertIn("README.md:3: TODO: write docs", text)
        self.assertIn("src/app.py:2: # FIXME: broken", text)
        self.assertIn("docs/guide.md:1: HACK: later", text)
        self.assertIn("src/deep/nested.py:1: # XXX", text)
        self.assertNotIn("node_modules", text)

    def test_git_summary_without_repository(self) -> None:
        text = self.call("git_summary")["content"][0]["text"]
        self.assertEqual(text, "git: no repository")

    def test_git_summary(self) -> None:
        commands = (
            ["init", "-q", "-b", "main"],
            ["add", "."],
        )
        for arguments in commands:
            subprocess.run(
                ["git", "-C", str(self.root), *arguments],
                check=True,
                capture_output=True,
                text=True,
            )
        subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-q",
                "-m",
                "initial commit",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        text = self.call("git_summary")["content"][0]["text"]
        self.assertIn("git: yes", text)
        self.assertIn("branch: main", text)
        self.assertIn("head: ", text)
        self.assertIn("initial commit", text)
        self.assertIn("status: clean", text)
        self.assertIn("recent:", text)

    def test_recent_files(self) -> None:
        text = self.call(
            "recent_files",
            {"limit": 100},
        )["content"][0]["text"]
        self.assertLess(
            text.index("src/app.py"),
            text.index("README.md"),
        )

    def test_recent_files_limit(self) -> None:
        text = self.call("recent_files", {"limit": 1})["content"][0]["text"]
        lines = text.splitlines()
        self.assertEqual(lines[0], "recent: 1")
        self.assertEqual(len(lines), 2)


class TestNotesServer(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.server = ServerProcess(NOTES_SERVER, cwd=self.root)
        self.server.request(1, "initialize", {})

    def tearDown(self) -> None:
        self.server.close()
        self.temp.cleanup()

    def call(self, name: str, arguments: dict | None = None) -> dict:
        return self.server.request(
            2,
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )["result"]

    def test_tools_list(self) -> None:
        response = self.server.request(2, "tools/list")
        names = [tool["name"] for tool in response["result"]["tools"]]
        self.assertEqual(names, ["note_add", "note_search", "note_list"])

    def test_add_list_and_search(self) -> None:
        first = self.call(
            "note_add",
            {"text": "mico uses short prompts", "tags": ["mico", "design"]},
        )
        self.assertFalse(first.get("isError", False))
        self.assertIn("added #1", first["content"][0]["text"])
        self.assertIn("[mico, design]", first["content"][0]["text"])

        second = self.call(
            "note_add",
            {"text": "nix flake offline build", "tags": "nix"},
        )
        self.assertIn("added #2", second["content"][0]["text"])

        listing = self.call("note_list", {"limit": 10})["content"][0]["text"]
        self.assertIn("notes: 2", listing)
        self.assertLess(listing.index("#2"), listing.index("#1"))
        self.assertIn("nix flake offline build", listing)

        search = self.call(
            "note_search",
            {"query": "short prompts"},
        )["content"][0]["text"]
        self.assertIn("matches: 1", search)
        self.assertIn("#1", search)
        self.assertIn("mico uses short prompts", search)

        by_tag = self.call(
            "note_search",
            {"query": "design"},
        )["content"][0]["text"]
        self.assertIn("matches: 1", by_tag)
        self.assertIn("#1", by_tag)

        missing = self.call(
            "note_search",
            {"query": "python"},
        )["content"][0]["text"]
        self.assertEqual(missing, "matches: 0")

        path = self.root / ".mico" / "notes.jsonl"
        self.assertTrue(path.is_file())
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([record["id"] for record in records], [1, 2])
        self.assertEqual(records[0]["tags"], ["mico", "design"])

    def test_note_add_rejects_empty_text(self) -> None:
        result = self.call("note_add", {"text": "   "})
        self.assertTrue(result["isError"])
        self.assertIn("непустой", result["content"][0]["text"])

    def test_note_list_empty(self) -> None:
        text = self.call("note_list")["content"][0]["text"]
        self.assertEqual(text, "notes: 0")

    def test_limits_are_validated(self) -> None:
        result = self.call("note_list", {"limit": 0})
        self.assertTrue(result["isError"])
        self.assertIn("от 1 до 100", result["content"][0]["text"])
        result = self.call("note_search", {"query": "x", "limit": 0})
        self.assertTrue(result["isError"])
        self.assertIn("от 1 до 50", result["content"][0]["text"])

    def test_writes_only_inside_mico(self) -> None:
        self.call("note_add", {"text": "one"})
        files = sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        )
        self.assertEqual(files, [".mico/notes.jsonl"])

    def test_symlinked_mico_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            (self.root / ".mico").symlink_to(outside)
            result = self.call("note_add", {"text": "escape"})
            self.assertTrue(result["isError"])
            self.assertIn("вне workspace", result["content"][0]["text"])
            self.assertFalse((Path(outside) / "notes.jsonl").exists())


class TestNotesHelpers(unittest.TestCase):
    def test_tags_are_normalized(self) -> None:
        self.assertEqual(
            mico_notes._tags(" a, b ,, a "),
            ["a", "b"],
        )
        with self.assertRaisesRegex(ToolError, "Не больше"):
            mico_notes._tags([str(index) for index in range(11)])
        with self.assertRaisesRegex(ToolError, "строкой или списком"):
            mico_notes._tags(5)

    def test_load_skips_broken_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "notes.jsonl"
            path.write_text(
                'not json\n'
                '{"text": "ok", "tags": ["t"], "id": 3}\n'
                '{"tags": []}\n',
                encoding="utf-8",
            )
            notes = mico_notes._load(path)
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["text"], "ok")
        self.assertEqual(notes[0]["id"], 3)


class TestProjectHelpers(unittest.TestCase):
    def test_resolve_path_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            with self.assertRaisesRegex(ToolError, "вне workspace"):
                mico_project._resolve_path("../secret", workspace)

    def test_int_argument_is_validated(self) -> None:
        with self.assertRaisesRegex(ToolError, "целым"):
            mico_project._int_arg({"depth": "2"}, "depth", 2, 1, 8)
        with self.assertRaisesRegex(ToolError, "от 1 до 8"):
            mico_project._int_arg({"depth": 9}, "depth", 2, 1, 8)
