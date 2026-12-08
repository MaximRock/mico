from __future__ import annotations

import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mico.__main__ import main
from mico.config import SSHHost, SSHSettings
from mico.ssh import (
    SSHError,
    SSHResult,
    build_argv,
    collect_info,
    format_result,
    make_diff,
    parse_remote_readonly,
    read_remote,
    run_remote,
    run_ssh,
    validate_path,
    write_remote,
)
from mico.tools import (
    ToolContext,
    ToolError,
    default_tools,
    run_tool,
    system_prompt,
)


def ssh_settings(roots=("/var/log", "/etc/nixos"), enabled=True):
    return SSHSettings(
        enabled=enabled,
        hosts={
            "srv": SSHHost(
                target="me@example",
                port=2222,
                identity="~/.ssh/id_test",
                roots=roots,
            )
        },
        connect_timeout=5,
        command_timeout=10,
    )


class TestSSHArgv(unittest.TestCase):
    def test_build_argv(self):
        argv = build_argv(ssh_settings(), "srv", "uname -a")
        self.assertEqual(
            argv[:9],
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=5",
                "-p",
                "2222",
            ],
        )
        self.assertEqual(argv[-2:], ["me@example", "uname -a"])
        self.assertEqual(
            argv[argv.index("-i") + 1],
            str(Path("~/.ssh/id_test").expanduser()),
        )

    def test_unknown_host(self):
        with self.assertRaisesRegex(SSHError, "неизвестный хост"):
            build_argv(ssh_settings(), "other", "uptime")

    def test_bad_remote_command(self):
        with self.assertRaisesRegex(SSHError, "пустая"):
            build_argv(ssh_settings(), "srv", "   ")

    def test_connect_timeout_is_rounded_up(self):
        settings = ssh_settings()
        settings = SSHSettings(
            enabled=settings.enabled,
            hosts=settings.hosts,
            connect_timeout=1.2,
            command_timeout=10,
        )
        argv = build_argv(settings, "srv", "uptime")
        self.assertIn("ConnectTimeout=2", argv)


class TestRunSSH(unittest.TestCase):
    def test_run_ssh(self):
        completed = subprocess.CompletedProcess(["ssh"], 0, "ok\n", "")
        with patch("mico.ssh.subprocess.run", return_value=completed) as runner:
            result = run_ssh(ssh_settings(), "srv", "hostname")
        self.assertEqual(result, SSHResult(0, "ok\n", ""))
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 10)
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)

    def test_run_ssh_timeout(self):
        with patch(
            "mico.ssh.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["ssh"], 10),
        ):
            with self.assertRaisesRegex(SSHError, "таймаут"):
                run_ssh(ssh_settings(), "srv", "hostname")

    def test_run_ssh_os_error(self):
        with patch("mico.ssh.subprocess.run", side_effect=OSError("no ssh")):
            with self.assertRaisesRegex(SSHError, "Не могу запустить ssh"):
                run_ssh(ssh_settings(), "srv", "hostname")


class TestPaths(unittest.TestCase):
    def test_path_inside_roots(self):
        roots = ("/var/log", "/etc/nixos")
        self.assertEqual(
            validate_path("/var/log/syslog", roots, "srv"),
            "/var/log/syslog",
        )
        self.assertEqual(validate_path("/var/log", roots, "srv"), "/var/log")
        self.assertEqual(
            validate_path("/etc/nixos/../nixos/configuration.nix", roots, "srv"),
            "/etc/nixos/configuration.nix",
        )

    def test_path_outside_roots(self):
        for path in ("/etc/passwd", "/var/log2/x", "relative", "../x"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(SSHError, "путь"):
                    validate_path(path, ("/var/log",), "srv")

    def test_empty_roots(self):
        with self.assertRaisesRegex(SSHError, "roots"):
            validate_path("/etc/passwd", (), "srv")

    def test_root_slash(self):
        self.assertEqual(validate_path("/etc/passwd", ("/",), "srv"), "/etc/passwd")


class TestRemoteReadOnly(unittest.TestCase):
    def test_allowed_readonly(self):
        host = ssh_settings().hosts["srv"]
        for command in (
            "cat /var/log/syslog",
            "ls -la /var/log",
            "git status",
        ):
            with self.subTest(command=command):
                self.assertTrue(parse_remote_readonly(command, host, "srv"))

    def test_rejected(self):
        host = ssh_settings().hosts["srv"]
        for command in (
            "cat /etc/passwd",
            "cat relative",
            "rm -rf /",
            "systemctl restart nginx",
        ):
            with self.subTest(command=command):
                with self.assertRaises(SSHError):
                    parse_remote_readonly(command, host, "srv")


class TestRemoteRead(unittest.TestCase):
    def test_read_remote(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "hello\n", ""),
        ) as runner:
            text = read_remote(ssh_settings(), "srv", "/var/log/syslog")
        self.assertEqual(text, "hello\n")
        self.assertIn("cat --", runner.call_args.args[2])

    def test_read_remote_error(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(1, "", "permission denied"),
        ):
            with self.assertRaisesRegex(SSHError, "permission denied"):
                read_remote(ssh_settings(), "srv", "/var/log/syslog")

    def test_read_remote_missing_ok(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(44, "", ""),
        ):
            self.assertEqual(
                read_remote(
                    ssh_settings(),
                    "srv",
                    "/etc/nixos/new.nix",
                    missing_ok=True,
                ),
                "",
            )

    def test_read_remote_outside_roots(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "roots"):
                read_remote(ssh_settings(), "srv", "/etc/passwd")
        runner.assert_not_called()


class TestRemoteRun(unittest.TestCase):
    def test_plan_readonly_is_whitelisted(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "ok\n", ""),
        ) as runner:
            result = run_remote(
                ssh_settings(),
                "srv",
                "cat /var/log/syslog",
                "plan",
            )
        self.assertEqual(result.stdout, "ok\n")
        self.assertEqual(runner.call_args.args[2], "cat /var/log/syslog")

    def test_plan_rejects_dangerous_command(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "запрещена"):
                run_remote(ssh_settings(), "srv", "rm -rf /", "plan")
        runner.assert_not_called()

    def test_build_allows_any_command(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "", ""),
        ) as runner:
            run_remote(
                ssh_settings(),
                "srv",
                "systemctl restart nginx",
                "build",
            )
        self.assertEqual(
            runner.call_args.args[2],
            "systemctl restart nginx",
        )

    def test_command_too_long(self):
        with self.assertRaisesRegex(SSHError, "слишком длинная"):
            run_remote(ssh_settings(), "srv", "x" * 5000, "build")


class TestCollectInfo(unittest.TestCase):
    def test_info_script(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "srv\n", ""),
        ) as runner:
            result = collect_info(ssh_settings(), "srv")
        self.assertEqual(result.stdout, "srv\n")
        command = runner.call_args.args[2]
        for marker in (
            "hostname",
            "uname",
            "os-release",
            "uptime",
            "memory",
            "disks",
            "failed units",
            "nixos-version",
            "generations",
            "ports",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, command)


class TestWriteRemote(unittest.TestCase):
    def test_write_shows_diff_and_sends_content(self):
        prompts: list[str] = []

        def confirm(prompt: str) -> bool:
            prompts.append(prompt)
            return True

        with patch("mico.ssh.read_remote", return_value="old\n"), patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "", ""),
        ) as runner:
            text = write_remote(
                ssh_settings(),
                "srv",
                "/etc/nixos/configuration.nix",
                "new\n",
                confirm,
            )
        self.assertIn("Записано", text)
        self.assertIn("-old", prompts[0])
        self.assertIn("+new", prompts[0])
        self.assertEqual(runner.call_args.kwargs["input_text"], "new\n")
        command = runner.call_args.args[2]
        self.assertIn(".mico-", command)
        self.assertIn("mv", command)

    def test_write_refused(self):
        with patch("mico.ssh.read_remote", return_value="old\n"), patch(
            "mico.ssh.run_ssh"
        ) as runner:
            with self.assertRaisesRegex(SSHError, "отказ"):
                write_remote(
                    ssh_settings(),
                    "srv",
                    "/etc/nixos/configuration.nix",
                    "new\n",
                    lambda _prompt: False,
                )
        runner.assert_not_called()

    def test_write_unchanged(self):
        with patch("mico.ssh.read_remote", return_value="same\n"), patch(
            "mico.ssh.run_ssh"
        ) as runner:
            text = write_remote(
                ssh_settings(),
                "srv",
                "/etc/nixos/configuration.nix",
                "same\n",
                lambda _prompt: True,
            )
        self.assertIn("Без изменений", text)
        runner.assert_not_called()

    def test_write_root_itself_rejected(self):
        with patch("mico.ssh.read_remote") as reader:
            with self.assertRaisesRegex(SSHError, "roots"):
                write_remote(
                    ssh_settings(roots=("/etc/nixos",)),
                    "srv",
                    "/etc/nixos",
                    "x",
                    lambda _prompt: True,
                )
        reader.assert_not_called()


class TestSSHTool(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = ssh_settings()

    def tearDown(self):
        self.temp.cleanup()

    def context(self, mode="build", ssh=None, confirm_remote=None):
        return ToolContext(
            workspace=self.root,
            mode=mode,
            ssh=self.settings if ssh is None else ssh,
            confirm_remote=confirm_remote,
        )

    def test_tool_schema_depends_on_mode(self):
        plan = default_tools("plan", ssh=self.settings)
        build = default_tools("build", ssh=self.settings)
        self.assertIn("ssh", plan)
        self.assertIn("ssh", build)
        self.assertNotIn(
            "write",
            plan["ssh"].parameters["properties"]["action"]["enum"],
        )
        self.assertIn(
            "write",
            build["ssh"].parameters["properties"]["action"]["enum"],
        )
        self.assertEqual(build["ssh"].group, "ssh")
        self.assertTrue(build["ssh"].mutates)

    def test_tool_absent_when_disabled(self):
        self.assertNotIn("ssh", default_tools("build"))
        self.assertNotIn("ssh", default_tools("build", ssh=False))

    def test_info(self):
        registry = default_tools("build", ssh=self.settings)
        with patch(
            "mico.tools.collect_info",
            return_value=SSHResult(0, "info\n", ""),
        ):
            result = run_tool(
                registry,
                self.context(),
                "ssh",
                {"action": "info", "host": "srv"},
            )
        self.assertIn("info", result)

    def test_read(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.read_remote", return_value="hello\n"):
            result = run_tool(
                registry,
                self.context(),
                "ssh",
                {"action": "read", "host": "srv", "path": "/var/log/x"},
            )
        self.assertEqual(result, "hello\n")

    def test_plan_run_does_not_confirm(self):
        calls: list[str] = []

        def confirm(prompt: str) -> bool:
            calls.append(prompt)
            return True

        registry = default_tools("plan", ssh=self.settings)
        with patch(
            "mico.tools.run_remote",
            return_value=SSHResult(0, "ok\n", ""),
        ):
            result = run_tool(
                registry,
                self.context(mode="plan", confirm_remote=confirm),
                "ssh",
                {
                    "action": "run",
                    "host": "srv",
                    "command": "cat /var/log/x",
                },
            )
        self.assertIn("ok", result)
        self.assertEqual(calls, [])

    def test_build_run_confirms(self):
        registry = default_tools("build", ssh=self.settings)
        with patch(
            "mico.tools.run_remote",
            return_value=SSHResult(0, "ok\n", ""),
        ):
            run_tool(
                registry,
                self.context(confirm_remote=lambda _prompt: True),
                "ssh",
                {"action": "run", "host": "srv", "command": "uptime"},
            )

    def test_build_run_refused(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_remote") as runner:
            with self.assertRaisesRegex(ToolError, "отказ"):
                run_tool(
                    registry,
                    self.context(confirm_remote=lambda _prompt: False),
                    "ssh",
                    {"action": "run", "host": "srv", "command": "uptime"},
                )
        runner.assert_not_called()

    def test_build_run_without_confirm_denied(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_remote") as runner:
            with self.assertRaisesRegex(ToolError, "отказ"):
                run_tool(
                    registry,
                    self.context(confirm_remote=None),
                    "ssh",
                    {"action": "run", "host": "srv", "command": "uptime"},
                )
        runner.assert_not_called()

    def test_plan_write_rejected(self):
        registry = default_tools("plan", ssh=self.settings)
        with patch("mico.tools.write_remote") as writer:
            with self.assertRaisesRegex(ToolError, "только в build"):
                run_tool(
                    registry,
                    self.context(mode="plan", confirm_remote=lambda _p: True),
                    "ssh",
                    {
                        "action": "write",
                        "host": "srv",
                        "path": "/etc/nixos/x",
                        "content": "x",
                    },
                )
        writer.assert_not_called()

    def test_build_write(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.write_remote", return_value="saved") as writer:
            result = run_tool(
                registry,
                self.context(confirm_remote=lambda _p: True),
                "ssh",
                {
                    "action": "write",
                    "host": "srv",
                    "path": "/etc/nixos/x",
                    "content": "x",
                },
            )
        self.assertEqual(result, "saved")
        writer.assert_called_once()
        self.assertEqual(writer.call_args.args[1], "srv")
        self.assertEqual(writer.call_args.args[2], "/etc/nixos/x")
        self.assertEqual(writer.call_args.args[3], "x")

    def test_ssh_disabled(self):
        registry = default_tools("build", ssh=True)
        context = ToolContext(
            workspace=self.root,
            ssh=SSHSettings(enabled=False),
        )
        with self.assertRaisesRegex(ToolError, "отключён"):
            run_tool(
                registry,
                context,
                "ssh",
                {"action": "info", "host": "srv"},
            )

    def test_unknown_host(self):
        registry = default_tools("build", ssh=self.settings)
        with self.assertRaisesRegex(ToolError, "неизвестный хост"):
            run_tool(
                registry,
                self.context(),
                "ssh",
                {"action": "info", "host": "other"},
            )

    def test_missing_arguments(self):
        registry = default_tools("build", ssh=self.settings)
        for arguments, pattern in (
            ({"action": "read", "host": "srv"}, "path"),
            ({"action": "run", "host": "srv"}, "command"),
            (
                {"action": "write", "host": "srv", "path": "/etc/nixos/x"},
                "content",
            ),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ToolError, pattern):
                    run_tool(registry, self.context(), "ssh", arguments)


class TestMainRemoteFlag(unittest.TestCase):
    def test_repl_yes_remote_enables_auto_confirm(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.json"
            config.write_text("{}", encoding="utf-8")
            output = io.StringIO()
            with patch("mico.__main__._run_repl") as repl, redirect_stdout(
                output
            ), redirect_stderr(output):
                main(
                    [
                        "--config",
                        str(config),
                        "--cwd",
                        temporary,
                        "--yes-remote",
                    ]
                )
            context = repl.call_args.args[5]
            self.assertTrue(context.confirm_remote("Записать?"))


class TestDiffAndFormat(unittest.TestCase):
    def test_diff(self):
        diff = make_diff("/etc/x", "a\n", "b\n")
        self.assertIn("-a", diff)
        self.assertIn("+b", diff)

    def test_format_result(self):
        text = format_result(SSHResult(1, "out\n", "err\n"))
        self.assertIn("код: 1", text)
        self.assertIn("out", text)
        self.assertIn("err", text)


class TestSystemPromptSSH(unittest.TestCase):
    def test_plan_rule(self):
        text = system_prompt(Path("/tmp"), "plan", ssh=True)
        self.assertIn("read-only", text)
        self.assertIn("Запись в plan запрещена", text)

    def test_build_rule(self):
        text = system_prompt(Path("/tmp"), "build", ssh=True)
        self.assertIn("write", text)

    def test_absent_rule(self):
        text = system_prompt(Path("/tmp"), "build", ssh=False)
        self.assertNotIn("инструмент ssh", text)
