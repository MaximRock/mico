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
    INFO_SECTIONS,
    SCRIPT_TIMEOUT_GRACE,
    SSHError,
    SSHResult,
    build_argv,
    collect_info,
    format_result,
    make_diff,
    parse_remote_readonly,
    read_remote,
    run_remote,
    run_script,
    run_ssh,
    script_remote_command,
    script_risk_labels,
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


def ssh_settings(
    roots=("/var/log", "/etc/nixos"),
    enabled=True,
    identity="~/.ssh/id_test",
    read_roots=None,
    write_roots=None,
):
    return SSHSettings(
        enabled=enabled,
        hosts={
            "srv": SSHHost(
                target="me@example",
                port=2222,
                identity=identity,
                roots=roots,
                read_roots=read_roots,
                write_roots=write_roots,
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
        self.assertIn("IdentitiesOnly=yes", argv)

    def test_build_argv_without_identity_has_no_identities_only(self):
        argv = build_argv(ssh_settings(identity=None), "srv", "uptime")
        self.assertNotIn("-i", argv)
        self.assertNotIn("IdentitiesOnly=yes", argv)

    def test_unknown_host(self):
        with self.assertRaisesRegex(
            SSHError, r"неизвестный хост.*ssh\.hosts.*user@host"
        ):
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
            with self.assertRaisesRegex(SSHError, r"запрещена.*mode build"):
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
        self.assertIn("=== base ===", command)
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

    def test_every_section_is_fixed_script(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "ok\n", ""),
        ) as runner:
            for section in INFO_SECTIONS:
                with self.subTest(section=section):
                    collect_info(ssh_settings(), "srv", section)
                    command = runner.call_args.args[2]
                    self.assertIn(f"=== {section} ===", command)
                    self.assertGreater(len(command), 30)

    def test_empty_section_uses_base(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "ok\n", ""),
        ) as runner:
            collect_info(ssh_settings(), "srv", "  ")
        self.assertIn("=== base ===", runner.call_args.args[2])

    def test_unknown_section_lists_available(self):
        with self.assertRaisesRegex(
            SSHError, r"неизвестная секция.*base.*logs"
        ):
            collect_info(ssh_settings(), "srv", "nope")

    def test_sections_cover_key_topics(self):
        expected = {
            "network": ("ufw", "ss -tulpn", "ip route"),
            "security": ("sshd -T", "fail2ban", "apparmor"),
            "packages": ("dpkg-query", "apt-get -s upgrade", "rpm"),
            "app": ("systemctl status x-ui", "/etc/x-ui", "x-ui -v"),
            "logs": ("journalctl", "dmesg"),
        }
        for section, markers in expected.items():
            command = INFO_SECTIONS[section]
            for marker in markers:
                with self.subTest(section=section, marker=marker):
                    self.assertIn(marker, command)

    def test_app_section_does_not_read_secrets(self):
        command = INFO_SECTIONS["app"]
        self.assertNotIn("install-result.env", command)
        self.assertNotIn("cat /etc/x-ui/x-ui.db", command)


class TestWriteRemote(unittest.TestCase):
    def test_write_shows_diff_and_sends_content(self):
        prompts: list[str] = []

        def confirm(prompt: str) -> bool:
            prompts.append(prompt)
            return True

        with patch(
            "mico.ssh.run_ssh",
            side_effect=[
                SSHResult(0, "old\n", ""),
                SSHResult(0, "", ""),
            ],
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
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "old\n", ""),
        ) as runner:
            with self.assertRaisesRegex(SSHError, "отказ"):
                write_remote(
                    ssh_settings(),
                    "srv",
                    "/etc/nixos/configuration.nix",
                    "new\n",
                    lambda _prompt: False,
                )
        # Запись не ушла: был только предварительный cat для diff.
        self.assertEqual(runner.call_count, 1)

    def test_write_unchanged(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "same\n", ""),
        ) as runner:
            text = write_remote(
                ssh_settings(),
                "srv",
                "/etc/nixos/configuration.nix",
                "same\n",
                lambda _prompt: True,
            )
        self.assertIn("Без изменений", text)
        self.assertEqual(runner.call_count, 1)

    def test_write_root_itself_rejected(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "roots"):
                write_remote(
                    ssh_settings(roots=("/etc/nixos",)),
                    "srv",
                    "/etc/nixos",
                    "x",
                    lambda _prompt: True,
                )
        runner.assert_not_called()


SECRET_PATHS = (
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/sudoers",
    "/etc/sudoers.d/max",
    "/etc/ssh/ssh_host_ed25519_key",
    "/root/.ssh/authorized_keys",
    "/root/.ssh/id_ed25519",
    "/home/max/.ssh/id_ed25519",
    "/root/.gnupg/pubring.kbx",
    "/etc/x-ui/install-result.env",
    "/etc/x-ui/x-ui.db",
    "/etc/x-ui/x-ui.db-wal",
    "/etc/letsencrypt/live/example.com/privkey.pem",
    "/etc/letsencrypt/archive/example.com/privkey1.pem",
    "/etc/ssl/private/key.pem",
    "/root/.acme.sh/acme.sh",
    "/proc/123/environ",
)

ALLOWED_PATHS = (
    "/etc/ssh/sshd_config",
    "/etc/nginx/nginx.conf",
    "/etc/os-release",
    "/etc/x-ui/config.json",
    "/etc/letsencrypt/live/example.com/fullchain.pem",
    "/home/max/.ssh/known_hosts",
)


class TestSecretsAndRoots(unittest.TestCase):
    def test_secrets_blocked_in_read(self):
        settings = ssh_settings(roots=("/",))
        for path in SECRET_PATHS:
            with self.subTest(path=path):
                with patch("mico.ssh.run_ssh") as runner:
                    with self.assertRaisesRegex(SSHError, "секретный"):
                        read_remote(settings, "srv", path)
                runner.assert_not_called()

    def test_secrets_blocked_in_write(self):
        settings = ssh_settings(roots=("/",))
        for path in SECRET_PATHS:
            with self.subTest(path=path):
                with patch("mico.ssh.run_ssh") as runner:
                    with self.assertRaisesRegex(SSHError, "секретный"):
                        write_remote(
                            settings,
                            "srv",
                            path,
                            "x\n",
                            lambda _prompt: True,
                        )
                runner.assert_not_called()

    def test_secrets_blocked_in_plan_run(self):
        host = ssh_settings(roots=("/",)).hosts["srv"]
        for path in SECRET_PATHS:
            with self.subTest(path=path):
                with self.assertRaisesRegex(SSHError, "секретный"):
                    parse_remote_readonly(f"cat {path}", host, "srv")

    def test_allowed_paths_still_readable(self):
        settings = ssh_settings(roots=("/",))
        for path in ALLOWED_PATHS:
            with self.subTest(path=path):
                with patch(
                    "mico.ssh.run_ssh",
                    return_value=SSHResult(0, "ok\n", ""),
                ):
                    self.assertEqual(read_remote(settings, "srv", path), "ok\n")

    def test_read_write_roots_are_separate(self):
        settings = ssh_settings(
            roots=(),
            read_roots=("/var/log",),
            write_roots=("/etc/x-ui",),
        )
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "hello\n", ""),
        ):
            self.assertEqual(
                read_remote(settings, "srv", "/var/log/syslog"), "hello\n"
            )
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "read_roots"):
                read_remote(settings, "srv", "/etc/x-ui/config.json")
        runner.assert_not_called()
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "write_roots"):
                write_remote(
                    settings,
                    "srv",
                    "/var/log/new.log",
                    "x\n",
                    lambda _prompt: True,
                )
        runner.assert_not_called()

    def test_write_inside_write_roots_even_if_not_in_read_roots(self):
        settings = ssh_settings(
            roots=(),
            read_roots=("/var/log",),
            write_roots=("/etc/x-ui",),
        )
        with patch(
            "mico.ssh.run_ssh",
            side_effect=[
                SSHResult(44, "", ""),
                SSHResult(0, "", ""),
            ],
        ) as runner:
            text = write_remote(
                settings,
                "srv",
                "/etc/x-ui/config.json",
                "new\n",
                lambda _prompt: True,
            )
        self.assertIn("Записано", text)
        self.assertEqual(runner.call_count, 2)

    def test_plan_run_uses_read_roots(self):
        host = ssh_settings(
            roots=(),
            read_roots=("/var/log",),
            write_roots=("/etc/x-ui",),
        ).hosts["srv"]
        self.assertTrue(parse_remote_readonly("cat /var/log/syslog", host, "srv"))
        with self.assertRaisesRegex(SSHError, "read_roots"):
            parse_remote_readonly("cat /etc/x-ui/config.json", host, "srv")

    def test_empty_write_roots_blocks_write_but_not_read(self):
        settings = ssh_settings(roots=("/etc",), write_roots=())
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "ok\n", ""),
        ):
            self.assertEqual(read_remote(settings, "srv", "/etc/os-release"), "ok\n")
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "write_roots"):
                write_remote(
                    settings,
                    "srv",
                    "/etc/os-release",
                    "x\n",
                    lambda _prompt: True,
                )
        runner.assert_not_called()


class TestRunScript(unittest.TestCase):
    def test_success_shows_whole_script_and_returns_code(self):
        prompts: list[str] = []

        def confirm(prompt: str) -> bool:
            prompts.append(prompt)
            return True

        script = "echo hi\nsudo apt-get update\n"
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(7, "out\n", "err\n"),
        ) as runner:
            result = run_script(ssh_settings(), "srv", script, confirm)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "out\n")
        self.assertEqual(
            runner.call_args.args[2], script_remote_command(10)
        )
        self.assertEqual(runner.call_args.kwargs["input_text"], script)
        self.assertIn("srv", prompts[0])
        self.assertIn("timeout: 10 с", prompts[0])
        self.assertIn("sudo", prompts[0])
        self.assertIn("apt", prompts[0])
        self.assertIn(script, prompts[0])

    def test_remote_command_cleans_temp_file(self):
        command = script_remote_command(60)
        self.assertIn("mktemp /tmp/.mico-XXXXXX", command)
        self.assertIn("trap 'rm -f \"$tmp\"' EXIT", command)
        self.assertIn("timeout --kill-after=5 60 bash \"$tmp\" < /dev/null", command)

    def test_refused(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "отказ"):
                run_script(
                    ssh_settings(),
                    "srv",
                    "echo hi\n",
                    lambda _prompt: False,
                )
        runner.assert_not_called()

    def test_no_confirm_callable_refused(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "отказ"):
                run_script(ssh_settings(), "srv", "echo hi\n", None)
        runner.assert_not_called()

    def test_too_long_refused_before_prompt(self):
        prompts: list[str] = []
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "слишком длинный"):
                run_script(
                    ssh_settings(),
                    "srv",
                    "x" * (20 * 1024 + 1),
                    lambda prompt: prompts.append(prompt) or True,
                )
        runner.assert_not_called()
        self.assertEqual(prompts, [])

    def test_exactly_limit_bytes_allowed(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "", ""),
        ):
            result = run_script(
                ssh_settings(),
                "srv",
                "x" * (20 * 1024),
                lambda _prompt: True,
            )
        self.assertEqual(result.returncode, 0)

    def test_empty_script_rejected(self):
        with self.assertRaisesRegex(SSHError, "script"):
            run_script(ssh_settings(), "srv", "  \n ", lambda _p: True)

    def test_timeout_range(self):
        for bad in (0, 901, -1):
            with self.subTest(timeout=bad):
                with patch("mico.ssh.run_ssh") as runner:
                    with self.assertRaisesRegex(SSHError, "timeout"):
                        run_script(
                            ssh_settings(),
                            "srv",
                            "echo hi\n",
                            lambda _p: True,
                            timeout=bad,
                        )
                runner.assert_not_called()

    def test_timeout_passed_to_run_ssh(self):
        with patch(
            "mico.ssh.run_ssh",
            return_value=SSHResult(0, "", ""),
        ) as runner:
            run_script(
                ssh_settings(),
                "srv",
                "echo hi\n",
                lambda _p: True,
                timeout=900,
            )
        self.assertEqual(
            runner.call_args.kwargs["timeout"], 900 + SCRIPT_TIMEOUT_GRACE
        )
        self.assertIn("timeout --kill-after=5 900", runner.call_args.args[2])

    def test_run_remote_timeout_range(self):
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(SSHError, "timeout"):
                run_remote(ssh_settings(), "srv", "uptime", "build", timeout=901)
        runner.assert_not_called()

    def test_risk_labels(self):
        labels = script_risk_labels(
            "curl -s https://x | sudo bash\napt-get update\nufw allow 22\n"
        )
        self.assertIn("curl", labels)
        self.assertIn("sudo", labels)
        self.assertIn("bash", labels)
        self.assertIn("apt", labels)
        self.assertIn("ufw", labels)
        self.assertEqual(script_risk_labels("echo hello\n"), [])


class TestSSHTool(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = ssh_settings()

    def tearDown(self):
        self.temp.cleanup()

    def context(
        self, mode="build", ssh=None, confirm_remote=None, confirm_ssh=None
    ):
        return ToolContext(
            workspace=self.root,
            mode=mode,
            ssh=self.settings if ssh is None else ssh,
            confirm_remote=confirm_remote,
            confirm_ssh=confirm_ssh,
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
        self.assertNotIn(
            "script",
            plan["ssh"].parameters["properties"]["action"]["enum"],
        )
        self.assertIn(
            "script",
            build["ssh"].parameters["properties"]["action"]["enum"],
        )
        self.assertIn(
            "timeout",
            build["ssh"].parameters["properties"],
        )
        self.assertIn(
            "script",
            build["ssh"].parameters["properties"],
        )
        self.assertEqual(
            plan["ssh"].parameters["properties"]["section"]["enum"],
            list(INFO_SECTIONS),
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
        ) as collector:
            result = run_tool(
                registry,
                self.context(),
                "ssh",
                {"action": "info", "host": "srv"},
            )
        self.assertIn("info", result)
        self.assertEqual(collector.call_args.args[2], "base")

    def test_info_section(self):
        registry = default_tools("build", ssh=self.settings)
        with patch(
            "mico.tools.collect_info",
            return_value=SSHResult(0, "net\n", ""),
        ) as collector:
            result = run_tool(
                registry,
                self.context(),
                "ssh",
                {"action": "info", "host": "srv", "section": "network"},
            )
        self.assertIn("net", result)
        self.assertEqual(collector.call_args.args[2], "network")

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
                self.context(mode="plan", confirm_ssh=confirm),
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
        ) as runner:
            run_tool(
                registry,
                self.context(confirm_ssh=lambda _prompt: True),
                "ssh",
                {"action": "run", "host": "srv", "command": "uptime"},
            )
        self.assertIsNone(runner.call_args.kwargs["timeout"])

    def test_build_run_timeout_passed_through(self):
        registry = default_tools("build", ssh=self.settings)
        with patch(
            "mico.tools.run_remote",
            return_value=SSHResult(0, "ok\n", ""),
        ) as runner:
            run_tool(
                registry,
                self.context(confirm_ssh=lambda _prompt: True),
                "ssh",
                {
                    "action": "run",
                    "host": "srv",
                    "command": "sleep 5",
                    "timeout": 300,
                },
            )
        self.assertEqual(runner.call_args.kwargs["timeout"], 300)

    def test_build_run_bad_timeout_rejected_before_confirm(self):
        registry = default_tools("build", ssh=self.settings)
        for bad in (0, 901, -5, "abc", True):
            with self.subTest(timeout=bad):
                with patch("mico.tools.run_remote") as runner:
                    with self.assertRaisesRegex(ToolError, "timeout"):
                        run_tool(
                            registry,
                            self.context(confirm_ssh=lambda _p: True),
                            "ssh",
                            {
                                "action": "run",
                                "host": "srv",
                                "command": "uptime",
                                "timeout": bad,
                            },
                        )
                runner.assert_not_called()

    def test_build_run_refused(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_remote") as runner:
            with self.assertRaisesRegex(ToolError, "отказ"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=lambda _prompt: False),
                    "ssh",
                    {"action": "run", "host": "srv", "command": "uptime"},
                )
        runner.assert_not_called()

    def test_build_run_without_confirm_explains_repl(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_remote") as runner:
            with self.assertRaisesRegex(ToolError, r"REPL.*-p"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=None),
                    "ssh",
                    {"action": "run", "host": "srv", "command": "uptime"},
                )
        runner.assert_not_called()

    def test_confirm_remote_does_not_confirm_ssh(self):
        # --yes-remote (confirm_remote=True) не должен подтверждать SSH.
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_remote") as runner:
            with self.assertRaisesRegex(ToolError, r"REPL.*-p"):
                run_tool(
                    registry,
                    self.context(
                        confirm_remote=lambda _prompt: True,
                        confirm_ssh=None,
                    ),
                    "ssh",
                    {"action": "run", "host": "srv", "command": "uptime"},
                )
        runner.assert_not_called()

    def test_plan_write_rejected(self):
        registry = default_tools("plan", ssh=self.settings)
        with patch("mico.tools.write_remote") as writer:
            with self.assertRaisesRegex(ToolError, r"только в build.*mode build"):
                run_tool(
                    registry,
                    self.context(mode="plan", confirm_ssh=lambda _p: True),
                    "ssh",
                    {
                        "action": "write",
                        "host": "srv",
                        "path": "/etc/nixos/x",
                        "content": "x",
                    },
                )
        writer.assert_not_called()

    def test_build_write_uses_confirm_ssh(self):
        def confirm(prompt: str) -> bool:
            return True

        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.write_remote", return_value="saved") as writer:
            result = run_tool(
                registry,
                self.context(confirm_ssh=confirm),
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
        self.assertIs(writer.call_args.args[4], confirm)

    def test_build_write_without_confirm_ssh_explains_repl(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.write_remote") as writer:
            with self.assertRaisesRegex(ToolError, r"REPL.*-p"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=None),
                    "ssh",
                    {
                        "action": "write",
                        "host": "srv",
                        "path": "/etc/nixos/x",
                        "content": "x",
                    },
                )
        writer.assert_not_called()

    def test_script_success(self):
        def confirm(prompt: str) -> bool:
            return True

        registry = default_tools("build", ssh=self.settings)
        with patch(
            "mico.tools.run_script",
            return_value=SSHResult(0, "done\n", ""),
        ) as runner:
            result = run_tool(
                registry,
                self.context(confirm_ssh=confirm),
                "ssh",
                {
                    "action": "script",
                    "host": "srv",
                    "script": "echo done\n",
                    "timeout": 120,
                },
            )
        self.assertIn("done", result)
        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[1], "srv")
        self.assertEqual(runner.call_args.args[2], "echo done\n")
        self.assertIs(runner.call_args.args[3], confirm)
        self.assertEqual(runner.call_args.kwargs["timeout"], 120)

    def test_script_refused_by_user(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(ToolError, "отказ"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=lambda _p: False),
                    "ssh",
                    {
                        "action": "script",
                        "host": "srv",
                        "script": "echo done\n",
                    },
                )
        runner.assert_not_called()

    def test_script_in_plan_rejected(self):
        registry = default_tools("plan", ssh=self.settings)
        with patch("mico.tools.run_script") as runner:
            with self.assertRaisesRegex(ToolError, r"только в build.*mode build"):
                run_tool(
                    registry,
                    self.context(mode="plan", confirm_ssh=lambda _p: True),
                    "ssh",
                    {
                        "action": "script",
                        "host": "srv",
                        "script": "echo done\n",
                    },
                )
        runner.assert_not_called()

    def test_script_too_long_rejected(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.ssh.run_ssh") as runner:
            with self.assertRaisesRegex(ToolError, "слишком длинный"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=lambda _p: True),
                    "ssh",
                    {
                        "action": "script",
                        "host": "srv",
                        "script": "x" * (20 * 1024 + 1),
                    },
                )
        runner.assert_not_called()

    def test_script_without_confirm_ssh_explains_repl(self):
        registry = default_tools("build", ssh=self.settings)
        with patch("mico.tools.run_script") as runner:
            with self.assertRaisesRegex(ToolError, r"REPL.*-p"):
                run_tool(
                    registry,
                    self.context(confirm_ssh=None),
                    "ssh",
                    {
                        "action": "script",
                        "host": "srv",
                        "script": "echo done\n",
                    },
                )
        runner.assert_not_called()

    def test_script_missing_text(self):
        registry = default_tools("build", ssh=self.settings)
        with self.assertRaisesRegex(ToolError, "script"):
            run_tool(
                registry,
                self.context(confirm_ssh=lambda _p: True),
                "ssh",
                {"action": "script", "host": "srv"},
            )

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
    def _repl_context(self, *arguments: str, cwd: str | None = None):
        with tempfile.TemporaryDirectory() as temporary:
            folder = cwd or temporary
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
                        folder,
                        *arguments,
                    ]
                )
            return repl.call_args.args[5]

    def test_repl_yes_remote_enables_auto_confirm_for_mcp_only(self):
        context = self._repl_context("--yes-remote")
        # MCP: автоматически да, но ход это не одобряет.
        self.assertTrue(context.confirm_remote("Записать?"))
        self.assertFalse(context.approvals.turn_approved)
        # SSH: --yes-remote не помогает, всё равно спрашивает y/N.
        with patch("builtins.input", return_value="y"):
            self.assertTrue(context.confirm_ssh("Выполнить?"))
        self.assertTrue(context.approvals.turn_approved)
        # В этом же ходе второй вызов уже без вопроса.
        with patch(
            "builtins.input",
            side_effect=AssertionError("не должен спрашивать"),
        ):
            self.assertTrue(context.confirm_ssh("Выполнить ещё?"))
        context.approvals.reset_turn()
        with patch("builtins.input", return_value="n"):
            self.assertFalse(context.confirm_ssh("После сброса?"))

    def test_repl_confirm_asks_once_per_turn_for_local_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            context = self._repl_context("--mode", "build", cwd=temporary)
            registry = default_tools("build")
            errors = io.StringIO()
            with patch("builtins.input", return_value="y") as ask, redirect_stderr(
                errors
            ):
                run_tool(
                    registry,
                    context,
                    "write_file",
                    {"path": "a.txt", "content": "one\n"},
                )
                run_tool(
                    registry,
                    context,
                    "write_file",
                    {"path": "b.txt", "content": "two\n"},
                )
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(
                (Path(temporary) / "a.txt").read_text(encoding="utf-8"),
                "one\n",
            )
            self.assertEqual(
                (Path(temporary) / "b.txt").read_text(encoding="utf-8"),
                "two\n",
            )
            self.assertTrue(context.approvals.turn_approved)

            context.approvals.reset_turn()
            with patch("builtins.input", return_value="n"), redirect_stderr(
                errors
            ):
                with self.assertRaisesRegex(ToolError, "Отказ"):
                    run_tool(
                        registry,
                        context,
                        "write_file",
                        {"path": "c.txt", "content": "three\n"},
                    )
            self.assertFalse((Path(temporary) / "c.txt").exists())

    def test_repl_auto_confirm_skips_all_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            context = self._repl_context("--mode", "build", cwd=temporary)
            context.approvals.auto = True
            registry = default_tools("build")
            with patch(
                "builtins.input",
                side_effect=AssertionError("не должен спрашивать"),
            ):
                run_tool(
                    registry,
                    context,
                    "write_file",
                    {"path": "auto.txt", "content": "ok\n"},
                )
                self.assertTrue(context.confirm("локально?"))
                self.assertTrue(context.confirm_ssh("ssh?"))
                self.assertTrue(context.confirm_remote("mcp?"))
            self.assertEqual(
                (Path(temporary) / "auto.txt").read_text(encoding="utf-8"),
                "ok\n",
            )

    def test_one_shot_ssh_confirm_is_none_but_mcp_auto(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.json"
            config.write_text("{}", encoding="utf-8")
            output = io.StringIO()
            with patch("mico.__main__._run_once", return_value=0) as once, (
                redirect_stdout(output)
            ), redirect_stderr(output):
                result = main(
                    [
                        "--config",
                        str(config),
                        "--cwd",
                        temporary,
                        "-p",
                        "привет",
                        "--yes-remote",
                    ]
                )
            self.assertEqual(result, 0)
            context = once.call_args.args[5]
            self.assertIsNone(context.confirm_ssh)
            self.assertTrue(context.confirm_remote("MCP-вызов?"))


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
        self.assertIn("info по секциям", text)
        self.assertIn("read-only", text)
        self.assertIn("Запись в plan запрещена", text)
        self.assertIn("имя из ssh.hosts", text)
        self.assertIn("Секреты не читай и не печатай", text)

    def test_build_rule(self):
        text = system_prompt(Path("/tmp"), "build", ssh=True)
        self.assertIn("info по секциям", text)
        self.assertIn("write", text)
        self.assertIn("script", text)
        self.assertIn("только в build", text)
        self.assertIn("имя из ssh.hosts", text)
        self.assertIn("не печатай секреты", text)

    def test_absent_rule(self):
        text = system_prompt(Path("/tmp"), "build", ssh=False)
        self.assertNotIn("инструмент ssh", text)
