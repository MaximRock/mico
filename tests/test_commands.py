from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.commands import CommandError, parse_readonly, run_readonly


class TestParseReadonly(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "README.md").write_text("hello\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def assert_allowed(self, command: str) -> list[str]:
        return parse_readonly(command, self.root)

    def assert_rejected(self, command: str, pattern: str = "") -> None:
        with self.assertRaisesRegex(CommandError, pattern):
            parse_readonly(command, self.root)

    def test_system_commands(self):
        for command in (
            "uname",
            "uname -a",
            "id",
            "id -u root",
            "whoami",
            "hostname",
            "hostname -f",
            "uptime",
            "uptime -p",
            "date",
            "date -u",
            "date +%Y-%m-%d",
            "date -d 'next week'",
            "free -h",
            "df -h",
            "df -B1M",
            "df /",
            "nixos-version --json",
        ):
            with self.subTest(command=command):
                self.assertTrue(self.assert_allowed(command))

    def test_system_mutating_arguments_rejected(self):
        self.assert_rejected("hostname new-name", "запрещён")
        self.assert_rejected("date -s 12:00", "запрещён")
        self.assert_rejected("date -r /etc/passwd", "запрещён")
        self.assert_rejected("free -s 1", "запрещён")
        self.assert_rejected("whoami extra", "запрещён")
        self.assert_rejected("uname /etc/passwd", "запрещён")

    def test_file_commands_inside_project(self):
        for command in (
            "ls",
            "ls -la",
            "ls --color=auto",
            "cat README.md",
            "cat src/../README.md",
            "cat /etc/os-release",
            "head -n 1 README.md",
            "head --lines=1 README.md",
            "tail -n 1 README.md",
            "wc -l README.md",
            "stat -c %s README.md",
            "file -b README.md",
            "du -d 1 .",
        ):
            with self.subTest(command=command):
                self.assertTrue(self.assert_allowed(command))

    def test_file_commands_outside_project_rejected(self):
        for command in (
            "cat /etc/shadow",
            "cat ../secret",
            "cat /etc/os-release/../shadow",
            "ls /etc",
            "head -n 2 /etc/passwd",
            "stat -c %s /etc/passwd",
            "du -d 1 /etc",
            "ls --color /etc",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command, "вне проекта")

    def test_file_flags_with_values(self):
        self.assert_allowed("head -n 2 README.md")
        self.assert_allowed("tail --lines 2 README.md")
        self.assert_allowed("stat --format=%s README.md")
        self.assert_allowed("du --max-depth 1 .")
        self.assert_rejected("head -n", "значение")
        self.assert_rejected("tail -f README.md", "запрещён")
        self.assert_rejected("file -f README.md", "запрещён")
        self.assert_rejected("file -fREADME.md", "запрещён")
        self.assert_rejected("du -XREADME.md .", "запрещён")
        self.assert_rejected("du --files0-from=/etc/passwd .", "запрещён")
        self.assert_rejected("cat -", "stdin")

    def test_git_readonly_commands(self):
        for command in (
            "git status",
            "git status --short",
            "git diff",
            "git diff --stat -- src",
            "git log -n 2 --oneline",
            "git show HEAD --stat",
            "git branch",
            "git branch -a",
            "git branch -av",
            "git branch --list feature",
            "git remote",
            "git remote -v",
            "git rev-parse HEAD",
            "git ls-files src",
        ):
            with self.subTest(command=command):
                self.assertTrue(self.assert_allowed(command))

    def test_git_mutating_commands_and_flags_rejected(self):
        for command in (
            "git checkout main",
            "git reset --hard",
            "git commit -m x",
            "git branch new",
            "git remote add origin x",
            "git diff --output=/tmp/x",
            "git log --ext-diff",
            "git diff --textconv",
            "git diff --no-index a b",
            "git status /etc/passwd",
            "git status ../outside",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command)

    def test_systemctl_readonly(self):
        for command in (
            "systemctl status sshd",
            "systemctl show sshd",
            "systemctl cat sshd",
            "systemctl list-units --all",
            "systemctl list-unit-files",
            "systemctl is-active sshd",
            "systemctl is-enabled sshd",
        ):
            with self.subTest(command=command):
                self.assertTrue(self.assert_allowed(command))

    def test_systemctl_mutating_rejected(self):
        for command in (
            "systemctl start sshd",
            "systemctl stop sshd",
            "systemctl restart sshd",
            "systemctl enable sshd",
            "systemctl daemon-reload",
            "systemctl",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command)

    def test_journalctl(self):
        self.assertEqual(
            parse_readonly("journalctl -u ssh.service -n 10 --no-pager", self.root),
            ["journalctl", "-u", "ssh.service", "-n", "10", "--no-pager"],
        )
        self.assertEqual(
            parse_readonly("journalctl -u ssh.service", self.root),
            ["journalctl", "-u", "ssh.service", "-n", "50", "--no-pager"],
        )
        self.assertEqual(
            parse_readonly("journalctl -u ssh.service -n10", self.root),
            ["journalctl", "-u", "ssh.service", "-n10", "--no-pager"],
        )
        for command in (
            "journalctl -u ssh.service -n 101",
            "journalctl -u ssh.service -n abc",
            "journalctl -u ../../etc/passwd",
            "journalctl --vacuum-size=1G",
            "journalctl -u ssh.service -o json",
            "journalctl -n 10",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command)

    def test_shell_operators_rejected(self):
        for command in (
            "ls; id",
            "ls | cat",
            "ls & id",
            "ls > out",
            "cat < README.md",
            "cat $(pwd)",
            "cat `pwd`",
            "ls\nid",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command, "shell-оператор|переводы строк")

    def test_forbidden_commands_rejected(self):
        for command in (
            "sudo id",
            "rm README.md",
            "mv README.md x",
            "cp README.md x",
            "chmod 600 README.md",
            "kill 1",
            "find . -delete",
            "env",
            "printenv",
        ):
            with self.subTest(command=command):
                self.assert_rejected(command, "запрещена")

    def test_unknown_command_rejected(self):
        self.assert_rejected("echo hello", "белый список")
        self.assert_rejected("/bin/ls", "белый список")

    def test_empty_and_long_commands_rejected(self):
        self.assert_rejected("", "пустая")
        self.assert_rejected("   ", "пустая")
        self.assert_rejected("uname " + "a" * 1000, "длинная")


class TestRunReadonly(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "hello.txt").write_text("привет\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_runs_without_shell(self):
        result = run_readonly("cat hello.txt", self.root)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "привет\n")
        self.assertEqual(result.stderr, "")

    def test_timeout(self):
        with patch(
            "mico.commands.subprocess.run",
            side_effect=subprocess.TimeoutExpired("cmd", 1),
        ):
            with self.assertRaisesRegex(CommandError, "таймаут"):
                run_readonly("uname -a", self.root, timeout=1)

    def test_os_error(self):
        with patch(
            "mico.commands.subprocess.run",
            side_effect=OSError("нет команды"),
        ):
            with self.assertRaisesRegex(CommandError, "Не могу запустить"):
                run_readonly("uname -a", self.root)


if __name__ == "__main__":
    unittest.main()
