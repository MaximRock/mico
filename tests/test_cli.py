from __future__ import annotations

import io
import termios
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from mico.__main__ import _enable_utf8_input, _read_line, _restore_terminal


class TestReadLine(unittest.TestCase):
    def test_returns_text(self):
        with patch("builtins.input", return_value="привет"):
            self.assertEqual(_read_line("mico> "), "привет")

    def test_unicode_error_returns_none(self):
        error = UnicodeDecodeError("utf-8", b"\xd0", 0, 1, "invalid continuation byte")
        output = io.StringIO()
        with patch("builtins.input", side_effect=error), redirect_stderr(output):
            self.assertIsNone(_read_line("mico> "))
        self.assertIn("кодировк", output.getvalue())


class TestTerminalInput(unittest.TestCase):
    @patch("mico.__main__.termios.tcsetattr")
    @patch("mico.__main__.termios.tcgetattr")
    @patch("mico.__main__.sys.stdin")
    def test_enables_iutf8(self, stdin, tcgetattr, tcsetattr):
        stdin.isatty.return_value = True
        stdin.fileno.return_value = 0
        attrs = [0, 0, 0, 0, 0, 0]
        tcgetattr.return_value = attrs

        self.assertEqual(_enable_utf8_input(), attrs)

        updated = tcsetattr.call_args.args[2]
        self.assertTrue(updated[0] & termios.IUTF8)
        self.assertFalse(attrs[0] & termios.IUTF8)

    @patch("mico.__main__.sys.stdin")
    def test_skips_non_tty(self, stdin):
        stdin.isatty.return_value = False

        self.assertIsNone(_enable_utf8_input())

    @patch("mico.__main__.termios.tcsetattr")
    @patch("mico.__main__.sys.stdin")
    def test_restores_terminal(self, stdin, tcsetattr):
        stdin.fileno.return_value = 0
        attrs = [0, 0, 0, 0, 0, 0]

        _restore_terminal(attrs)

        tcsetattr.assert_called_once_with(0, termios.TCSANOW, attrs)


if __name__ == "__main__":
    unittest.main()
