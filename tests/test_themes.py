from __future__ import annotations

import unittest

from mico.themes import (
    DEFAULT_THEME,
    THEMES,
    ThemeError,
    get_theme,
    theme_names,
)


class TestThemes(unittest.TestCase):
    def test_default_theme(self):
        self.assertEqual(DEFAULT_THEME, "terminal")
        self.assertIn(DEFAULT_THEME, THEMES)

    def test_theme_names(self):
        self.assertEqual(theme_names(), ("terminal", "line"))

    def test_terminal_theme(self):
        theme = get_theme("terminal")
        self.assertEqual(theme.name, "terminal")
        self.assertEqual(theme.style, "box")
        self.assertEqual(theme.user, "#60a5fa")
        self.assertEqual(theme.assistant, "#4ade80")
        self.assertEqual(theme.tool, "#facc15")
        self.assertEqual(theme.user_border, "#2b6cb0")
        self.assertEqual(theme.assistant_border, "#2f7d4f")

    def test_line_theme(self):
        theme = get_theme("line")
        self.assertEqual(theme.name, "line")
        self.assertEqual(theme.style, "line")
        self.assertEqual(theme.user, "#3b82f6")
        self.assertEqual(theme.assistant, "#22c55e")
        self.assertEqual(theme.tool, "#facc15")

    def test_theme_avatars(self):
        theme = get_theme("terminal")
        self.assertEqual(theme.avatar_user, "👤")
        self.assertEqual(theme.avatar_assistant, "🤖")
        theme_line = get_theme("line")
        self.assertEqual(theme_line.avatar_user, "👤")
        self.assertEqual(theme_line.avatar_assistant, "🤖")

    def test_theme_show_timestamps(self):
        theme = get_theme("terminal")
        self.assertTrue(theme.show_timestamps)
        theme_line = get_theme("line")
        self.assertTrue(theme_line.show_timestamps)

    def test_theme_code_colors(self):
        theme = get_theme("terminal")
        self.assertEqual(theme.code_bg, "#1f2937")
        self.assertEqual(theme.code_keyword, "#c678dd")
        self.assertEqual(theme.code_string, "#98c379")
        self.assertEqual(theme.code_comment, "#5c6370")

    def test_unknown_theme(self):
        with self.assertRaises(ThemeError) as error:
            get_theme("nope")
        message = str(error.exception)
        self.assertIn("Неизвестная тема", message)
        self.assertIn("terminal", message)
        self.assertIn("line", message)


if __name__ == "__main__":
    unittest.main()
