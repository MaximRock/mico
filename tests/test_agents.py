from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.__main__ import _new_messages, _refresh_system
from mico.agents import load_agents
from mico.config import AgentSettings
from mico.tools import ToolContext, system_prompt


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / "project"
        self.workspace.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.global_file = self.home / ".config" / "mico" / "mico-agents.md"
        self.global_file.parent.mkdir(parents=True)
        self.project_file = self.workspace / "mico-agents.md"

    def tearDown(self):
        self.temp.cleanup()

    def load(self, **kwargs):
        return load_agents(self.workspace, home=self.home, **kwargs)

    def test_missing_files(self):
        rules = self.load()
        self.assertEqual(rules.text, "")
        self.assertEqual(rules.warnings, ())

    def test_global_rules(self):
        self.global_file.write_text("Глобальное правило", encoding="utf-8")
        rules = self.load()
        self.assertIn("Правила (глобальные):", rules.text)
        self.assertIn("Глобальное правило", rules.text)
        self.assertNotIn("Правила (проект):", rules.text)

    def test_project_rules(self):
        self.project_file.write_text("Правило проекта", encoding="utf-8")
        rules = self.load()
        self.assertIn("Правила (проект):", rules.text)
        self.assertIn("Правило проекта", rules.text)
        self.assertNotIn("Правила (глобальные):", rules.text)

    def test_global_then_project(self):
        self.global_file.write_text("Глобальное", encoding="utf-8")
        self.project_file.write_text("Проектное", encoding="utf-8")
        rules = self.load()
        self.assertLess(
            rules.text.index("Глобальное"),
            rules.text.index("Проектное"),
        )

    def test_limit_and_warning(self):
        self.project_file.write_text("a" * 5000, encoding="utf-8")
        rules = self.load(max_bytes=100)
        self.assertEqual(rules.text.count("a"), 100)
        self.assertEqual(len(rules.warnings), 1)
        self.assertIn("обрезаны", rules.warnings[0])
        self.assertIn("100", rules.warnings[0])

    def test_invalid_utf8_replaced(self):
        self.project_file.write_bytes(b"ok \xff")
        rules = self.load()
        self.assertIn("ok", rules.text)
        self.assertIn("\ufffd", rules.text)

    def test_system_prompt_includes_agents(self):
        prompt = system_prompt(self.workspace, agents="Не трогай .git.")
        self.assertIn("Правила проекта и пользователя:", prompt)
        self.assertIn("Не трогай .git.", prompt)
        self.assertNotIn("Правила проекта и пользователя:", system_prompt(self.workspace))

    def test_new_messages_loads_rules(self):
        self.project_file.write_text("Не меняй STATUS.md", encoding="utf-8")
        context = ToolContext(self.workspace)
        with patch.dict(os.environ, {"HOME": str(self.home)}):
            messages = _new_messages(context)
        self.assertIn("Не меняй STATUS.md", messages[0]["content"])

    def test_refresh_system_rereads_rules(self):
        self.project_file.write_text("Старое правило", encoding="utf-8")
        context = ToolContext(self.workspace)
        with patch.dict(os.environ, {"HOME": str(self.home)}):
            messages = _new_messages(context)
            self.assertIn("Старое правило", messages[0]["content"])
            self.project_file.write_text("Новое правило", encoding="utf-8")
            _refresh_system(messages, context)
        self.assertIn("Новое правило", messages[0]["content"])
        self.assertNotIn("Старое правило", messages[0]["content"])

    def test_disabled_agents_skip_files(self):
        self.project_file.write_text("Секретное правило", encoding="utf-8")
        context = ToolContext(
            self.workspace,
            agents=AgentSettings(enabled=False),
        )
        with patch.dict(os.environ, {"HOME": str(self.home)}):
            messages = _new_messages(context)
        self.assertNotIn("Секретное правило", messages[0]["content"])

    def test_large_file_warning_in_prompt(self):
        self.project_file.write_text("x" * 200, encoding="utf-8")
        context = ToolContext(
            self.workspace,
            agents=AgentSettings(enabled=True, max_bytes=50),
        )
        with patch.dict(os.environ, {"HOME": str(self.home)}):
            messages = _new_messages(context)
        self.assertIn("обрезаны", messages[0]["content"])
        self.assertIn("x" * 50, messages[0]["content"])
        self.assertNotIn("x" * 51, messages[0]["content"])
