from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mico.config import (
    DEFAULT_PROFILE,
    ConfigError,
    default_profiles,
    load_config,
    select_mode,
    select_profile,
    select_theme,
    select_web,
)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "config.json"

    def tearDown(self):
        self.temp.cleanup()

    def write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_defaults(self):
        profiles = default_profiles()
        self.assertEqual(
            set(profiles),
            {"ornith-35b", "qwen35-9b", "qwen3-coder-30b", "qwen36-35b"},
        )
        self.assertEqual(DEFAULT_PROFILE, "ornith-35b")
        self.assertEqual(profiles["ornith-35b"].context, 16384)
        self.assertEqual(profiles["qwen35-9b"].context, 16384)
        self.assertFalse(profiles["qwen35-9b"].template_kwargs["enable_thinking"])

    def test_merge_custom_profile(self):
        self.write(
            {
                "default_profile": "custom",
                "profiles": {
                    "custom": {
                        "context": 12345,
                        "input_budget": 8000,
                        "template_kwargs": {"extra": 1},
                    }
                },
            }
        )
        config = load_config(self.path)
        self.assertEqual(config.default_profile, "custom")
        profile = select_profile(config)
        self.assertEqual(profile.context, 12345)
        self.assertEqual(profile.input_budget, 8000)
        self.assertTrue(profile.template_kwargs["enable_thinking"] is False)
        self.assertEqual(profile.template_kwargs["extra"], 1)

    def test_unknown_top_level_field(self):
        self.write({"unknown": 1})
        with self.assertRaisesRegex(ConfigError, "неизвестные поля"):
            load_config(self.path)

    def test_unknown_profile_field(self):
        self.write({"profiles": {"test": {"foo": 1}}})
        with self.assertRaisesRegex(ConfigError, "неизвестные поля"):
            load_config(self.path)

    def test_missing_explicit_config(self):
        with self.assertRaisesRegex(ConfigError, "Конфиг не найден"):
            load_config(self.path)

    def test_env_then_cli_precedence(self):
        self.write({})
        config = load_config(self.path)
        environment = {
            "MICO_PROFILE": "qwen35-9b",
            "MICO_BASE_URL": "http://env:1/v1",
            "MICO_MODEL": "env-model",
        }
        with patch.dict(os.environ, environment, clear=False):
            profile = select_profile(config)
            self.assertEqual(profile.base_url, "http://env:1/v1")
            self.assertEqual(profile.model, "env-model")
            profile = select_profile(
                config, base_url="http://cli:2/v1", model="cli-model"
            )
            self.assertEqual(profile.base_url, "http://cli:2/v1")
            self.assertEqual(profile.model, "cli-model")

    def test_unknown_profile_name(self):
        self.write({})
        config = load_config(self.path)
        with self.assertRaisesRegex(ConfigError, "Неизвестный профиль"):
            select_profile(config, name="nope")

    def test_default_theme(self):
        self.write({})
        self.assertEqual(load_config(self.path).theme, "terminal")

    def test_config_theme(self):
        self.write({"theme": "line"})
        self.assertEqual(load_config(self.path).theme, "line")

    def test_invalid_config_theme(self):
        self.write({"theme": "nope"})
        with self.assertRaisesRegex(ConfigError, "Неизвестная тема"):
            load_config(self.path)

    def test_config_theme_not_string(self):
        self.write({"theme": 1})
        with self.assertRaisesRegex(ConfigError, "theme"):
            load_config(self.path)

    def test_theme_precedence(self):
        self.write({"theme": "line"})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_theme(config), "line")
        with patch.dict(os.environ, {"MICO_THEME": "terminal"}, clear=False):
            self.assertEqual(select_theme(config), "terminal")
            self.assertEqual(select_theme(config, "line"), "line")

    def test_unknown_theme_selection(self):
        self.write({})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ConfigError, "Неизвестная тема"):
                select_theme(config, "nope")
        with patch.dict(os.environ, {"MICO_THEME": "nope"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "Неизвестная тема"):
                select_theme(config)

    def test_default_mode(self):
        self.write({})
        self.assertEqual(load_config(self.path).mode, "plan")

    def test_config_mode(self):
        self.write({"mode": "build"})
        self.assertEqual(load_config(self.path).mode, "build")

    def test_invalid_config_mode(self):
        self.write({"mode": "nope"})
        with self.assertRaisesRegex(ConfigError, "Неизвестный режим"):
            load_config(self.path)

    def test_config_mode_not_string(self):
        self.write({"mode": 1})
        with self.assertRaisesRegex(ConfigError, "mode"):
            load_config(self.path)

    def test_mode_precedence(self):
        self.write({"mode": "build"})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_mode(config), "build")
        with patch.dict(os.environ, {"MICO_MODE": "plan"}, clear=False):
            self.assertEqual(select_mode(config), "plan")
            self.assertEqual(select_mode(config, "build"), "build")

    def test_unknown_mode_selection(self):
        self.write({})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ConfigError, "Неизвестный режим"):
                select_mode(config, "nope")
        with patch.dict(os.environ, {"MICO_MODE": "nope"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "Неизвестный режим"):
                select_mode(config)

    def test_default_web(self):
        self.write({})
        self.assertTrue(load_config(self.path).web)

    def test_config_web(self):
        self.write({"web": False})
        self.assertFalse(load_config(self.path).web)

    def test_config_web_not_bool(self):
        self.write({"web": "no"})
        with self.assertRaisesRegex(ConfigError, "web"):
            load_config(self.path)

    def test_web_precedence(self):
        self.write({"web": False})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(select_web(config))
        with patch.dict(os.environ, {"MICO_WEB": "1"}, clear=False):
            self.assertTrue(select_web(config))
            self.assertTrue(select_web(config, None))
            self.assertFalse(select_web(config, False))
        with patch.dict(os.environ, {"MICO_WEB": "0"}, clear=False):
            self.assertFalse(select_web(config, None))
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(select_web(config, True))

    def test_web_env_invalid(self):
        self.write({})
        config = load_config(self.path)
        with patch.dict(os.environ, {"MICO_WEB": "maybe"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "MICO_WEB"):
                select_web(config)


if __name__ == "__main__":
    unittest.main()
