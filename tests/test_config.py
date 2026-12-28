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
    select_agents,
    select_mcp,
    select_mode,
    select_profile,
    select_ssh,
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
            {
                "ornith-35b",
                "qwen35-9b",
                "qwen3-coder-30b",
                "qwen36-35b",
                "inkling-mini",
                "strata-qwen4",
            },
        )
        self.assertEqual(DEFAULT_PROFILE, "strata-qwen4")
        self.assertEqual(profiles["ornith-35b"].context, 16384)
        self.assertEqual(profiles["qwen35-9b"].context, 16384)
        self.assertFalse(profiles["qwen35-9b"].template_kwargs["enable_thinking"])
        self.assertEqual(
            profiles["inkling-mini"].template_kwargs,
            {"reasoning_effort": 0.0, "enable_thinking": False},
        )
        self.assertEqual(profiles["strata-qwen4"].base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(profiles["strata-qwen4"].context, 65536)
        self.assertEqual(profiles["strata-qwen4"].input_budget, 40000)
        self.assertEqual(profiles["strata-qwen4"].max_tokens, 4096)
        self.assertFalse(profiles["strata-qwen4"].template_kwargs["enable_thinking"])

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

    def test_default_agents(self):
        self.write({})
        config = load_config(self.path)
        self.assertTrue(config.agents.enabled)
        self.assertEqual(config.agents.max_bytes, 4096)

    def test_config_agents_false(self):
        self.write({"agents": False})
        self.assertFalse(load_config(self.path).agents.enabled)

    def test_config_agents_object(self):
        self.write({"agents": {"enabled": False, "max_bytes": 2048}})
        agents = load_config(self.path).agents
        self.assertFalse(agents.enabled)
        self.assertEqual(agents.max_bytes, 2048)

    def test_config_agents_invalid(self):
        self.write({"agents": {"max_bytes": 0}})
        with self.assertRaisesRegex(ConfigError, "max_bytes"):
            load_config(self.path)

    def test_agents_precedence(self):
        self.write({"agents": False})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(select_agents(config))
        with patch.dict(os.environ, {"MICO_AGENTS": "1"}, clear=False):
            self.assertTrue(select_agents(config))
            self.assertTrue(select_agents(config, True))
            self.assertFalse(select_agents(config, False))
        with patch.dict(os.environ, {"MICO_AGENTS": "0"}, clear=False):
            self.assertFalse(select_agents(config, None))

    def test_agents_env_invalid(self):
        self.write({})
        config = load_config(self.path)
        with patch.dict(os.environ, {"MICO_AGENTS": "maybe"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "MICO_AGENTS"):
                select_agents(config)

    def test_default_ssh(self):
        self.write({})
        ssh = load_config(self.path).ssh
        self.assertFalse(ssh.enabled)
        self.assertEqual(ssh.hosts, {})
        self.assertEqual(ssh.connect_timeout, 10.0)
        self.assertEqual(ssh.command_timeout, 60.0)

    def test_config_ssh(self):
        self.write(
            {
                "ssh": {
                    "enabled": True,
                    "hosts": {
                        "server1": {
                            "target": "root@10.0.0.1",
                            "port": 2222,
                            "identity": "~/.ssh/id_ed25519",
                            "roots": ["/etc/nixos", "/home/max"],
                        }
                    },
                    "connect_timeout": 5,
                    "command_timeout": 120,
                }
            }
        )
        ssh = load_config(self.path).ssh
        self.assertTrue(ssh.enabled)
        self.assertEqual(ssh.connect_timeout, 5.0)
        self.assertEqual(ssh.command_timeout, 120.0)
        host = ssh.hosts["server1"]
        self.assertEqual(host.target, "root@10.0.0.1")
        self.assertEqual(host.port, 2222)
        self.assertEqual(host.identity, "~/.ssh/id_ed25519")
        self.assertEqual(host.roots, ("/etc/nixos", "/home/max"))
        self.assertIsNone(host.read_roots)
        self.assertIsNone(host.write_roots)
        self.assertEqual(host.effective_read_roots, host.roots)
        self.assertEqual(host.effective_write_roots, host.roots)

    def test_config_ssh_read_write_roots(self):
        self.write(
            {
                "ssh": {
                    "enabled": True,
                    "hosts": {
                        "server1": {
                            "target": "root@10.0.0.1",
                            "roots": ["/etc"],
                            "read_roots": ["/etc", "/var/log", "/tmp"],
                            "write_roots": ["/tmp", "/etc/x-ui"],
                        }
                    },
                }
            }
        )
        host = load_config(self.path).ssh.hosts["server1"]
        self.assertEqual(host.read_roots, ("/etc", "/var/log", "/tmp"))
        self.assertEqual(host.write_roots, ("/tmp", "/etc/x-ui"))
        self.assertEqual(host.effective_read_roots, host.read_roots)
        self.assertEqual(host.effective_write_roots, host.write_roots)

    def test_config_ssh_empty_write_roots_means_no_writes(self):
        self.write(
            {
                "ssh": {
                    "hosts": {
                        "server1": {
                            "target": "host",
                            "roots": ["/etc"],
                            "write_roots": [],
                        }
                    }
                }
            }
        )
        host = load_config(self.path).ssh.hosts["server1"]
        self.assertEqual(host.write_roots, ())
        self.assertEqual(host.effective_write_roots, ())

    def test_ssh_invalid_read_root(self):
        self.write(
            {"ssh": {"hosts": {"server1": {"target": "host", "read_roots": ["rel"]}}}}
        )
        with self.assertRaisesRegex(ConfigError, "абсолютным"):
            load_config(self.path)

    def test_ssh_invalid_root(self):
        self.write(
            {"ssh": {"hosts": {"server1": {"target": "host", "roots": ["rel"]}}}}
        )
        with self.assertRaisesRegex(ConfigError, "абсолютным"):
            load_config(self.path)

    def test_ssh_invalid_port(self):
        self.write(
            {"ssh": {"hosts": {"server1": {"target": "host", "port": 0}}}}
        )
        with self.assertRaisesRegex(ConfigError, "port"):
            load_config(self.path)

    def test_ssh_invalid_target(self):
        self.write(
            {"ssh": {"hosts": {"server1": {"target": "-oProxyCommand=bad"}}}}
        )
        with self.assertRaisesRegex(ConfigError, "target"):
            load_config(self.path)

    def test_ssh_unknown_field(self):
        self.write({"ssh": {"hosts": {"server1": {"target": "host", "user": "root"}}}})
        with self.assertRaisesRegex(ConfigError, "неизвестные поля"):
            load_config(self.path)

    def test_ssh_precedence(self):
        self.write({"ssh": {"enabled": True, "hosts": {}}})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(select_ssh(config).enabled)
        with patch.dict(os.environ, {"MICO_SSH": "0"}, clear=False):
            self.assertFalse(select_ssh(config).enabled)
            self.assertFalse(select_ssh(config, None).enabled)
            self.assertTrue(select_ssh(config, True).enabled)
        with patch.dict(os.environ, {"MICO_SSH": "maybe"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "MICO_SSH"):
                select_ssh(config)

    def test_default_mcp(self):
        self.write({})
        config = load_config(self.path)
        self.assertEqual(config.mcp, {})
        self.assertEqual(select_mcp(config), {})

    def test_config_mcp_stdio(self):
        self.write(
            {
                "mcp": {
                    "graft": {
                        "type": "stdio",
                        "command": ["graft", "mcp"],
                        "enabled": True,
                        "read_only": True,
                        "tools": ["graft_find_code", "graft_file_api"],
                        "timeout": 30,
                    }
                }
            }
        )
        server = load_config(self.path).mcp["graft"]
        self.assertEqual(server.name, "graft")
        self.assertEqual(server.type, "stdio")
        self.assertEqual(server.command, ("graft", "mcp"))
        self.assertTrue(server.enabled)
        self.assertTrue(server.read_only)
        self.assertEqual(server.tools, ("graft_find_code", "graft_file_api"))
        self.assertEqual(server.timeout, 30.0)

    def test_config_mcp_infers_stdio(self):
        self.write({"mcp": {"local": {"command": ["echo"]}}})
        self.assertEqual(load_config(self.path).mcp["local"].type, "stdio")

    def test_config_mcp_http(self):
        self.write(
            {
                "mcp": {
                    "remote": {
                        "type": "http",
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer ${MICO_TOKEN}"},
                        "read_only": True,
                    }
                }
            }
        )
        server = load_config(self.path).mcp["remote"]
        self.assertEqual(server.type, "http")
        self.assertEqual(server.url, "https://example.com/mcp")
        self.assertEqual(
            server.headers, {"Authorization": "Bearer ${MICO_TOKEN}"}
        )

    def test_config_mcp_stdio_requires_command(self):
        self.write({"mcp": {"local": {"type": "stdio"}}})
        with self.assertRaisesRegex(ConfigError, "нужен command"):
            load_config(self.path)

    def test_config_mcp_http_requires_url(self):
        self.write({"mcp": {"remote": {"type": "http"}}})
        with self.assertRaisesRegex(ConfigError, "нужен url"):
            load_config(self.path)

    def test_config_mcp_unknown_field(self):
        self.write({"mcp": {"local": {"command": ["echo"], "foo": 1}}})
        with self.assertRaisesRegex(ConfigError, "неизвестные поля"):
            load_config(self.path)

    def test_config_mcp_bad_type(self):
        self.write({"mcp": {"local": {"type": "socket", "command": ["echo"]}}})
        with self.assertRaisesRegex(ConfigError, "type"):
            load_config(self.path)

    def test_mcp_precedence(self):
        self.write({"mcp": {"graft": {"command": ["graft", "mcp"]}}})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_mcp(config), {})
        with patch.dict(os.environ, {"MICO_MCP": "1"}, clear=False):
            self.assertIn("graft", select_mcp(config))
            self.assertEqual(select_mcp(config, False), {})
            self.assertIn("graft", select_mcp(config, True))
        with patch.dict(os.environ, {"MICO_MCP": "0"}, clear=False):
            self.assertEqual(select_mcp(config), {})
        with patch.dict(os.environ, {"MICO_MCP": "maybe"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "MICO_MCP"):
                select_mcp(config)

    def test_mcp_project_auto_enable(self):
        self.write({"mcp": {"graft": {"command": ["graft", "mcp"]}}})
        config = load_config(self.path)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_mcp(config), {})
            self.assertIn("graft", select_mcp(config, project_mcp=True))
            self.assertEqual(
                select_mcp(config, False, project_mcp=True), {}
            )
        with patch.dict(os.environ, {"MICO_MCP": "0"}, clear=False):
            self.assertEqual(
                select_mcp(config, project_mcp=True), {}
            )
        with patch.dict(os.environ, {"MICO_MCP": "1"}, clear=False):
            self.assertIn(
                "graft", select_mcp(config, project_mcp=False)
            )
        with patch.dict(os.environ, {"MICO_MCP": "maybe"}, clear=False):
            with self.assertRaisesRegex(ConfigError, "MICO_MCP"):
                select_mcp(config, project_mcp=True)

    def test_mcp_disabled_server_is_skipped(self):
        self.write(
            {"mcp": {"graft": {"command": ["graft", "mcp"], "enabled": False}}}
        )
        self.assertEqual(select_mcp(load_config(self.path), True), {})


if __name__ == "__main__":
    unittest.main()
