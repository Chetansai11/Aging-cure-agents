"""Tests for src.settings: YAML loading, defaults, env var overrides."""

import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.settings import LLMSettings, Settings, get_settings


class TestSettingsDefaults:
    def test_default_settings(self):
        s = Settings()
        assert s.system.name == "Aging Cure AI Agent System"
        assert s.llm.provider == "google-genai"
        assert s.llm.max_concurrent_calls == 5
        assert s.llm.max_calls_per_minute == 30
        assert s.general_agent.cure_confidence_threshold == 0.75

    def test_llm_defaults(self):
        llm = LLMSettings()
        assert llm.temperature == 0.3
        assert llm.use_cache is True
        assert llm.timeout_seconds == 60


class TestSettingsFromYaml:
    def test_valid_yaml(self, tmp_path):
        config = {
            "system": {"name": "Test System", "version": "1.0.0"},
            "llm": {"provider": "mock", "temperature": 0.1},
            "general_agent": {"cure_confidence_threshold": 0.9},
        }
        config_file = tmp_path / "settings.yaml"
        config_file.write_text(yaml.dump(config))

        s = Settings.from_yaml(config_file)
        assert s.system.name == "Test System"
        assert s.llm.provider == "mock"
        assert s.llm.temperature == 0.1
        assert s.general_agent.cure_confidence_threshold == 0.9

    def test_empty_yaml(self, tmp_path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")
        s = Settings.from_yaml(config_file)
        assert s.system.name == "Aging Cure AI Agent System"

    def test_missing_file_returns_defaults(self, tmp_path):
        s = get_settings(tmp_path / "nonexistent.yaml")
        assert s.llm.provider == "google-genai"

    def test_partial_yaml(self, tmp_path):
        config = {"llm": {"provider": "mock"}}
        config_file = tmp_path / "partial.yaml"
        config_file.write_text(yaml.dump(config))

        s = Settings.from_yaml(config_file)
        assert s.llm.provider == "mock"
        assert s.system.name == "Aging Cure AI Agent System"

    def test_unknown_keys_ignored(self, tmp_path):
        config = {
            "llm": {"provider": "mock", "unknown_field": "hello"},
            "totally_unknown_section": {"a": 1},
        }
        config_file = tmp_path / "extra.yaml"
        config_file.write_text(yaml.dump(config))

        s = Settings.from_yaml(config_file)
        assert s.llm.provider == "mock"


class TestSettingsRateLimitFields:
    def test_rate_limit_fields_from_yaml(self, tmp_path):
        config = {"llm": {"max_concurrent_calls": 10, "max_calls_per_minute": 60}}
        config_file = tmp_path / "rl.yaml"
        config_file.write_text(yaml.dump(config))

        s = Settings.from_yaml(config_file)
        assert s.llm.max_concurrent_calls == 10
        assert s.llm.max_calls_per_minute == 60
