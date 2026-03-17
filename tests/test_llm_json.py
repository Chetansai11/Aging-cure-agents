"""Tests for src.utils.llm_json: parse_llm_json, strip_and_parse_llm_json, edge cases."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.utils.llm_json import parse_llm_json, strip_and_parse_llm_json


class TestParseLlmJson:
    def test_plain_object(self):
        assert parse_llm_json('{"a": 1}') == {"a": 1}

    def test_plain_array(self):
        assert parse_llm_json("[1, 2, 3]") == [1, 2, 3]

    def test_strips_markdown_fence(self):
        text = '```json\n{"key": "value"}\n```'
        assert parse_llm_json(text) == {"key": "value"}

    def test_strips_fence_without_json_tag(self):
        text = '```\n{"key": true}\n```'
        assert parse_llm_json(text) == {"key": True}

    def test_extracts_from_surrounding_prose(self):
        text = 'Here is the result:\n{"valid": true, "issues": []}\nHope this helps!'
        result = parse_llm_json(text)
        assert result["valid"] is True

    def test_nested_objects(self):
        obj = {"a": {"b": [1, 2, {"c": "d"}]}}
        text = f"  {json.dumps(obj)}  "
        assert parse_llm_json(text) == obj

    def test_empty_string_raises(self):
        with pytest.raises(json.JSONDecodeError):
            parse_llm_json("")

    def test_no_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            parse_llm_json("this is just text with no json")

    def test_malformed_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            parse_llm_json('{"missing": }')


class TestStripAndParseLlmJson:
    def test_strips_whitespace_and_parses(self):
        text = '  \n  {"ok": true}  \n  '
        assert strip_and_parse_llm_json(text) == {"ok": True}

    def test_strips_markdown_fences(self):
        text = '```json\n{"data": [1,2]}\n```'
        assert strip_and_parse_llm_json(text) == {"data": [1, 2]}

    def test_replaces_manual_three_line_pattern(self):
        resp = '```json\n{"suggestions": ["a", "b"]}\n```'
        parsed = strip_and_parse_llm_json(resp)
        assert parsed["suggestions"] == ["a", "b"]

    def test_handles_nested_fences(self):
        text = 'Sure! ```json\n{"valid": false, "issues": ["x"]}\n```\nDone.'
        result = strip_and_parse_llm_json(text)
        assert result["valid"] is False
        assert "x" in result["issues"]
