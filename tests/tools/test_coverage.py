"""Every registered tool has tests of its own, and every tool's schema is one Claude accepts."""

from pathlib import Path

import pytest

from orchestrator.tools import default_registry

TOOLS = default_registry().names()
TEST_FILES = sorted(Path(__file__).parent.glob("test_*.py"))


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_has_its_own_tests(tool):
    mentioned = [p.name for p in TEST_FILES if p.name != Path(__file__).name
                 and f'"{tool}"' in p.read_text(encoding="utf-8")]
    assert mentioned, f"no test file under tests/tools/ exercises the {tool!r} tool"


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_has_a_strict_schema_and_a_description(tool):
    spec = default_registry().get(tool).to_anthropic()
    assert spec["strict"] is True
    assert spec["input_schema"]["type"] == "object"
    assert spec["input_schema"].get("additionalProperties") is False
    assert len(spec["description"]) > 20
