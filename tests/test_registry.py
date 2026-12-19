import pytest
from pydantic import BaseModel

from orchestrator.tools import RiskLevel, ToolError, ToolRegistry


class EchoInput(BaseModel):
    text: str
    times: int = 1


def make() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.register(risk=RiskLevel.MEDIUM)
    def echo(args: EchoInput) -> str:
        """Repeat text."""
        if args.times > 3:
            raise ToolError("too many")
        return args.text * args.times

    return reg


def test_schema_is_strict_and_typed():
    tool = make().anthropic_tools()[0]
    assert tool["name"] == "echo"
    assert tool["strict"] is True
    schema = tool["input_schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["text"]["type"] == "string"
    assert schema["properties"]["times"]["type"] == "integer"


def test_execute_validates_input():
    reg = make()
    assert reg.execute("echo", {"text": "ab", "times": 2}).content == "abab"
    bad = reg.execute("echo", {"times": "lots"})
    assert not bad.ok and "Invalid input" in bad.content
    assert bad.to_block("tu_1")["is_error"] is True


def test_tool_errors_and_unknown_tools_become_error_results():
    reg = make()
    assert reg.execute("echo", {"text": "x", "times": 9}).content == "too many"
    unknown = reg.execute("nope", {})
    assert not unknown.ok and "Unknown tool" in unknown.content


def test_registration_rules():
    reg = make()

    def duplicate(args: EchoInput) -> str:
        """Same name as an existing tool."""
        return ""

    with pytest.raises(ValueError, match="already registered"):
        reg.register(name="echo")(duplicate)

    with pytest.raises(TypeError):

        @reg.register()
        def untyped(args) -> str:
            """No model."""

    with pytest.raises(ValueError):

        @reg.register()
        def undocumented(args: EchoInput) -> str:
            return ""


def test_builtin_tools(registry):
    assert registry.names() == [
        "calculator",
        "current_time",
        "http_get",
        "read_file",
        "send_email",
        "write_file",
    ]
    assert registry.requires_approval("send_email")
    assert not registry.requires_approval("write_file")
    assert registry.execute("calculator", {"expression": "(3 + 4) * 2"}).content == "14"
    assert not registry.execute("calculator", {"expression": "__import__('os')"}).ok
    assert not registry.execute("read_file", {"path": "../../etc/passwd"}).ok
    assert registry.execute("write_file", {"path": "a/b.txt", "content": "hi"}).ok
    assert registry.execute("read_file", {"path": "a/b.txt"}).content == "hi"
