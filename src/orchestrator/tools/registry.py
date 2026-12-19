"""Typed tool registry.

Every tool is a plain function whose single argument is a Pydantic model. The model is the
contract: it generates the strict JSON schema Claude sees, and it validates whatever Claude
sends back before the function runs. Each tool also carries a risk level, which the graph
(not the model) uses to decide whether a human has to approve the call.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, get_type_hints

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, ValidationError


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolInput(BaseModel):
    """Base for tool input models: unknown arguments are an error, not silently dropped (a
    reviewer's edited arguments with a misspelt field must not lose that field quietly)."""

    model_config = ConfigDict(extra="forbid")


class ToolError(Exception):
    """Raised by a tool to report a failure the model should see and recover from."""


class UnknownToolError(KeyError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], Any]
    risk: RiskLevel

    def to_anthropic(self) -> dict[str, Any]:
        """Tool definition for the Messages API, with a strict schema (no extra properties)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": transform_schema(self.input_model.model_json_schema()),
            "strict": True,
        }


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    validated_input: dict[str, Any] | None = None

    def to_block(self, tool_use_id: str) -> dict[str, Any]:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": self.content,
        }
        if not self.ok:
            block["is_error"] = True
        return block


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    # -- registration -------------------------------------------------------------------------

    def register(
        self,
        name: str | None = None,
        *,
        risk: RiskLevel = RiskLevel.LOW,
        description: str | None = None,
    ) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
        """Decorator for `def tool(args: MyInput) -> str`.

        Usage: `@registry.register(risk=RiskLevel.HIGH)`.
        """

        def decorator(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
            input_model = _input_model_of(fn)
            tool_name = name or fn.__name__
            if tool_name in self._tools:
                raise ValueError(f"tool {tool_name!r} is already registered")
            doc = description or inspect.getdoc(fn)
            if not doc:
                raise ValueError(f"tool {tool_name!r} needs a description (docstring)")
            self._tools[tool_name] = ToolSpec(
                name=tool_name,
                description=doc,
                input_model=input_model,
                handler=fn,
                risk=RiskLevel(risk),
            )
            return fn

        return decorator

    # -- lookup -------------------------------------------------------------------------------

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(name) from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def risk_of(self, name: str) -> RiskLevel:
        return self.get(name).risk

    def requires_approval(self, name: str) -> bool:
        return self.get(name).risk is RiskLevel.HIGH

    def anthropic_tools(self) -> list[dict[str, Any]]:
        # Sorted so the tool block is byte-identical between requests (prompt-cache friendly).
        return [self._tools[n].to_anthropic() for n in self.names()]

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "risk": spec.risk.value,
                "input_schema": spec.input_model.model_json_schema(),
            }
            for spec in (self._tools[n] for n in self.names())
        ]

    # -- execution ----------------------------------------------------------------------------

    def validate(self, name: str, raw_input: dict[str, Any]) -> BaseModel:
        return self.get(name).input_model.model_validate(raw_input)

    def execute(self, name: str, raw_input: dict[str, Any]) -> ToolResult:
        """Validate then run. Never raises for tool-level problems: errors come back as
        `ToolResult(ok=False)` so they can be returned to Claude as `is_error` tool results."""
        try:
            spec = self.get(name)
        except UnknownToolError:
            return ToolResult(False, f"Unknown tool {name!r}. Available: {', '.join(self.names())}")
        try:
            args = spec.input_model.model_validate(raw_input)
        except ValidationError as exc:
            return ToolResult(False, f"Invalid input for {name}: {exc}")
        try:
            output = spec.handler(args)
        except ToolError as exc:
            return ToolResult(False, str(exc), args.model_dump(mode="json"))
        return ToolResult(True, _stringify(output), args.model_dump(mode="json"))


def _input_model_of(fn: Callable[[Any], Any]) -> type[BaseModel]:
    params = list(inspect.signature(fn).parameters.values())
    if len(params) != 1:
        raise TypeError(f"{fn.__name__}: a tool takes exactly one Pydantic-model argument")
    hint = get_type_hints(fn).get(params[0].name)
    if not (inspect.isclass(hint) and issubclass(hint, BaseModel)):
        raise TypeError(f"{fn.__name__}: the argument must be annotated with a Pydantic model")
    return hint


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, default=str)
