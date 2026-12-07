"""Claude access for the graph nodes.

Nodes depend on the small `LLM` protocol, not on the SDK, so tests can script responses.
`ClaudeLLM` is the real implementation on the Messages API:

* `claude-opus-5-5` with an explicit `output_config.effort` (thinking is always on for this model);
* plan / reflect use structured outputs (`output_config.format`) - forced `tool_choice` is a 400 on
  this model, so we never force a tool;
* act uses strict tools with `tool_choice: auto` and one tool call per turn;
* server-side refusal fallbacks are on (`fallbacks="default"`), and a final `refusal` raises.

Assistant content is returned as plain dicts (thinking blocks included) so it can be checkpointed
and replayed verbatim; never trim or rewrite it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import anthropic
from anthropic import transform_schema
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    pass


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]
    stop_reason: str
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]

    def parse(self, schema: type[T]) -> T:
        try:
            return schema.model_validate_json(self.text)
        except ValueError as exc:
            raise LLMError(f"structured output did not match {schema.__name__}: {exc}") from exc


class LLM(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse: ...


class ClaudeLLM:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "high",
        max_tokens: int = 16000,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # Zero-arg client: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": transform_schema(schema.model_json_schema()),
            }
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # Stable system prompt first, cached; volatile content lives in `messages`.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": output_config,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}

        response = self.client.beta.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusal(f"model declined the request (category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("response hit max_tokens; raise ORCH_MAX_TOKENS")

        usage = response.usage.to_dict() if response.usage else {}
        return LLMResponse(
            content=[block.to_dict() for block in response.content],
            stop_reason=response.stop_reason or "",
            model=response.model,
            usage=usage,
        )


class ScriptedLLM:
    """Deterministic stand-in for tests and offline demos: returns queued responses in order."""

    def __init__(self, responses: list[LLMResponse] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def push(self, *responses: LLMResponse) -> ScriptedLLM:
        self.responses.extend(responses)
        return self

    def complete(self, *, system, messages, tools=None, schema=None) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": json.loads(json.dumps(messages)),
                "tools": [t["name"] for t in tools or []],
                "schema": schema.__name__ if schema else None,
            }
        )
        if not self.responses:
            raise LLMError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)

    # helpers to build responses ----------------------------------------------------------------

    @staticmethod
    def structured(obj: BaseModel | dict[str, Any]) -> LLMResponse:
        payload = obj.model_dump_json() if isinstance(obj, BaseModel) else json.dumps(obj)
        return LLMResponse(content=[{"type": "text", "text": payload}], stop_reason="end_turn")

    @staticmethod
    def tool_call(name: str, tool_input: dict[str, Any], tool_use_id: str) -> LLMResponse:
        return LLMResponse(
            content=[{"type": "tool_use", "id": tool_use_id, "name": name, "input": tool_input}],
            stop_reason="tool_use",
        )

    @staticmethod
    def say(text: str) -> LLMResponse:
        return LLMResponse(content=[{"type": "text", "text": text}], stop_reason="end_turn")
