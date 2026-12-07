"""Human-in-the-loop policy and decision shape.

The decision to pause is made from the tool registry's risk level, never from the model's own
judgement: a tool registered as HIGH risk always stops for approval, whatever Claude says.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from orchestrator.tools.registry import RiskLevel, ToolRegistry

_ORDER = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}


class ApprovalPolicy:
    def __init__(self, registry: ToolRegistry, threshold: RiskLevel = RiskLevel.HIGH) -> None:
        self.registry = registry
        self.threshold = RiskLevel(threshold)

    def requires_approval(self, tool_name: str) -> bool:
        try:
            risk = self.registry.risk_of(tool_name)
        except KeyError:
            return False  # unknown tools fail validation in the execute node anyway
        return _ORDER[risk] >= _ORDER[self.threshold]


class ApprovalDecision(BaseModel):
    approved: bool
    reviewer: str = "anonymous"
    comment: str = ""
    edited_input: dict[str, Any] | None = Field(
        default=None, description="Optional replacement arguments for the tool call."
    )


def approval_request(action: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Payload surfaced to the reviewer when the graph pauses."""
    return {
        "type": "approval_request",
        "run_id": run_id,
        "tool_use_id": action["tool_use_id"],
        "tool": action["tool"],
        "input": action["input"],
        "risk": action["risk"],
        "step_index": action.get("step_index"),
        "rationale": action.get("rationale", ""),
    }
