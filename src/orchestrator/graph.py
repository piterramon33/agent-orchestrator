"""The agent graph: plan -> act -> [approve] -> execute -> reflect -> (act | plan | END).

    START -> plan -> act --(no tool call)-------------------------> reflect
                      |---(tool call, low/medium risk)-> execute -> reflect
                      '---(tool call, high risk)-> approve -> execute
    reflect --continue--> act      reflect --replan--> plan      reflect --finish--> END

* plan     - Claude writes an ordered plan (structured output), using notes from Redis memory.
* act      - Claude works on the current step and may pick ONE tool (strict, typed schema).
* approve  - `interrupt()` pauses the run until a human approves or rejects the call. It is its
             own node, with no side effects before the interrupt, because a resumed node re-runs
             from the top.
* execute  - validates the input against the tool's Pydantic model and runs it. Rejected or
             invalid calls go back to Claude as `is_error` tool results.
* reflect  - Claude judges the result (structured output): continue, replan or finish, and may
             save a lesson to Redis memory.

Every node is wrapped by the step logger, so each execution becomes a row in Postgres.
"""

from __future__ import annotations

import json
import operator
import time
import traceback
from collections.abc import Callable
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from orchestrator.hitl import ApprovalDecision, ApprovalPolicy, approval_request
from orchestrator.llm import LLM
from orchestrator.memory import MemoryStore
from orchestrator.tools.registry import ToolRegistry, ToolResult

# --- state -------------------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    run_id: str
    goal: str
    memory_namespace: str
    plan: list[str]
    plan_version: int
    current_step: int
    # Conversation of the act node with Claude. Append-only (reducer), full assistant content.
    messages: Annotated[list[dict[str, Any]], operator.add]
    instructed: dict[str, int]  # which (plan_version, step) the act conversation was told about
    pending_action: dict[str, Any] | None
    approval: dict[str, Any] | None
    last_result: dict[str, Any] | None
    observations: Annotated[list[dict[str, Any]], operator.add]
    reflections: Annotated[list[dict[str, Any]], operator.add]
    iterations: int
    max_iterations: int
    status: str
    final_answer: str | None


# --- structured outputs ------------------------------------------------------------------------


class Plan(BaseModel):
    rationale: str = Field(description="One or two sentences on the approach.")
    steps: list[str] = Field(description="Ordered, concrete steps. Between 1 and 7.")


class Reflection(BaseModel):
    assessment: str = Field(description="What the last result shows, in one or two sentences.")
    step_complete: bool = Field(description="True if the current plan step is done.")
    decision: Literal["continue", "replan", "finish"]
    final_answer: str = Field(description="The answer for the user if decision is finish, else ''.")
    memory_note: str = Field(
        description="A durable lesson worth remembering for future runs, or '' if none."
    )


# --- prompts -----------------------------------------------------------------------------------

PLAN_SYSTEM = """You are the planning module of an autonomous agent.
Break the user's goal into a short, ordered list of concrete steps (1 to 7) that can be carried
out with the available tools. Do not do the work; only plan it. Prefer fewer steps.

Available tools (name - risk - description):
{tools}"""

ACT_SYSTEM = """You are the execution module of an autonomous agent.
You work through a plan one step at a time. On each turn either call exactly one tool that moves
the current step forward, or - when the step is done or needs no tool - reply with a short plain
summary of the step's result. Never invent tool results. If a tool returns an error, adapt.
High-risk tools are reviewed by a human; if a call is rejected, respect the reviewer's comment."""

REFLECT_SYSTEM = """You are the reflection module of an autonomous agent.
After each action, judge whether the current plan step is complete and what should happen next:
- "continue": keep executing (the same step if incomplete, otherwise the next one);
- "replan": the plan is wrong or blocked and must be rewritten;
- "finish": the overall goal is achieved (or cannot be achieved) - write the final answer.
Only save a memory_note for lessons that would help on future, different runs."""


# --- budget, usage and the tool ledger -----------------------------------------------------------


class BudgetExceeded(RuntimeError):
    """The run has used its token budget; the runner marks it `budget_exceeded`."""


class UsageLedger(Protocol):
    def add_usage(self, run_id: str, model: str, usage: dict[str, Any]) -> int: ...

    def tokens_used(self, run_id: str) -> int: ...


class ToolLedger(Protocol):
    def begin_tool_execution(
        self, run_id: str, tool_use_id: str, tool: str
    ) -> tuple[str, dict[str, Any] | None]: ...

    def finish_tool_execution(
        self, run_id: str, tool_use_id: str, result: dict[str, Any]
    ) -> None: ...


class InMemoryToolLedger:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    def begin_tool_execution(self, run_id, tool_use_id, tool):
        row = self.rows.get((run_id, tool_use_id))
        if row is None:
            self.rows[(run_id, tool_use_id)] = {"status": "started", "result": None}
            return "new", None
        return row["status"], row["result"]

    def finish_tool_execution(self, run_id, tool_use_id, result):
        self.rows[(run_id, tool_use_id)] = {"status": "done", "result": result}


UNKNOWN_OUTCOME = (
    "Not run: an earlier attempt at this exact action started but never recorded a result "
    "(the worker probably crashed mid-call), so it may already have happened. It was not "
    "repeated automatically; a human needs to check whether it took effect."
)


# --- step logging ------------------------------------------------------------------------------


class StepLog(Protocol):
    def record_step(self, run_id: str, node: str, status: str, **kw: Any) -> int: ...


class NullStepLog:
    def record_step(self, run_id: str, node: str, status: str, **kw: Any) -> int:
        return 0


def _summarize_input(state: AgentState) -> dict[str, Any]:
    """What a node saw, minus the (large, already-logged) conversation."""
    summary = {
        k: v for k, v in state.items() if k not in ("messages", "observations", "reflections")
    }
    summary["messages_count"] = len(state.get("messages", []))
    summary["observations_count"] = len(state.get("observations", []))
    return summary


def logged(name: str, fn: Callable[[AgentState], dict[str, Any]], log: StepLog):
    def wrapper(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "?")
        started = time.perf_counter()
        snapshot = _jsonable(_summarize_input(state))
        try:
            update = fn(state)
        except GraphInterrupt:
            log.record_step(
                run_id,
                name,
                "interrupted",
                input=snapshot,
                duration_ms=_ms(started),
                output={"pending_action": state.get("pending_action")},
            )
            raise
        except Exception as exc:
            log.record_step(
                run_id,
                name,
                "error",
                input=snapshot,
                duration_ms=_ms(started),
                error="".join(traceback.format_exception(exc)),
            )
            raise
        log.record_step(
            run_id, name, "ok", input=snapshot, output=_jsonable(update), duration_ms=_ms(started)
        )
        return update

    wrapper.__name__ = f"{name}_logged"
    return wrapper


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


# --- graph -------------------------------------------------------------------------------------


def build_graph(
    *,
    llm: LLM,
    registry: ToolRegistry,
    memory: MemoryStore,
    policy: ApprovalPolicy | None = None,
    step_log: StepLog | None = None,
    checkpointer: Any = None,
    usage_ledger: UsageLedger | None = None,
    tool_ledger: ToolLedger | None = None,
    token_budget: int = 0,
):
    policy = policy or ApprovalPolicy(registry)
    log = step_log or NullStepLog()
    # The run store (Postgres) is all three: step log, usage ledger and tool ledger.
    usage = usage_ledger or (step_log if hasattr(step_log, "add_usage") else None)
    ledger = tool_ledger or (
        step_log if hasattr(step_log, "begin_tool_execution") else InMemoryToolLedger()
    )

    def complete(state: AgentState, **kwargs: Any):
        """Every Claude call goes through here: enforce the budget, then record the usage."""
        run_id = state["run_id"]
        if usage is not None and token_budget:
            used = usage.tokens_used(run_id)
            if used >= token_budget:
                raise BudgetExceeded(f"token budget used up: {used:,} of {token_budget:,}")
        response = llm.complete(**kwargs)
        if usage is not None:
            usage.add_usage(run_id, response.model, response.usage)
        return response

    tool_lines = "\n".join(
        f"- {spec['name']} - {spec['risk']} - {spec['description'].splitlines()[0]}"
        for spec in registry.describe()
    )
    plan_system = PLAN_SYSTEM.format(tools=tool_lines)
    tools = registry.anthropic_tools()

    # ---- nodes ----

    def plan(state: AgentState) -> dict[str, Any]:
        notes = memory.recent_notes(state.get("memory_namespace", "default"))
        parts = [f"Goal: {state['goal']}"]
        if notes:
            parts.append("Lessons from earlier runs:\n" + "\n".join(f"- {n}" for n in notes))
        if state.get("plan"):
            parts.append("Previous plan:\n" + _numbered(state["plan"]))
            parts.append("What happened so far:\n" + _observation_digest(state))
            if state.get("reflections"):
                parts.append(f"Why we are replanning: {state['reflections'][-1]['assessment']}")
        response = complete(
            state,
            system=plan_system,
            messages=[{"role": "user", "content": "\n\n".join(parts)}],
            schema=Plan,
        )
        result = response.parse(Plan)
        steps = [s.strip() for s in result.steps if s.strip()][:7] or [state["goal"]]
        return {
            "plan": steps,
            "plan_version": state.get("plan_version", 0) + 1,
            "current_step": 0,
            "status": "running",
        }

    def act(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        new_messages: list[dict[str, Any]] = []
        here = {"plan_version": state["plan_version"], "step": state["current_step"]}
        if not messages:
            new_messages.append({"role": "user", "content": _kickoff(state)})
        elif state.get("instructed") != here or messages[-1]["role"] == "assistant":
            new_messages.append({"role": "user", "content": _next_instruction(state)})

        response = complete(state, system=ACT_SYSTEM, messages=messages + new_messages, tools=tools)
        new_messages.append({"role": "assistant", "content": response.content})

        update: dict[str, Any] = {"messages": new_messages, "instructed": here}
        tool_uses = response.tool_uses
        if tool_uses:
            call = tool_uses[0]
            update["pending_action"] = {
                "tool_use_id": call["id"],
                "tool": call["name"],
                "input": call.get("input", {}),
                "risk": _risk(registry, call["name"]),
                "step_index": state["current_step"],
                "rationale": response.text,
            }
            update["last_result"] = None
        else:
            update["pending_action"] = None
            update["last_result"] = {"kind": "text", "content": response.text}
            update["observations"] = [
                {"step": state["current_step"], "kind": "text", "content": response.text}
            ]
        return update

    def approve(state: AgentState) -> dict[str, Any]:
        # interrupt() must be the first thing here: on resume this node re-runs from the top.
        action = state["pending_action"]
        raw = interrupt(approval_request(action, state["run_id"]))
        decision = ApprovalDecision.model_validate(raw)
        return {"approval": {"tool_use_id": action["tool_use_id"], **decision.model_dump()}}

    def execute(state: AgentState) -> dict[str, Any]:
        action = state["pending_action"]
        approval = state.get("approval")
        tool_input = action["input"]
        if policy.requires_approval(action["tool"]):
            granted = (
                approval is not None
                and approval.get("tool_use_id") == action["tool_use_id"]
                and approval.get("approved")
            )
            if not granted:
                comment = (approval or {}).get("comment") or "no reason given"
                result = ToolResult(False, f"Rejected by human reviewer: {comment}")
            else:
                if approval.get("edited_input") is not None:
                    tool_input = approval["edited_input"]
                result = run_once(state["run_id"], action, tool_input)
                if approval.get("edited_input") is not None:
                    result = ToolResult(
                        result.ok,
                        f"[reviewer edited the arguments to {json.dumps(tool_input)}] "
                        + result.content,
                        result.validated_input,
                    )
        else:
            result = registry.execute(action["tool"], tool_input)

        observation = {
            "step": action["step_index"],
            "kind": "tool",
            "tool": action["tool"],
            "input": tool_input,
            "ok": result.ok,
            "content": result.content,
        }
        return {
            "messages": [{"role": "user", "content": [result.to_block(action["tool_use_id"])]}],
            "observations": [observation],
            "last_result": observation,
            "pending_action": None,
            "approval": None,
        }

    def run_once(run_id: str, action: dict[str, Any], tool_input: dict[str, Any]) -> ToolResult:
        """Run an approved action at most once, whatever retries or replays happen later."""
        status, prior = ledger.begin_tool_execution(run_id, action["tool_use_id"], action["tool"])
        if status == "done" and prior is not None:
            return ToolResult(bool(prior.get("ok")), str(prior.get("content", "")))
        if status != "new":
            return ToolResult(False, UNKNOWN_OUTCOME)
        result = registry.execute(action["tool"], tool_input)
        ledger.finish_tool_execution(
            run_id, action["tool_use_id"], {"ok": result.ok, "content": result.content}
        )
        return result

    def reflect(state: AgentState) -> dict[str, Any]:
        step_idx = state["current_step"]
        prompt = "\n\n".join(
            [
                f"Goal: {state['goal']}",
                "Plan:\n" + _numbered(state["plan"]),
                f"Current step: {step_idx + 1}. {state['plan'][step_idx]}",
                "Latest result:\n" + json.dumps(state.get("last_result"), indent=2, default=str),
                "Earlier results:\n" + _observation_digest(state, skip_last=True),
            ]
        )
        result = complete(
            state,
            system=REFLECT_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            schema=Reflection,
        ).parse(Reflection)

        if result.memory_note.strip():
            memory.add_note(state.get("memory_namespace", "default"), result.memory_note)

        iterations = state.get("iterations", 0) + 1
        update: dict[str, Any] = {
            "iterations": iterations,
            "reflections": [result.model_dump() | {"step": step_idx}],
        }
        decision = result.decision
        next_step = step_idx + 1 if result.step_complete else step_idx
        if decision == "continue" and next_step >= len(state["plan"]):
            decision = "finish"  # ran off the end of the plan

        if decision == "finish":
            update |= {
                "status": "completed",
                "final_answer": result.final_answer or result.assessment,
            }
        elif iterations >= state.get("max_iterations", 12):
            update |= {
                "status": "max_iterations",
                "final_answer": f"Stopped after {iterations} iterations. Last: {result.assessment}",
            }
        elif decision == "replan":
            update["status"] = "replanning"
        else:
            update |= {"current_step": next_step, "status": "running"}
        return update

    # ---- routing ----

    def after_act(state: AgentState) -> str:
        action = state.get("pending_action")
        if action is None:
            return "reflect"
        return "approve" if policy.requires_approval(action["tool"]) else "execute"

    def after_reflect(state: AgentState) -> str:
        status = state.get("status")
        if status in ("completed", "max_iterations"):
            return END
        return "plan" if status == "replanning" else "act"

    builder = StateGraph(AgentState)
    for name, fn in (
        ("plan", plan),
        ("act", act),
        ("approve", approve),
        ("execute", execute),
        ("reflect", reflect),
    ):
        builder.add_node(name, logged(name, fn, log))
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "act")
    builder.add_conditional_edges("act", after_act, ["reflect", "approve", "execute"])
    builder.add_edge("approve", "execute")
    builder.add_edge("execute", "reflect")
    builder.add_conditional_edges("reflect", after_reflect, ["act", "plan", END])
    return builder.compile(checkpointer=checkpointer)


def initial_state(
    run_id: str, goal: str, memory_namespace: str = "default", max_iterations: int = 12
) -> AgentState:
    return {
        "run_id": run_id,
        "goal": goal,
        "memory_namespace": memory_namespace,
        "plan": [],
        "plan_version": 0,
        "current_step": 0,
        "messages": [],
        "pending_action": None,
        "approval": None,
        "last_result": None,
        "observations": [],
        "reflections": [],
        "iterations": 0,
        "max_iterations": max_iterations,
        "status": "planning",
        "final_answer": None,
    }


# --- helpers -----------------------------------------------------------------------------------


def _risk(registry: ToolRegistry, name: str) -> str:
    try:
        return registry.risk_of(name).value
    except KeyError:
        return "unknown"


def _numbered(steps: list[str]) -> str:
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))


def _kickoff(state: AgentState) -> str:
    i = state["current_step"]
    return (
        f"Goal: {state['goal']}\n\nPlan:\n{_numbered(state['plan'])}\n\n"
        f"Start with step {i + 1}: {state['plan'][i]}"
    )


def _next_instruction(state: AgentState) -> str:
    i = state["current_step"]
    lines = []
    if state.get("instructed", {}).get("plan_version") != state["plan_version"]:
        lines.append("The plan was revised:\n" + _numbered(state["plan"]))
    if state.get("reflections"):
        lines.append(f"Reviewer note: {state['reflections'][-1]['assessment']}")
    lines.append(f"Now work on step {i + 1}: {state['plan'][i]}")
    return "\n\n".join(lines)


def _observation_digest(state: AgentState, skip_last: bool = False, limit: int = 8) -> str:
    obs = state.get("observations", [])
    if skip_last:
        obs = obs[:-1]
    if not obs:
        return "(none)"
    lines = []
    for o in obs[-limit:]:
        if o["kind"] == "tool":
            status = "ok" if o["ok"] else "error"
            lines.append(f"- step {o['step'] + 1}: {o['tool']} [{status}] -> {o['content'][:300]}")
        else:
            lines.append(f"- step {o['step'] + 1}: {o['content'][:300]}")
    return "\n".join(lines)
