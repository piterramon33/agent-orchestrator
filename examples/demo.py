"""Offline walkthrough: no API key, Redis or Postgres needed.

Runs one goal through the real graph, tool registry, approval gate and step log. Only Claude's
replies are scripted (ScriptedLLM); everything else is the production code path, with SQLite in
place of Postgres and an in-memory checkpointer in place of Redis.

    python examples/demo.py                 # asks you to approve the email
    python examples/demo.py --auto-approve  # non-interactive
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_tmp = Path(tempfile.mkdtemp(prefix="orchestrator-demo-"))
os.environ["ORCH_WORKSPACE_DIR"] = str(_tmp / "workspace")

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from orchestrator.db import RunStore  # noqa: E402
from orchestrator.graph import Plan, Reflection, build_graph  # noqa: E402
from orchestrator.llm import ScriptedLLM  # noqa: E402
from orchestrator.memory import InMemoryMemory  # noqa: E402
from orchestrator.replay import _brief, render_timeline  # noqa: E402
from orchestrator.runner import Orchestrator  # noqa: E402
from orchestrator.tools import default_registry  # noqa: E402

GOAL = "Work out 17% of 2,340 and email the result to ops@example.com"
EMAIL = {
    "to": "ops@example.com",
    "subject": "17% of 2,340",
    "body": "17% of 2,340 is 397.8.",
}


def scripted_claude() -> ScriptedLLM:
    return ScriptedLLM().push(
        ScriptedLLM.structured(
            Plan(
                rationale="Compute first, then send.",
                steps=["Calculate 17% of 2,340", "Email the result to ops@example.com"],
            )
        ),
        ScriptedLLM.tool_call("calculator", {"expression": "2340 * 17 / 100"}, "tu_1"),
        ScriptedLLM.structured(
            Reflection(
                assessment="17% of 2,340 is 397.8",
                step_complete=True,
                decision="continue",
                final_answer="",
                memory_note="",
            )
        ),
        ScriptedLLM.tool_call("send_email", EMAIL, "tu_2"),
        ScriptedLLM.structured(
            Reflection(
                assessment="the email was sent",
                step_complete=True,
                decision="finish",
                final_answer="17% of 2,340 is 397.8. Emailed to ops@example.com.",
                memory_note="",
            )
        ),
    )


def print_new_steps(store: RunStore, run_id: str, seen: int) -> int:
    steps = store.list_steps(run_id)
    for step in steps[seen:]:
        if step.status == "interrupted":
            print(f"[{step.node}] paused: high-risk tool needs a human")
            continue
        detail = _brief(step.node, step.output or {})
        if step.node == "plan":
            plan = (step.output or {}).get("plan", [])
            detail = ("\n" + " " * 10).join(f"{i + 1}. {s}" for i, s in enumerate(plan))
        print(f"[{step.node}]".ljust(10) + detail)
    return len(steps)


def main() -> int:
    parser = argparse.ArgumentParser(description="offline demo of the agent orchestrator")
    parser.add_argument("--auto-approve", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    store = RunStore.from_url(f"sqlite:///{_tmp / 'demo.db'}")
    graph = build_graph(
        llm=scripted_claude(),
        registry=default_registry(),
        memory=InMemoryMemory(),
        step_log=store,
        checkpointer=InMemorySaver(),
    )
    orch = Orchestrator(graph, store)

    print(f"goal: {GOAL}\n")
    run = store.create_run(GOAL)
    outcome = orch.start(run.id)
    seen = print_new_steps(store, run.id, 0)

    if outcome.status == "awaiting_approval":
        req = outcome.pending_approval
        print(f"          {req['tool']}(to={req['input']['to']!r}, risk={req['risk']})")
        if args.auto_approve:
            print("          approve? [y/N] y")
            approved = True
        else:
            approved = input("          approve? [y/N] ").strip().lower() == "y"
        outcome = orch.resume(run.id, {"approved": approved, "reviewer": "you"})
        seen = print_new_steps(store, run.id, seen)

    print(f"\n{outcome.status}: {outcome.final_answer}\n")
    print("step log:")
    timeline = render_timeline(store, run.id).splitlines()
    print("\n".join(line for line in timeline[3:] if line and not line.startswith("answer")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
