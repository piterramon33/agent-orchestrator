"""Walkthrough of one run: no Redis or Postgres needed.

Runs one goal through the real graph, tool registry, approval gate and step log, with SQLite in
place of Postgres and an in-memory checkpointer in place of Redis.

By default Claude's replies are scripted (ScriptedLLM), so it runs offline with no API key.
With --live it calls Claude for real; the key is read from ANTHROPIC_API_KEY, or from the
git-ignored .env file in the repo root.

    python examples/demo.py                     # scripted; asks you to approve the email
    python examples/demo.py --auto-approve      # scripted, non-interactive
    python examples/demo.py --live              # real Claude calls (a few cents)
    python examples/demo.py --live --goal "..." # your own goal
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Only these keys are taken from .env: infrastructure URLs there point at Docker hosts.
_DOTENV_KEYS = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ORCH_MODEL", "ORCH_EFFORT"}


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = raw.strip().partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if sep and key in _DOTENV_KEYS and value and not os.environ.get(key):
            os.environ[key] = value


_load_dotenv(ROOT / ".env")
_tmp = Path(tempfile.mkdtemp(prefix="orchestrator-demo-"))
os.environ["ORCH_WORKSPACE_DIR"] = str(_tmp / "workspace")

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from orchestrator.config import get_settings  # noqa: E402
from orchestrator.db import RunStore  # noqa: E402
from orchestrator.graph import Plan, Reflection, build_graph  # noqa: E402
from orchestrator.llm import ClaudeLLM, ScriptedLLM  # noqa: E402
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


def _has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()  # `ant auth login` profile


def main() -> int:
    parser = argparse.ArgumentParser(description="demo of the agent orchestrator")
    parser.add_argument("--auto-approve", action="store_true", help="approve every request")
    parser.add_argument("--live", action="store_true", help="call Claude instead of scripting")
    parser.add_argument("--goal", default=GOAL, help="goal for the run (with --live)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.live:
        if not _has_credentials():
            print(
                "No Claude credentials found. Put ANTHROPIC_API_KEY=... in the .env file at the "
                "repo root (it is git-ignored), or run `ant auth login`.",
                file=sys.stderr,
            )
            return 2
        settings = get_settings()
        llm = ClaudeLLM(settings.model, settings.effort, settings.max_tokens)
        goal = args.goal
        print(f"model: {settings.model} (effort {settings.effort})")
    else:
        llm, goal = scripted_claude(), GOAL

    store = RunStore.from_url(f"sqlite:///{_tmp / 'demo.db'}")
    graph = build_graph(
        llm=llm,
        registry=default_registry(),
        memory=InMemoryMemory(),
        step_log=store,
        checkpointer=InMemorySaver(),
    )
    orch = Orchestrator(graph, store)

    print(f"goal: {goal}\n")
    run = store.create_run(goal)
    outcome = orch.start(run.id)
    seen = print_new_steps(store, run.id, 0)

    while outcome.status == "awaiting_approval":
        req = outcome.pending_approval
        target = req["input"].get("to") or req["input"].get("path") or ""
        print(f"          {req['tool']}(to={target!r}, risk={req['risk']})")
        if args.auto_approve:
            print("          approve? [y/N] y")
            approved = True
        else:
            approved = input("          approve? [y/N] ").strip().lower() == "y"
        outcome = orch.resume(run.id, {"approved": approved, "reviewer": "you"})
        seen = print_new_steps(store, run.id, seen)

    if outcome.status == "failed":
        print(f"\nfailed: {outcome.error}\n")
    else:
        print(f"\n{outcome.status}: {outcome.final_answer}\n")
    print("step log:")
    # The answer was printed above; drop the timeline's own (possibly multi-line) answer section.
    timeline = render_timeline(store, run.id).split("\nanswer: ")[0].splitlines()
    print("\n".join(line for line in timeline[3:] if line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
