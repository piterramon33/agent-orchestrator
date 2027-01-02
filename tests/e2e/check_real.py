"""Drive one run through the running containers with the real Claude, and print what it did.

Start the containers with tests/e2e/compose.real.yml first (see CONTRIBUTING.md). That spends
tokens, so only the manual "real-claude" workflow does it; CI runs this with the fake Claude.
Claude words things differently each time, so this checks the outcome and prints the steps,
unlike check.py's exact script.

The approval is automatic, but only for the email the goal asks for. Anything else is rejected.
"""

from __future__ import annotations

import sys
import time
from typing import Any

from check import REVIEW, SUBMIT, call, expect

GOAL = "Work out 17% of 2,340 and email the result to ops@example.com"
RECIPIENT = "ops@example.com"
ANSWER = "397.8"
SECONDS = 420
FINISHED = {"completed", "max_iterations", "failed", "budget_exceeded", "cancelled", "expired"}


def wait_while_working(run_id: str, deadline: float) -> dict[str, Any]:
    while time.monotonic() < deadline:
        code, run = call(f"/runs/{run_id}", SUBMIT)
        if code == 200 and run["status"] not in ("queued", "running"):
            return run
        time.sleep(2)
    sys.exit(f"FAILED the run took longer than {SECONDS} seconds")


def is_the_expected_email(request: dict[str, Any]) -> bool:
    email = request["input"]
    return (
        request["tool"] == "send_email"
        and email.get("to") == RECIPIENT
        and ANSWER in f"{email.get('subject')} {email.get('body')}"
    )


def drive(run_id: str) -> dict[str, Any]:
    """Follow the run to its end, approving the expected email once."""
    deadline = time.monotonic() + SECONDS
    approved = False
    while True:
        run = wait_while_working(run_id, deadline)
        if run["status"] != "awaiting_approval":
            return run
        request = run["pending_approval"]
        print(f"\nClaude asks to run {request['tool']}:")
        for name, value in request["input"].items():
            print(f"  {name}: {value}")
        approve = is_the_expected_email(request) and not approved
        approved = approved or approve
        print("-> approved automatically\n" if approve else "-> rejected automatically\n")
        decision = {"approved": approve, "comment": "automatic decision by check_real.py"}
        code, _ = call(f"/runs/{run_id}/approval", REVIEW, decision)
        expect("the decision is accepted", code, 202)


def describe(step: dict[str, Any]) -> str:
    result = (step["output"] or {}).get("last_result") if step["node"] == "execute" else None
    detail = f"{result['tool']} {'ok' if result['ok'] else 'failed'}" if result else ""
    return f"  {step['seq']:>2}  {step['node']:<8} {step['status']:<12} {detail}".rstrip()


def report(run_id: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    _, steps = call(f"/runs/{run_id}/steps", SUBMIT)
    print("Steps:", *(describe(s) for s in steps), sep="\n")
    print(f"Status: {run['status']}")
    print(f"Error:  {run['error']}")
    print(f"Answer: {run['final_answer']}")
    print(f"Tokens: {run['tokens_used']}")
    for model, usage in (run["usage"] or {}).items():
        print(f"  {model}: {usage}")
    print()
    return steps


def main() -> None:
    expect("API is ready", call("/ready")[0], 200)
    code, run = call("/runs", SUBMIT, {"goal": GOAL})
    expect("run is accepted", code, 202)
    run_id = run["id"]
    try:
        run = drive(run_id)
    finally:
        if run["status"] not in FINISHED:  # we gave up on it: stop it spending tokens
            call(f"/runs/{run_id}/cancel", SUBMIT, {})

    steps = report(run_id, run)
    expect("run is completed", (run["status"], run["error"]), ("completed", None))
    expect("the answer is right", ANSWER in (run["final_answer"] or ""), True)
    expect("token usage is recorded", run["tokens_used"] > 0, True)
    paused = [s for s in steps if (s["node"], s["status"]) == ("approve", "interrupted")]
    expect("the run stopped to ask for permission", len(paused) >= 1, True)
    results = [s["output"]["last_result"] for s in steps if s["node"] == "execute" and s["output"]]
    sent = [r for r in results if r["tool"] == "send_email" and r["ok"]]
    expect("exactly one email was written", len(sent), 1)
    _, approvals = call(f"/runs/{run_id}/approvals", SUBMIT)
    granted = [a["reviewer"] for a in approvals if a["approved"]]
    expect("the approval is recorded", granted, ["reviewer"])


if __name__ == "__main__":
    main()
