"""Drive one run through the running containers, over HTTP only, and check what happened.

Start the containers with tests/e2e/compose.yml first (see CONTRIBUTING.md). Standard library
only, so CI can run it without installing the project.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

BASE = "http://127.0.0.1:8000"
SUBMIT = "submit-token-for-the-container-test"
REVIEW = "review-token-for-the-container-test"
STEPS = [
    ("plan", "ok"),
    ("act", "ok"),
    ("execute", "ok"),  # calculator: low risk, no approval
    ("reflect", "ok"),
    ("act", "ok"),
    ("approve", "interrupted"),  # send_email: high risk, waits for the reviewer
    ("approve", "ok"),
    ("execute", "ok"),
    ("reflect", "ok"),
]


def call(path: str, token: str = "", body: dict[str, Any] | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(
        BASE + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    if token:
        request.add_header("authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def expect(what: str, actual: Any, wanted: Any) -> None:
    if actual != wanted:
        sys.exit(f"FAILED {what}\n  expected: {wanted}\n  got:      {actual}")
    print(f"ok  {what}")


def wait_for(run_id: str, status: str, seconds: int = 90) -> dict[str, Any]:
    deadline = time.monotonic() + seconds
    while True:
        _, run = call(f"/runs/{run_id}", SUBMIT)
        if run["status"] not in ("queued", "running") or time.monotonic() > deadline:
            expect(f"run is {status}", (run["status"], run["error"]), (status, None))
            return run
        time.sleep(1)


def main() -> None:
    expect("API is ready", call("/ready")[0], 200)
    expect("no token is refused", call("/runs")[0], 401)

    goal = {"goal": "Work out 17% of 2,340 and email the result to ops@example.com"}
    code, run = call("/runs", SUBMIT, goal)
    expect("run is accepted", code, 202)
    run_id = run["id"]

    paused = wait_for(run_id, "awaiting_approval")
    expect("send_email is what waits", paused["pending_approval"]["tool"], "send_email")
    decision = {"approved": True, "comment": "container test"}
    code, _ = call(f"/runs/{run_id}/approval", SUBMIT, decision)
    expect("the submitter cannot approve", code, 403)
    code, _ = call(f"/runs/{run_id}/approval", REVIEW, decision)
    expect("the reviewer can", code, 202)

    done = wait_for(run_id, "completed")
    expect("final answer", done["final_answer"], "17% of 2,340 is 397.8.")
    expect("token usage is recorded", done["tokens_used"] > 0, True)
    _, steps = call(f"/runs/{run_id}/steps", SUBMIT)
    expect("steps are logged in order", [(s["node"], s["status"]) for s in steps], STEPS)
    results = [s["output"]["last_result"] for s in steps if s["node"] == "execute"]
    expect(
        "both tools succeeded",
        [(r["tool"], r["ok"]) for r in results],
        [("calculator", True), ("send_email", True)],
    )
    _, approvals = call(f"/runs/{run_id}/approvals", SUBMIT)
    expect("the approval is recorded", [a["reviewer"] for a in approvals], ["reviewer"])


if __name__ == "__main__":
    main()
