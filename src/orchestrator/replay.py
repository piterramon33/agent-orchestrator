"""Debug CLI: print a run's step timeline from Postgres, optionally replay it.

orchestrator-replay <run_id>                 # timeline
orchestrator-replay <run_id> --show 7        # full input/output/traceback of step 7
orchestrator-replay <run_id> --from-step 7   # fork after step 7 and run again (inline)
orchestrator-replay <run_id> --retry         # re-run from the latest checkpoint (failed runs)
"""

from __future__ import annotations

import argparse
import json
import sys

from orchestrator.db import RunStore


def render_timeline(store: RunStore, run_id: str) -> str:
    run = store.get_run(run_id)
    if run is None:
        return f"run {run_id} not found"
    lines = [
        f"run {run.id}  [{run.status}]",
        f"goal: {run.goal}",
        "",
        f"{'seq':>4}  {'node':<8} {'status':<11} {'ms':>6}  checkpoint   detail",
    ]
    for step in store.list_steps(run_id):
        detail = ""
        if step.error:
            detail = step.error.strip().splitlines()[-1][:80]
        elif step.output:
            detail = _brief(step.node, step.output)
        ckpt = (step.checkpoint_id or "")[-10:]
        ms = step.duration_ms if step.duration_ms is not None else ""
        lines.append(
            f"{step.seq:>4}  {step.node:<8} {step.status:<11} {ms:>6}  {ckpt:<11}  {detail}"
        )
    if run.final_answer:
        lines += ["", f"answer: {run.final_answer}"]
    if run.error:
        lines += ["", f"error: {run.error}"]
    return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _brief(node: str, output: dict) -> str:
    if node == "plan":
        return f"{len(output.get('plan', []))} steps (v{output.get('plan_version')})"
    if node == "act":
        action = output.get("pending_action")
        if action:
            return f"call {action['tool']}({_clip(json.dumps(action['input']), 40)})"
        return "text reply"
    if node == "execute":
        obs = (output.get("observations") or [{}])[0]
        outcome = "ok" if obs.get("ok") else "ERROR"
        return f"{obs.get('tool')} -> {outcome}: {_clip(str(obs.get('content')), 50)}"
    if node == "reflect":
        refl = (output.get("reflections") or [{}])[0]
        return f"{refl.get('decision')} - {_clip(str(refl.get('assessment')), 60)}"
    if node == "approve":
        if "approval" not in output:  # interrupted: still waiting on a human
            action = output.get("pending_action") or {}
            return f"waiting for approval: {action.get('tool')}"
        appr = output.get("approval") or {}
        verdict = "approved" if appr.get("approved") else "rejected"
        return f"{verdict} by {appr.get('reviewer')}"
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="orchestrator-replay", description=__doc__.splitlines()[0]
    )
    parser.add_argument("run_id")
    parser.add_argument("--show", type=int, metavar="SEQ", help="dump one step in full")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--from-step", type=int, metavar="SEQ", help="fork after this step and re-run"
    )
    group.add_argument("--retry", action="store_true", help="continue from the latest checkpoint")
    args = parser.parse_args(argv)

    from orchestrator.wiring import get_store

    store = get_store()
    if args.show is not None:
        step = store.get_step(args.run_id, args.show)
        if step is None:
            print(f"no step {args.show}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "node": step.node,
                    "status": step.status,
                    "input": step.input,
                    "output": step.output,
                    "error": step.error,
                    "checkpoint_id": step.checkpoint_id,
                },
                indent=2,
                default=str,
            )
        )
        return 0

    if args.from_step is not None or args.retry:
        from orchestrator.wiring import get_orchestrator

        outcome = get_orchestrator().replay(args.run_id, args.from_step)
        print(f"replay finished: {outcome.status}\n")

    print(render_timeline(store, args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
