# Agent Orchestrator

[![CI](https://github.com/piterramon33/agent-orchestrator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/piterramon33/agent-orchestrator/actions/workflows/ci.yml)

A plan → act → reflect agent built on **LangGraph** and **Claude**, served with **FastAPI**, executed
by **Celery** workers, with state in **Redis** and an audit/replay log in **Postgres**.

**[Try the interactive demo](https://agentes.pedromramon.com/?lang=en)**: it plays back recorded runs, and you decide whether the agent may send the email.

![Demo: a run plans, calls a tool, pauses for human approval before sending an email, then finishes; the step log is printed at the end](docs/demo.gif)

<sub>Real output of <code>python examples/demo.py</code>: the actual graph, tool registry, approval gate and step log, with Claude's replies scripted so it runs offline without an API key. Regenerate with <code>python scripts/make_demo_gif.py</code>.</sub>

```
            ┌──────────── replan ─────────────┐
            ▼                                 │
START ──► plan ──► act ──(no tool)──────────► reflect ──finish──► END
                    │                          ▲  │
                    ├─(low/medium risk)► execute ┘  └──continue──► act
                    └─(high risk)─► approve ─┘
                                  (interrupt: waits for a human)
```

| Step | What it does | Where |
|---|---|---|
| 01 Agent graph | `plan`, `act`, `reflect` nodes, plus `approve` and `execute` | [`graph.py`](src/orchestrator/graph.py) |
| 02 Typed tools | One Pydantic model per tool → strict JSON schema for Claude + validation before running | [`tools/registry.py`](src/orchestrator/tools/registry.py), [`tools/builtin.py`](src/orchestrator/tools/builtin.py) |
| 03 Redis memory | LangGraph `RedisSaver` checkpoints the full state after **every node**; reflect-node lessons are kept across runs | [`wiring.py`](src/orchestrator/wiring.py), [`memory.py`](src/orchestrator/memory.py) |
| 04 Human in the loop | Tools registered as `RiskLevel.HIGH` pause the run (`interrupt()`) until approved, rejected or edited | [`hitl.py`](src/orchestrator/hitl.py), `approve` node |
| 05 Step log + replay | Every node execution → a Postgres row (input, output/traceback, duration, checkpoint id); replay from any step | [`db.py`](src/orchestrator/db.py), [`runner.py`](src/orchestrator/runner.py), [`replay.py`](src/orchestrator/replay.py) |

## Quick start

Try it offline first (no API key, Redis or Postgres):

```bash
pip install -e . && python examples/demo.py
```

Then the full stack:

```bash
cp .env.example .env            # set ANTHROPIC_API_KEY and ORCH_API_TOKENS
docker compose up --build       # redis, postgres, api (:8000), worker
```

To try one run against the real Claude API without Docker, put your key in `.env` and run
`python examples/demo.py --live` (a handful of calls; pass `--goal "..."` for your own goal).

Every endpoint except `/health`, `/ready` and `/metrics` needs a bearer token from `ORCH_API_TOKENS`. Entries are
`name:token` or `name:token:roles`. The roles are `submit` (start, cancel and replay runs) and
`approve` (decide approvals); join both with `+`, and a token with no roles gets both. The token's
name is what the approval log records as the reviewer. Nobody can approve a run they started, so
you need at least two names, for example `alice:<token>:submit,bob:<token>:approve`. A
one-person setup can set `ORCH_ALLOW_SELF_APPROVAL=true` instead.

```bash
ALICE=...   # alice's token (submit)
BOB=...     # bob's token (approve)

# start a run
curl -s localhost:8000/runs -H "authorization: Bearer $ALICE" -H 'content-type: application/json' \
  -d '{"goal": "Work out 17% of 2,340 and email the result to ops@example.com"}'

# poll it: it will stop at awaiting_approval before send_email
curl -s localhost:8000/runs/<run_id> -H "authorization: Bearer $ALICE"

# bob approves, rejects (with a comment), or approves with edited arguments
curl -s localhost:8000/runs/<run_id>/approval -H "authorization: Bearer $BOB" \
  -H 'content-type: application/json' -d '{"approved": true}'

# or stop it
curl -s -X POST localhost:8000/runs/<run_id>/cancel -H "authorization: Bearer $ALICE"

# the step log
curl -s localhost:8000/runs/<run_id>/steps -H "authorization: Bearer $TOKEN"
```

Interactive API docs: http://localhost:8000/docs

### Reviewing approvals

Open http://localhost:8000/review and sign in with an API token. The page lists every run
waiting for approval: the goal, the tool, its risk level and its exact arguments. You can
approve, reject with a comment (the agent sees it and adjusts), or edit the arguments and
approve. It refreshes every 10 seconds; recent runs are listed underneath.

To be told when a run needs you, set `ORCH_APPROVAL_WEBHOOK_URL`. Each time a run pauses, the
worker POSTs a JSON event (`approval_requested`, with the run id, goal, tool, arguments and a
`review_url` link). Set `ORCH_APPROVAL_WEBHOOK_SECRET` and every request carries
`X-Orchestrator-Signature: sha256=<HMAC-SHA256 of the body>` so the receiver can check it came
from you. A failing webhook is logged and never blocks the run; the queue is always at
`GET /runs?status=awaiting_approval`.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/runs` | `{goal, memory_namespace?}` → creates a run, queues it on Celery |
| `GET` | `/runs` | `?status=&limit=&offset=`, newest first; `?status=awaiting_approval` is the review queue |
| `GET` | `/runs/{id}` | status, final answer, pending approval request |
| `GET` | `/runs/{id}/steps` | the step log |
| `GET` | `/runs/{id}/approvals` | approval audit trail |
| `POST` | `/runs/{id}/approval` | `{approved, comment?, edited_input?}`; `approve` role, and not on your own run |
| `POST` | `/runs/{id}/cancel` | a queued or paused run stops at once, a running one at its next step |
| `POST` | `/runs/{id}/replay` | `{from_step?}`: fork after a step, or retry from the latest checkpoint |
| `GET` | `/tools` | registered tools, risk levels and schemas |
| `GET` | `/review` | reviewer page (the page is public; everything it does needs a token) |
| `GET` | `/health` | liveness: the process answers (no token) |
| `GET` | `/ready` | readiness: Postgres and Redis answer, else 503 naming the one that doesn't (no token) |
| `GET` | `/metrics` | Prometheus metrics; needs `ORCH_METRICS_TOKEN`, and is off (503) without one |

Run statuses: `queued` → `running` → `awaiting_approval` ⇄ `running` → `completed` | `max_iterations` | `failed`.
Also `budget_exceeded`, `expired` (nobody decided in time), and `cancelling` → `cancelled`.

### Safety limits

- **Approvals expire.** A pending approval lasts `ORCH_APPROVAL_TTL_SECONDS` (24 hours by
  default). After that the run is `expired` and the action never runs.
- **High-risk tools run at most once.** Before an approved tool runs, the worker records the
  call in the `tool_executions` table. A retried task or a replay reuses the recorded result
  instead of running the tool again. If an earlier attempt started but never recorded a result
  (the worker died mid-call), the tool is not run again; Claude is told the outcome is unknown
  and a human has to check.
- **Token budget.** Every Claude call's token usage is saved on the run, per model
  (`GET /runs/{id}` shows `usage` and `tokens_used`). Once a run reaches
  `ORCH_RUN_TOKEN_BUDGET` tokens (2,000,000 by default), it stops as `budget_exceeded`. Cache
  reads cost about a tenth of normal input, so the budget counts them as a tenth of a token;
  `tokens_used` still reports every token.
- **Time limit.** One task (a run until it finishes or pauses) is interrupted after
  `ORCH_TASK_TIME_LIMIT_SECONDS` (30 minutes) and the run marked `failed`; `replay` continues it
  from its last checkpoint. A minute later the worker process is killed if it is still busy (for
  example, inside a Claude call). The broker waits longer than any task can run before it
  re-delivers an unfinished one, so a long run is never picked up by a second worker while the
  first is still on it.
- **Runs whose task is gone.** If the worker is killed mid-run, the broker re-delivers the task
  about 70 minutes later and the run continues from its last checkpoint. A task that hits the
  hard limit is not re-delivered: once its run has been `running` without an update for longer
  than that window (about 75 minutes by default), the API marks it `failed` (or `cancelled`, if a
  cancel was pending) and `replay` continues it.
- **Status changes are atomic.** Two approvals at once queue one resume, and a worker that
  finishes late never overwrites a cancellation or an expiry.

## Tools

| Tool | Risk | What it does |
|---|---|---|
| `calculator` | low | Arithmetic (`+ - * / // % **`). Results over about 3,000 digits are refused, so `9 ** 9 ** 9` cannot hang a worker. |
| `current_time` | low | The current UTC time, ISO 8601. |
| `read_file` | low | Reads a UTF-8 file inside `ORCH_WORKSPACE_DIR`, up to `ORCH_MAX_FILE_BYTES` (1 MB). Paths and symlinks that lead outside are refused. |
| `write_file` | medium | Writes a UTF-8 file inside the workspace, same limits. |
| `http_get` | medium | Fetches a public web page or API response and returns it as text (HTML reduced to its visible text, cut at `ORCH_HTTP_MAX_CHARS`). Loopback, private, link-local and cloud-metadata addresses are refused, every redirect is checked again, and the connection goes to the address that was checked. `ORCH_HTTP_ALLOWED_HOSTS` limits it to a list of hosts. |
| `send_email` | **high** | One plain-text email to one recipient, after a reviewer approves it. In `outbox` mode (the default) it is written to `<workspace>/outbox` and nothing is sent; in `smtp` mode it goes through `ORCH_SMTP_HOST`. `ORCH_EMAIL_ALLOWED_DOMAINS` limits recipients. A login is only sent over TLS (or to a relay on the same machine). |

A failure Claude can act on (a bad path, a refused URL, a recipient the mail server rejected)
comes back to it as an error result and the run carries on. One failure is different: if the
connection to the mail server breaks after the message was handed over, nobody knows whether
it was sent. Then the run fails instead, and because the call was recorded as started but not
finished, approving or replaying it later never sends it a second time.

`http_get` needs no approval but is not harmless: a URL can carry data out of the system. If the
agent can read anything sensitive, set `ORCH_HTTP_ALLOWED_HOSTS`.

## Adding a tool

```python
from pydantic import Field
from orchestrator.tools import RiskLevel, ToolError, ToolInput

class RefundInput(ToolInput):          # a Pydantic model that refuses unknown arguments
    order_id: str = Field(description="Order to refund.")
    amount_cents: int

@registry.register(risk=RiskLevel.HIGH)        # HIGH → always needs human approval
def issue_refund(args: RefundInput) -> str:
    """Refund part or all of an order."""
    if args.amount_cents <= 0:
        raise ToolError("amount must be positive")  # goes back to Claude as is_error
    ...
```

The function's docstring is the tool description, its Pydantic model is the schema (sent with
`strict: true`), and inputs are validated before the function is called. Whether a call needs
approval comes from the registered risk level, not from the model. `ApprovalPolicy` takes a
threshold if you also want approval for `MEDIUM` tools.

Give every tool a test file under [`tests/tools/`](tests/tools/) that covers its normal use,
its argument checks and its failures. `tests/tools/test_coverage.py` fails for a registered tool
no test file mentions, and checks every tool's schema is strict.

## How the pieces fit

- **Claude calls** ([`llm.py`](src/orchestrator/llm.py)): `claude-opus-5-5` on the Messages API with an
  explicit `effort`. Plan and reflect use structured outputs; act uses strict tools with
  `tool_choice: auto`, one call per turn. Server-side refusal fallbacks are on
  (`fallbacks="default"`); a final refusal fails the run with a clear error. The act node's
  conversation is kept append-only and verbatim (thinking blocks included) in the graph state.
- **Redis**: graph checkpoints (`RedisSaver`, needs Redis 8+), cross-run memory notes, and the
  Celery broker. It runs with an append-only file on its own volume, so a crash or a forced stop
  loses at most a second of writes. (With snapshots alone, a restart could roll Redis back to an
  older state and bring finished tasks back into the queue.)
- **Postgres**: `runs`, `steps`, `approvals`, `tool_executions`. Every API and worker process
  applies the Alembic migrations on startup (one at a time, under an advisory lock). A database
  created before migrations existed is adopted as it is, and its rows are kept.
- **Celery**: `start_run`, `resume_run`, `replay_run`. A run paused for approval holds no worker;
  the approval request goes into Postgres and the resume is a new task. Tasks are `acks_late`:
  if the process running one dies, it is requeued at once and the run continues from its last
  checkpoint. If the whole worker is stopped mid-run, the broker re-delivers the task later, as
  described under [Safety limits](#safety-limits).

## Logs and metrics

`ORCH_LOG_FORMAT=json` makes the API and worker log one JSON object per line (the default,
`text`, is for reading in a terminal). Every line logged while a run is being worked on carries
its `run_id`, and every line in the API its `request_id` (also sent back as `X-Request-ID`). Run
events have an `event` field: `run.started`, `run.paused`, `approval.decided`, `run.finished`
(with `status` and `tokens_used`), `run.error`, `http.request`. Goals, tool arguments and answers
are never logged: they stay in Postgres, behind the API's tokens.

`GET /metrics` serves Prometheus metrics to whoever holds `ORCH_METRICS_TOKEN`:

| Metric | |
|---|---|
| `orchestrator_runs{status}` | runs by current status |
| `orchestrator_approvals_pending`, `orchestrator_approval_oldest_pending_seconds` | the review queue and how long its oldest item has waited |
| `orchestrator_approval_wait_seconds` | histogram: request to decision |
| `orchestrator_approvals_total{decision}` | approved and rejected |
| `orchestrator_step_duration_seconds{node}`, `orchestrator_step_errors_total{node}` | per graph node, from the step log |
| `orchestrator_claude_tokens_total{model,kind}` | tokens by model and kind (input, output, cache reads and writes) |
| `orchestrator_http_requests_total`, `orchestrator_http_request_duration_seconds` | per route and status code |

Run metrics are read from Postgres on every scrape, so they include runs from every worker
process and survive restarts. See [deploy/README.md](deploy/README.md#logs-and-metrics) for
Prometheus and example queries.

## Deploying

[deploy/](deploy/README.md) has a production setup for one Linux server: Caddy in front with
automatic HTTPS, Postgres, Redis and the API on the internal network only, secrets as files
rather than environment variables, health checks, restarts, and optional Prometheus.

```bash
cp deploy/.env.example deploy/.env && sh deploy/init-secrets.sh
docker compose -f deploy/compose.prod.yml up -d --build
```

## Debugging and replay

```bash
docker compose exec worker orchestrator-replay <run_id>              # timeline
docker compose exec worker orchestrator-replay <run_id> --show 7     # full step 7 (input/output/traceback)
docker compose exec worker orchestrator-replay <run_id> --retry      # failed run: re-run the failed node
docker compose exec worker orchestrator-replay <run_id> --from-step 4  # fork after step 4
```

Example timeline (illustrative):

```
 seq  node     status          ms  checkpoint   detail
   1  plan     ok            2140  6b-6f1c0d2a  2 steps (v1)
   2  act      ok            1830  6b-81c9e3f4  call calculator({"expression": "2340 * 0.17"})
   3  execute  ok               1  6b-92ad01b7  calculator -> ok: 397.8
   4  reflect  ok            1544  6b-a3be12c8  continue - 17% of 2,340 is 397.8
   5  act      ok            2011  6b-b4cf23d9  call send_email({"to": "ops@example.com", ...
   6  approve  interrupted      0               waiting for approval: send_email
```

`--retry` resumes from the checkpoint before the node that raised, so earlier steps (and their
Claude calls) are not repeated. `--from-step N` forks from the checkpoint written after step N;
everything after it runs again. Approval decisions already recorded on that checkpoint are reused.

## Tests

```bash
pip install -e ".[dev]" && pytest                      # unit + graph + HITL + API (scripted LLM, no key needed)
docker compose run --rm --build test                   # same, plus integration tests on real Redis + Postgres
```

Tests use `ScriptedLLM`, so they make no API calls.

## Configuration

All settings are `ORCH_*` environment variables (see [`.env.example`](.env.example) and
[`config.py`](src/orchestrator/config.py)): model, effort, max iterations, API and metrics
tokens, approval expiry, token budget, task time limit, log format, Redis/Postgres/Celery URLs,
workspace directory. Any of them can instead be a file named after the variable in the
directory `ORCH_SECRETS_DIR` names (`/run/secrets/orch_api_tokens`, for example), which is how
the production setup keeps secrets out of the environment. Claude credentials:
`ORCH_ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY`, or `ant auth login` for local development.

> Python 3.11–3.14 (`langgraph-checkpoint-redis` does not support 3.15 yet). The Docker image uses 3.13.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the checks CI runs,
and the conventions for tools, graph changes and tests.
