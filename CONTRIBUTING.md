# Contributing

Thanks for helping improve Agent Orchestrator. This guide covers local setup, the checks a change
has to pass, and the conventions the codebase follows.

## Setup

Python 3.11 to 3.14 (`langgraph-checkpoint-redis` does not support 3.15 yet).

```bash
git clone https://github.com/piterramon33/agent-orchestrator.git
cd agent-orchestrator
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

You do not need an API key, Redis or Postgres for most work: the tests and the offline demo use a
scripted model, SQLite and an in-memory checkpointer.

```bash
python examples/demo.py            # one full run, offline
```

For the full stack (API, worker, Redis 8, Postgres), use Docker:

```bash
cp .env.example .env               # set ANTHROPIC_API_KEY to talk to Claude
docker compose up --build
```

## Checks

CI runs these on every push and pull request. Run them before opening a PR:

```bash
ruff format src tests examples scripts
ruff check src tests examples scripts
pytest                                   # unit, graph, approval and API tests
docker compose run --rm --build test     # the same, plus integration tests on Redis + Postgres
```

The integration tests are skipped unless `ORCH_INTEGRATION=1` is set, which the `test` service in
`docker-compose.yml` does for you.

CI also builds the images and takes one run through the API and worker containers, with a fake
Claude (`tests/e2e/`), so it needs no API key. To run the same thing yourself, in a separate
Compose project so that your own data is left alone (stop the dev stack first; the ports are the
same):

```bash
export COMPOSE_PROJECT_NAME=orchestrator-e2e
export COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=docker-compose.yml:tests/e2e/compose.yml
docker compose up -d --build --wait
python tests/e2e/check.py
docker compose down --volumes             # deletes only this project's containers and data
```

The `real-claude` workflow takes the same route with the real Claude API. It spends tokens, so it
never runs on a push or a pull request: a maintainer starts it from the Actions tab, after adding an
`ANTHROPIC_API_KEY` repository secret. The run stops early if it uses 30,000 tokens, and its log is
public.

## Where things live

| Area | Files |
|---|---|
| Graph (plan / act / approve / execute / reflect) | `src/orchestrator/graph.py` |
| Tools and their schemas | `src/orchestrator/tools/` |
| Claude calls | `src/orchestrator/llm.py` |
| Approval policy | `src/orchestrator/hitl.py` |
| Runs, step log, approvals (Postgres) | `src/orchestrator/db.py` |
| Driving a run, resume, replay | `src/orchestrator/runner.py` |
| HTTP API / Celery tasks | `src/orchestrator/api.py`, `src/orchestrator/worker.py` |
| Logs and metrics | `src/orchestrator/logs.py`, `src/orchestrator/metrics.py` |
| Production deployment | `deploy/` (Compose, Caddy, secrets, Prometheus) |

## Conventions

**Tests use `ScriptedLLM`, never the real API.** Queue the responses the graph should receive
(`ScriptedLLM.structured(...)`, `.tool_call(...)`, `.say(...)`) and assert on the step log and run
status. A test that needs network access or an API key will not be merged.

**Tools.** One function per tool, one `ToolInput` model (a Pydantic model that refuses unknown
arguments) as its only argument, a docstring that tells Claude when to use it, and an honest
risk level:

- `LOW`: read-only or trivially reversible;
- `MEDIUM`: changes local state the user owns (files in the workspace), or reads from outside
  in a way that could carry data out (`http_get`);
- `HIGH`: anything that leaves the system or is hard to undo (sending messages, payments,
  deleting data). High-risk tools always stop for human approval.

Raise `ToolError` for failures Claude should see and recover from; don't return error strings.
If a tool cannot tell whether its side effect happened (a connection lost mid-send), raise any
other exception instead: the run fails and the tool ledger makes sure it is never repeated.

Each tool gets a test file in `tests/tools/` covering a valid call, rejected inputs and its
failures; `test_coverage.py` fails for a tool with none. Tests never touch the real network or a
real mail server: use a local server (see `tests/tools/fake_smtp.py` and the HTTP server in
`test_http_get.py`), and note that `tests/conftest.py` resets the tool settings so a developer's
`.env` cannot switch on real email.

**Graph changes.** Keep these properties, which the tests rely on:

- `interrupt()` stays the first statement of the `approve` node: a resumed node re-runs from the
  top, so nothing with side effects may come before it;
- whether a call needs approval is decided by the registry's risk level, never by the model;
- the act conversation in `messages` is append-only and stores Claude's content blocks verbatim
  (thinking blocks included). Don't trim, reorder or rewrite earlier messages;
- every node goes through `logged(...)`, so each execution becomes a step-log row.

**Claude API.** Calls go through `ClaudeLLM` with the official `anthropic` SDK. The model
(`claude-opus-5-5`) does not accept a forced `tool_choice`, sampling parameters or a thinking
budget, so use structured outputs or `effort` instead.

**Database.** Postgres schema changes go through Alembic migrations in
`src/orchestrator/migrations/versions/`, which every API and worker process applies on startup
(`orchestrator.migrate`). If you change a model in `db.py`, add a numbered revision next to the
existing ones in the same PR, using `op.batch_alter_table` so it also runs on SQLite.
`tests/test_migrations.py` fails if the migrations and the models disagree. SQLite (tests and
the demo) builds its tables straight from the models.

**Logs.** Use `logging.getLogger(__name__)` and put fields in `extra={...}` rather than in the
message, so they become JSON keys. Name events with an `event` field (`run.paused`). Never log
goals, tool arguments, answers, tokens or headers: logs are not behind the API's access control.

**Metrics.** Run metrics are computed from Postgres in `metrics.RunMetrics`, not counted in
memory, because runs execute in worker processes the API never sees. Label by status, node,
model or route only, never by run id or user, to keep the number of series small.

**Demo GIF.** If you change what the demo prints, regenerate `docs/demo.gif`:

```bash
pip install pillow
python scripts/make_demo_gif.py
```

## Pull requests

1. Branch from `main` and keep the PR to one change.
2. Write commit messages in the imperative ("Add retry to execute node"), with a body that explains
   why when it isn't obvious.
3. Make sure `ruff` and `pytest` pass, and add tests for new behaviour.
4. Update the README when you change the API, configuration or setup.
5. Never commit secrets: `.env` is git-ignored; put new settings in `.env.example` with a safe
   default and read them through `config.py` (`ORCH_*` variables).

## Reporting bugs

Open an issue with what you ran, what you expected and what happened. For a failed run, the step
timeline helps most:

```bash
orchestrator-replay <run_id>            # timeline
orchestrator-replay <run_id> --show N   # full input/output/traceback of step N
```

Remove API keys, email addresses and other personal data before pasting output.

## License

By contributing, you agree that your contributions are licensed under the MIT License in
[LICENSE](LICENSE).
