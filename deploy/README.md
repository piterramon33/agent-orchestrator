# Deploying to a server

`compose.prod.yml` runs the whole stack on one Linux server with Docker:

| Service | Reachable from | Notes |
|---|---|---|
| `caddy` | the internet, ports 80 and 443 | HTTPS with a Let's Encrypt certificate it gets and renews itself; proxies to the API; hides `/metrics` |
| `api` | the internal network only | FastAPI, health-checked on `/ready` |
| `worker` | (no ports) | Celery, 4 runs at a time |
| `postgres` | the internal network only | runs, step log, approvals; password from a secret file |
| `redis` | the internal network only | checkpoints, memory, task queue; written to disk every second (AOF) |
| `prometheus` | `127.0.0.1:9090`, optional | scrapes `/metrics` with its own token |

Secrets (API tokens, the Claude key, the database password, the metrics token) are files in
`deploy/secrets/`, mounted into the containers at `/run/secrets`. They are never environment
variables, never in an `.env` file and never in git (`deploy/secrets/` is ignored).

## What you need

- A Linux server with Docker Engine and the Compose plugin. 2 CPUs and 4 GB of memory is
  plenty to start with.
- A domain name with a DNS `A` (and `AAAA`, if the server has IPv6) record pointing at the
  server.
- Ports 80 and 443 open to the internet. Caddy needs both to get its certificate.

## First start

```bash
git clone https://github.com/piterramon33/agent-orchestrator.git && cd agent-orchestrator

cp deploy/.env.example deploy/.env        # set ORCH_DOMAIN=your.domain
sh deploy/init-secrets.sh                 # generates passwords and tokens, asks for the Claude key

docker compose -f deploy/compose.prod.yml up -d --build
docker compose -f deploy/compose.prod.yml ps          # wait until api and worker are healthy
curl https://your.domain/ready                         # {"status":"ok",...}
```

`init-secrets.sh` creates two API users: `admin` (starts runs) and `reviewer` (approves them).
Their tokens are in `deploy/secrets/orch_api_tokens`. Edit that file to add people
(`name:token:role`, comma-separated; see the main README), then restart the API and worker:

```bash
docker compose -f deploy/compose.prod.yml restart api worker
```

Non-secret settings (model, budgets, approval expiry, webhook URL) go in
`deploy/orchestrator.env`; copy `orchestrator.env.example` to start.

### Sending email

Out of the box, `send_email` writes each approved email to the outbox in the workspace volume
and sends nothing. To send for real, set `ORCH_EMAIL_MODE=smtp` and the `ORCH_SMTP_*` settings
in `deploy/orchestrator.env`, put the SMTP password in `deploy/secrets/orch_smtp_password`, and
restart the API and worker. Consider `ORCH_EMAIL_ALLOWED_DOMAINS` too: every email still needs a
reviewer's approval, but the allow-list holds even if a reviewer slips.

## Updating

Update when no run is executing: the worker gives a running task two minutes to finish, and a
run still going after that waits about an hour, until the broker re-delivers its task, before it
continues. Runs waiting for approval are not affected.

```bash
curl -s "https://your.domain/runs?status=running" -H "authorization: Bearer $TOKEN"   # want []
git pull
sh deploy/init-secrets.sh        # creates any secret file a new version needs; keeps the rest
docker compose -f deploy/compose.prod.yml up -d --build
```

Run `init-secrets.sh` after every pull: when a version adds a secret (as the SMTP password
did), Compose refuses to start until its file exists. The script never touches existing files.

Database migrations run when the new containers start. A run that was cut off continues on
its own once its task is re-delivered; if it shows as `failed` instead, continue it from its last
checkpoint with `POST /runs/<id>/replay`.

## Backups

Postgres holds the record of every run, so back it up every day, and keep copies on another machine:

```bash
docker compose -f deploy/compose.prod.yml exec -T postgres \
  pg_dump -U orchestrator -Fc orchestrator > backup-$(date +%F).dump
```

Restore into an empty database with `pg_restore -U orchestrator -d orchestrator --clean`.

Redis holds the checkpoints of runs in progress or waiting for approval. Back up its volume
(`orchestrator_redisdata`) too if losing those would hurt. Without it, finished runs keep their
full step log in Postgres, but cannot be replayed.

## Logs and metrics

The API and worker log one JSON object per line, with `run_id` and `request_id` fields:

```bash
docker compose -f deploy/compose.prod.yml logs -f worker | grep '"event": "run.finished"'
```

For metrics, start Prometheus with the `monitoring` profile and open it through an SSH tunnel:

```bash
docker compose -f deploy/compose.prod.yml --profile monitoring up -d
ssh -L 9090:127.0.0.1:9090 you@your.server     # then http://localhost:9090
```

Useful queries:

| | |
|---|---|
| Runs failing | `orchestrator_runs{status=~"failed\|budget_exceeded\|expired"}` |
| Oldest approval waiting, in minutes | `orchestrator_approval_oldest_pending_seconds / 60` |
| Typical approval wait | `histogram_quantile(0.5, rate(orchestrator_approval_wait_seconds_bucket[1d]))` |
| Slowest node (95th percentile) | `histogram_quantile(0.95, sum by (le, node) (rate(orchestrator_step_duration_seconds_bucket[1h])))` |
| Tokens per hour, by model | `sum by (model) (increase(orchestrator_claude_tokens_total[1h]))` |
| API errors | `sum(rate(orchestrator_http_requests_total{status=~"5.."}[5m]))` |

## Trying it on your own machine

Set `ORCH_DOMAIN=localhost` in `deploy/.env`. Caddy then uses its own local certificate
authority instead of Let's Encrypt, so `curl` needs `-k`. If ports 80 and 443 are taken, set
`HTTP_PORT=8080` and `HTTPS_PORT=8443`, and open `https://localhost:8443` directly (the
HTTP-to-HTTPS redirect always points at port 443).
