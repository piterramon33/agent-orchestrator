"""Runtime settings, read from ORCH_* environment variables, a .env file, or secret files.

Any setting can also come from a file named after its variable (lower case is fine) in the
directory ORCH_SECRETS_DIR points to, e.g. /run/secrets/orch_api_tokens. That is how Docker
secrets reach the app in production (see deploy/), so tokens and keys stay out of the
environment and out of .env files.
"""

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ORCH_", env_file=".env", extra="ignore")

    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000
    max_iterations: int = 12
    # Claude API key. When empty, the SDK reads ANTHROPIC_API_KEY from the environment.
    anthropic_api_key: str = ""

    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+psycopg://orchestrator:orchestrator@localhost:5432/orchestrator"
    # When set, replaces the password in database_url (so the URL itself holds no secret).
    database_password: str = ""
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    workspace_dir: str = "./workspace"
    # read_file and write_file refuse files larger than this.
    max_file_bytes: int = 1_000_000
    memory_ttl_seconds: int = 7 * 24 * 3600

    # API auth: comma-separated "name:token[:roles]" entries, e.g. "alice:s3cret,bob:0ther".
    # With none set the API refuses every request except /health, unless auth_disabled is true.
    api_tokens: str = ""
    auth_disabled: bool = False
    # Whoever started a run may not approve its actions, unless this is true (single-user setups).
    allow_self_approval: bool = False
    # Bearer token for GET /metrics. With none set, /metrics answers 503 (it never runs open).
    metrics_token: str = ""

    # A run waiting for approval expires after this many seconds (0 = never).
    approval_ttl_seconds: int = 24 * 3600
    # Stop a run once it has used this many Claude tokens (0 = no limit). Cache reads count
    # as a tenth of a token each, because that is roughly what they cost.
    run_token_budget: int = 2_000_000
    # One task (a run until it finishes or pauses) is stopped after this many seconds and the
    # run marked failed; it can be continued with replay.
    task_time_limit_seconds: int = 30 * 60

    # Approval notifications: POST a JSON event here when a run pauses for approval.
    # With a secret set, requests are signed (X-Orchestrator-Signature: sha256=<hmac>).
    approval_webhook_url: str = ""
    approval_webhook_secret: str = ""
    # Public address of this API, used for links in notifications.
    public_base_url: str = "http://localhost:8000"

    # send_email: "outbox" writes each email as an .eml file under <workspace>/outbox and sends
    # nothing; "smtp" sends it through smtp_host. Every call needs a human's approval either way.
    email_mode: str = "outbox"
    # Comma-separated recipient domains (subdomains included). Empty: any domain.
    email_allowed_domains: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    # "starttls" (port 587), "ssl" (port 465) or "none" (a local relay only).
    smtp_security: str = "starttls"
    smtp_username: str = ""
    smtp_password: str = ""
    # The From address: a plain address such as agent@example.com.
    smtp_from: str = ""
    smtp_timeout_seconds: float = 30

    # http_get: comma-separated hosts it may fetch (subdomains included). Empty: any public host.
    http_allowed_hosts: str = ""
    # Let http_get reach loopback and private addresses. Tests and trusted networks only.
    http_allow_private: bool = False
    http_timeout_seconds: float = 15
    http_max_bytes: int = 2_000_000
    http_max_chars: int = 20_000

    # Logging: "text" for people, "json" for log collectors (one JSON object per line).
    log_format: str = "text"
    log_level: str = "INFO"

    @property
    def abandoned_after_seconds(self) -> int:
        """A run still `running` this long after its last update has no task left on it.

        Longer than the broker's re-delivery window: a task whose worker was killed comes back
        within that window and continues the run itself. Settling the run any sooner would let
        a `replay` and that re-delivered task drive the same run at once.
        """
        return task_limits(self.task_time_limit_seconds)["visibility"] + 300

    @property
    def database_dsn(self) -> str:
        """database_url with database_password applied, if one is set."""
        if not self.database_password:
            return self.database_url
        url = make_url(self.database_url).set(password=self.database_password)
        return url.render_as_string(hide_password=False)


def task_limits(time_limit_seconds: int) -> dict[str, int]:
    """Celery limits for one task, in seconds.

    soft:       the task is interrupted and the run marked failed.
    hard:       the worker process is killed. Celery then acknowledges the task, so it is not
                retried; the API marks the run failed once it has been quiet for longer than
                that and the re-delivery window (Settings.abandoned_after_seconds).
    visibility: how long the Redis broker waits before re-delivering a task that was never
                acknowledged (its worker was killed outright). A task can sit reserved behind
                a running one for up to a full hard limit before it starts, hence twice that.
    """
    soft = max(60, time_limit_seconds)
    hard = soft + 60
    return {"soft": soft, "hard": hard, "visibility": 2 * hard + 300}


@lru_cache
def get_settings() -> Settings:
    secrets_dir = os.environ.get("ORCH_SECRETS_DIR") or None
    return Settings(_secrets_dir=secrets_dir)
