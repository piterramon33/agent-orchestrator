"""Runtime settings, read from ORCH_* environment variables (or a .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ORCH_", env_file=".env", extra="ignore")

    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 16000
    max_iterations: int = 12

    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+psycopg://orchestrator:orchestrator@localhost:5432/orchestrator"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    workspace_dir: str = "./workspace"
    memory_ttl_seconds: int = 7 * 24 * 3600

    # API auth: comma-separated "name:token" pairs, e.g. "alice:s3cret,bob:0ther".
    # With none set the API refuses every request except /health, unless auth_disabled is true.
    api_tokens: str = ""
    auth_disabled: bool = False
    # Whoever started a run may not approve its actions, unless this is true (single-user setups).
    allow_self_approval: bool = False

    # A run waiting for approval expires after this many seconds (0 = never).
    approval_ttl_seconds: int = 24 * 3600
    # Stop a run once it has used this many Claude tokens in total (0 = no limit).
    run_token_budget: int = 2_000_000

    # Approval notifications: POST a JSON event here when a run pauses for approval.
    # With a secret set, requests are signed (X-Orchestrator-Signature: sha256=<hmac>).
    approval_webhook_url: str = ""
    approval_webhook_secret: str = ""
    # Public address of this API, used for links in notifications.
    public_base_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
