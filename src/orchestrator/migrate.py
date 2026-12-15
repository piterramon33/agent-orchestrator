"""Bring a database's schema up to date with the Alembic migrations in orchestrator/migrations.

Called on startup by every API and worker process (RunStore.from_url). It is safe to call
concurrently: on Postgres the whole upgrade runs in one transaction under an advisory lock, so
the second process waits and then finds nothing to do.

Databases created before migrations existed (tables present, no alembic_version) are stamped at
the baseline revision first, so their data is kept and only the later revisions run.
"""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine

BASELINE = "0001"
_LOCK_KEY = 7_243_871  # arbitrary but fixed: identifies "orchestrator migrations"


def alembic_config(connection: Connection) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", "orchestrator:migrations")
    cfg.attributes["connection"] = connection
    return cfg


def migrate(engine: Engine) -> None:
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _LOCK_KEY})
        cfg = alembic_config(conn)
        tables = inspect(conn)
        if tables.has_table("runs") and not tables.has_table("alembic_version"):
            command.stamp(cfg, BASELINE)
        command.upgrade(cfg, "head")


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as conn:
        if not inspect(conn).has_table("alembic_version"):
            return None
        return conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
