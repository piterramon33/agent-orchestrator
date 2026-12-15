"""Alembic environment. Migrations run through orchestrator.migrate.migrate(), which passes an
open connection in `config.attributes["connection"]`; the `alembic` CLI is not needed."""

from alembic import context
from sqlalchemy import create_engine

from orchestrator.db import Base

config = context.config
target_metadata = Base.metadata


def run_migrations() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
        return
    # Fallback for the alembic CLI: `alembic -x url=postgresql+psycopg://... upgrade head`
    url = context.get_x_argument(as_dictionary=True).get("url") or config.get_main_option(
        "sqlalchemy.url"
    )
    engine = create_engine(url)
    with engine.begin() as conn:
        context.configure(connection=conn, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("offline (SQL script) mode is not supported")
run_migrations()
