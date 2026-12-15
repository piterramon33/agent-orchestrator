"""The Alembic migrations build exactly the schema the models describe (no drift), and a
database made before migrations existed is adopted without losing its rows."""

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from orchestrator.db import Base, RunStore
from orchestrator.migrate import alembic_config, current_revision, migrate


def _head() -> str:
    with create_engine("sqlite://").connect() as conn:
        return ScriptDirectory.from_config(alembic_config(conn)).get_current_head()


def _drift(engine) -> list:
    with engine.connect() as conn:
        return compare_metadata(MigrationContext.configure(conn), Base.metadata)


def test_migrations_match_the_models(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    migrate(engine)
    assert current_revision(engine) == _head()
    assert _drift(engine) == []
    migrate(engine)  # a second process starting up finds nothing to do
    assert current_revision(engine) == _head()


def test_a_database_from_before_migrations_is_stamped_and_upgraded(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as conn:  # the schema as `create_all` built it at the baseline
        command.upgrade(alembic_config(conn), "0001")
        conn.execute(text("DROP TABLE alembic_version"))
        conn.execute(
            text(
                "INSERT INTO runs (id, goal, memory_namespace, status, created_at, updated_at) "
                "VALUES ('old-run', 'kept', 'default', 'completed', "
                "CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
    assert current_revision(engine) is None

    migrate(engine)

    assert current_revision(engine) == _head()
    assert "tool_executions" in inspect(engine).get_table_names()
    run = RunStore(engine).get_run("old-run")
    assert run.goal == "kept" and run.created_by is None and run.tokens_used == 0
