from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker
from app.core.config import DATABASE_URL, DATABASE_DIR

DATABASE_DIR.mkdir(parents=True, exist_ok=True)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    future=True,
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    if DATABASE_URL.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _run_safe_migrations():
    """Safely add new columns to existing SQLite tables without deleting any data."""
    if not DATABASE_URL.startswith("sqlite"):
        return
    new_columns = [
        ("ae_error", "REAL"),
        ("ae_is_anomaly", "INTEGER DEFAULT 0"),
        ("ae_risk", "REAL"),
        ("seq_probs", "TEXT"),
        ("transformer_probs", "TEXT"),
        ("gnn_score", "REAL"),
        ("campaign_id", "VARCHAR(64)"),
        ("correlated_entities", "TEXT"),
        ("path_used", "VARCHAR(32)"),
    ]
    with engine.begin() as conn:
        rows = conn.exec_driver_sql("PRAGMA table_info(ml_predictions);").fetchall()
        existing = {row[1] for row in rows}
        for col_name, col_type in new_columns:
            if col_name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE ml_predictions ADD COLUMN {col_name} {col_type};")
        # Ensure helpful indexes exist on migrated columns
        conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_ml_predictions_campaign_id ON ml_predictions (campaign_id);")
        conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_ml_predictions_path_used ON ml_predictions (path_used);")


def init_db():
    # Ensure all ORM models are registered on Base.metadata
    from app.db import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _run_safe_migrations()
