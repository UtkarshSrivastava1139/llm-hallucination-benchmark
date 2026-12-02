import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


SCHEMA_TABLES = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    name TEXT,
    configuration TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS responses (
    response_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    prompt_variant TEXT NOT NULL,
    repetition INTEGER NOT NULL,
    model_response TEXT,
    reasoning_text TEXT,
    token_usage TEXT,
    latency_seconds REAL,
    finish_reason TEXT,
    request_status TEXT NOT NULL,
    error_details TEXT,
    error_category TEXT,
    http_status INTEGER,
    retry_count INTEGER NOT NULL DEFAULT 0,
    request_id TEXT,
    raw_response TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    response_id TEXT NOT NULL UNIQUE,
    correctness TEXT NOT NULL,
    hallucination_label TEXT NOT NULL,
    abstention_label TEXT NOT NULL,
    evaluator TEXT NOT NULL,
    evaluation_metadata TEXT,
    FOREIGN KEY(response_id) REFERENCES responses(response_id)
);

CREATE TABLE IF NOT EXISTS evaluation_history (
    evaluation_history_id TEXT PRIMARY KEY,
    response_id TEXT NOT NULL,
    evaluator_version TEXT NOT NULL,
    correctness TEXT NOT NULL,
    hallucination_label TEXT NOT NULL,
    abstention_label TEXT NOT NULL,
    evaluator TEXT NOT NULL,
    evaluation_metadata TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(response_id, evaluator_version),
    FOREIGN KEY(response_id) REFERENCES responses(response_id)
);

CREATE TABLE IF NOT EXISTS experiment_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    denominator INTEGER,
    confidence_interval TEXT,
    metadata TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);

CREATE TABLE IF NOT EXISTS experiment_metric_history (
    metric_history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    evaluator_version TEXT NOT NULL,
    metric_value REAL,
    denominator INTEGER,
    confidence_interval TEXT,
    metadata TEXT,
    recorded_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(experiment_id, provider, model_id, metric_name, evaluator_version),
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);
"""

SCHEMA_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_experiments_status_completed
    ON experiments(status, completed_at);

CREATE INDEX IF NOT EXISTS idx_responses_exp_prov_model
    ON responses(experiment_id, provider, model_id);

CREATE INDEX IF NOT EXISTS idx_responses_lookup
    ON responses(experiment_id, model_id, question_id, prompt_variant, repetition);

CREATE INDEX IF NOT EXISTS idx_responses_question_id
    ON responses(question_id);

CREATE INDEX IF NOT EXISTS idx_experiment_metrics_exp_model
    ON experiment_metrics(experiment_id, model_id, metric_name);

CREATE INDEX IF NOT EXISTS idx_experiment_metrics_exp_prov_model
    ON experiment_metrics(experiment_id, provider, model_id, metric_name);

CREATE INDEX IF NOT EXISTS idx_evaluation_history_response_version
    ON evaluation_history(response_id, evaluator_version);

CREATE INDEX IF NOT EXISTS idx_metric_history_exp_version
    ON experiment_metric_history(experiment_id, evaluator_version);
"""

SCHEMA = SCHEMA_TABLES + "\n" + SCHEMA_INDEXES


class BenchmarkDatabase:
    def __init__(self, path: str | Path = "results/benchmark.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        with closing(self.connect()) as connection:
            connection.executescript(SCHEMA_TABLES)
            cols = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(experiment_metrics)"
                ).fetchall()
            }
            if "provider" not in cols:
                connection.execute(
                    "ALTER TABLE experiment_metrics ADD COLUMN provider TEXT NOT NULL DEFAULT ''"
                )
                connection.commit()
            response_cols = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(responses)"
                ).fetchall()
            }
            response_migrations = {
                "error_category": "TEXT",
                "http_status": "INTEGER",
                "retry_count": "INTEGER NOT NULL DEFAULT 0",
                "request_id": "TEXT",
            }
            for column, definition in response_migrations.items():
                if column not in response_cols:
                    connection.execute(
                        f"ALTER TABLE responses ADD COLUMN {column} {definition}"
                    )
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluation_history (
                    evaluation_history_id, response_id, evaluator_version,
                    correctness, hallucination_label, abstention_label, evaluator,
                    evaluation_metadata
                )
                SELECT
                    'legacy:' || evaluation_id,
                    response_id,
                    'legacy',
                    correctness,
                    hallucination_label,
                    abstention_label,
                    evaluator,
                    evaluation_metadata
                FROM evaluations
                """
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO experiment_metric_history (
                    experiment_id, provider, model_id, metric_name,
                    evaluator_version, metric_value, denominator,
                    confidence_interval, metadata
                )
                SELECT
                    experiment_id,
                    COALESCE(provider, ''),
                    model_id,
                    metric_name,
                    'legacy',
                    metric_value,
                    denominator,
                    confidence_interval,
                    metadata
                FROM experiment_metrics
                """
            )
            connection.commit()
            connection.executescript(SCHEMA_INDEXES)

    def execute(self, statement: str, parameters: tuple = (), commit: bool = True):
        with closing(self.connect()) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(statement, parameters)
            if commit:
                connection.commit()

    def fetchone(self, statement: str, parameters: tuple = ()):
        with closing(self.connect()) as connection:
            return connection.execute(statement, parameters).fetchone()

    def fetchall(self, statement: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        with closing(self.connect()) as connection:
            return connection.execute(statement, parameters).fetchall()
