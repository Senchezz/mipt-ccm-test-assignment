"""Store immutable run configurations and atomic per-query checkpoints."""

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock


def stable_json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_results(directory: Path) -> list[dict]:
    """Read saved results from one run without opening or creating an empty database."""
    path = directory / "queries.sqlite3"
    if not path.is_file():
        raise FileNotFoundError(path)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT payload FROM queries ORDER BY rowid")
        return [json.loads(payload) for (payload,) in rows]


class Checkpoints:
    def __init__(self, connection):
        self.connection = connection
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS queries (
                dataset TEXT NOT NULL, method TEXT NOT NULL, budget INTEGER NOT NULL,
                context_id INTEGER NOT NULL, qa_id TEXT NOT NULL, status TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY (dataset, method, budget, context_id, qa_id)
            );
            CREATE TABLE IF NOT EXISTS contexts (
                dataset TEXT NOT NULL, method TEXT NOT NULL, budget INTEGER NOT NULL,
                context_id INTEGER NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (dataset, method, budget, context_id)
            );
        """)

    def complete_ids(self, key: tuple) -> set[str]:
        rows = self.connection.execute(
            """SELECT qa_id FROM queries WHERE dataset=? AND method=? AND budget=?
               AND context_id=? AND status IN ('ok', 'parse_error')""", key
        )
        return {qa_id for (qa_id,) in rows}

    def record(self, key: tuple, row: dict) -> None:
        """Commit after each query, overwriting only retried rows of the same run."""
        self.connection.execute(
            "INSERT OR REPLACE INTO queries VALUES (?, ?, ?, ?, ?, ?, ?)",
            (*key, row["qa_pair_id"], row["status"], stable_json(row)),
        )
        self.connection.commit()

    def context(self, key: tuple) -> dict | None:
        row = self.connection.execute("SELECT payload FROM contexts WHERE dataset=? AND method=? AND budget=? AND context_id=?", key).fetchone()
        return json.loads(row[0]) if row else None

    def save_context(self, key: tuple, info: dict) -> None:
        self.connection.execute("INSERT OR REPLACE INTO contexts VALUES (?, ?, ?, ?, ?)", (*key, stable_json(info)))
        self.connection.commit()


@contextmanager
def open_run(root: Path, config: dict, *, force: bool = False, resume: bool = True):
    """Open a run under a content-derived ID, excluding concurrent writers."""
    serialized = stable_json(config)
    signature = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
    run_id = f"{signature}-{uuid.uuid4().hex[:8]}" if force else signature
    directory = root / config["backend"]["backend"] / config["mode"] / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / "run.lock", timeout=0):
        metadata = directory / "config.json"
        if metadata.exists():
            previous = json.loads(metadata.read_text(encoding="utf-8"))
            if previous != {"run_id": run_id, "config": json.loads(serialized)}:
                raise ValueError(f"Run configuration collision in {directory}")
            if not resume:
                raise FileExistsError(f"Run already exists at {directory}; use --resume or --force")
        else:
            temporary = metadata.with_suffix(".tmp")
            temporary.write_text(json.dumps({"run_id": run_id, "config": config}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
            temporary.replace(metadata)
        connection = sqlite3.connect(directory / "queries.sqlite3")
        try:
            yield directory, Checkpoints(connection)
        finally:
            connection.close()
