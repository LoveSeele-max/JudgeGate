"""SQLite persistence for batch runs and cache entries."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def open_database(path: Path, *, readonly=False):
    if readonly:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                snapshot TEXT NOT NULL,
                finished_at TEXT
            );
            CREATE TABLE IF NOT EXISTS run_results (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                sample_id TEXT NOT NULL,
                status TEXT NOT NULL,
                request TEXT,
                result TEXT NOT NULL,
                cache_hit INTEGER NOT NULL,
                request_count INTEGER NOT NULL,
                PRIMARY KEY (run_id, sample_id)
            );
            CREATE TABLE IF NOT EXISTS step_cache (
                step TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                result TEXT NOT NULL,
                PRIMARY KEY (step, cache_key)
            );
        """)
        yield connection
    finally:
        connection.close()


def create_run(db, run_id, snapshot, *, reuse_successes_from=None):
    with db:
        db.execute("INSERT INTO runs (run_id, snapshot) VALUES (?, ?)", (run_id, json.dumps(snapshot)))
        if reuse_successes_from is not None:
            db.execute(
                """INSERT INTO run_results (run_id, sample_id, status, request, result, cache_hit, request_count)
                   SELECT ?, sample_id, status,
                          json_set(COALESCE(NULLIF(request, 'null'), '{}'), '$.reused_from_run_id', run_id),
                          result, 0, 0
                   FROM run_results
                   WHERE run_id = ? AND status IN ('PASS', 'FAIL')""",
                (run_id, reuse_successes_from),
            )


def run_snapshot(db, run_id):
    row = db.execute("SELECT snapshot FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"run not found: {run_id}")
    return json.loads(row["snapshot"])


def saved_samples(db, run_id):
    rows = db.execute("SELECT sample_id FROM run_results WHERE run_id = ?", (run_id,))
    return {row["sample_id"] for row in rows}


def cached_result(db, key):
    row = db.execute("SELECT result FROM step_cache WHERE step = 'vlm' AND cache_key = ?", (key,)).fetchone()
    return json.loads(row["result"]) if row is not None else None


def save_result(db, run_id, sample_id, status, request, result, *, key, hit, request_count):
    result_json = json.dumps(result, ensure_ascii=False)
    with db:
        db.execute(
            """INSERT INTO run_results (run_id, sample_id, status, request, result, cache_hit, request_count)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, sample_id, status, json.dumps(request), result_json, int(hit), request_count),
        )
        if key is not None and status != "ERROR" and not hit:
            db.execute(
                "INSERT OR IGNORE INTO step_cache (step, cache_key, result) VALUES ('vlm', ?, ?)",
                (key, result_json),
            )


def complete_run(db, run_id, finished_at):
    with db:
        db.execute("UPDATE runs SET finished_at = COALESCE(finished_at, ?) WHERE run_id = ?", (finished_at, run_id))
    row = db.execute(
        """SELECT COUNT(*) AS completed,
                  COALESCE(SUM(status = 'ERROR'), 0) AS errors,
                  COALESCE(SUM(cache_hit), 0) AS cache_hits,
                  COALESCE(SUM(request_count), 0) AS requests,
                  COALESCE(SUM(json_type(request, '$.tools.degradation') IS NOT NULL), 0) AS degraded
           FROM run_results WHERE run_id = ?""",
        (run_id,),
    ).fetchone()
    return dict(row)
