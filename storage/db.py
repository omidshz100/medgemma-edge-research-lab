"""SQLite storage. One transaction per completed inference."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "lab.sqlite"


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(path: Path | None = None) -> sqlite3.Connection:
    db = path or DB_PATH
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS dataset_registry (
            dataset_name TEXT PRIMARY KEY,
            version TEXT,
            source TEXT,
            license TEXT,
            task_category TEXT,
            n_samples INTEGER,
            notes TEXT,
            imported_at TEXT
        );
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY,
            question_id TEXT NOT NULL,
            dataset_name TEXT NOT NULL,
            dataset_version TEXT,
            dataset_split TEXT,
            medical_specialty TEXT,
            task_category TEXT,
            difficulty_level TEXT,
            language TEXT,
            prompt TEXT NOT NULL,
            context TEXT,
            answer_options TEXT,
            ground_truth TEXT,
            reference_source TEXT,
            evaluation_method TEXT NOT NULL,
            metadata TEXT,
            content_hash TEXT NOT NULL,
            UNIQUE(dataset_name, dataset_split, question_id)
        );
        CREATE INDEX IF NOT EXISTS idx_questions_spec
            ON questions(dataset_name, medical_specialty, task_category);
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            config TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            note TEXT
        );
        CREATE TABLE IF NOT EXISTS inferences (
            id INTEGER PRIMARY KEY,
            experiment_id INTEGER NOT NULL,
            question_row_id INTEGER NOT NULL,
            repetition INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            temperature REAL,
            raw_response TEXT,
            predicted TEXT,
            correct INTEGER,
            invalid INTEGER,
            latency_ms REAL,
            ttft_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            prompt_tps REAL,
            gen_tps REAL,
            peak_ram_used_mb REAL,
            min_ram_available_mb REAL,
            hardware TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(experiment_id, question_row_id, repetition),
            FOREIGN KEY(experiment_id) REFERENCES experiments(id),
            FOREIGN KEY(question_row_id) REFERENCES questions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_inf_exp ON inferences(experiment_id);
        CREATE TABLE IF NOT EXISTS human_reviews (
            id INTEGER PRIMARY KEY,
            question_row_id INTEGER NOT NULL,
            experiment_id INTEGER,
            reviewer TEXT,
            judgment TEXT,
            notes TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()


def upsert_questions(conn: sqlite3.Connection, rows: list[dict], registry: dict) -> dict:
    init_db(conn)
    inserted = 0
    skipped = 0
    for row in rows:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO questions (
                question_id, dataset_name, dataset_version, dataset_split,
                medical_specialty, task_category, difficulty_level, language,
                prompt, context, answer_options, ground_truth, reference_source,
                evaluation_method, metadata, content_hash
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                row["question_id"],
                row["dataset_name"],
                row.get("dataset_version"),
                row.get("dataset_split"),
                row.get("medical_specialty"),
                row.get("task_category"),
                row.get("difficulty_level"),
                row.get("language"),
                row["prompt"],
                row.get("context"),
                json.dumps(row.get("answer_options"), ensure_ascii=False) if row.get("answer_options") is not None else None,
                row.get("ground_truth"),
                row.get("reference_source"),
                row["evaluation_method"],
                json.dumps(row.get("metadata") or {}, ensure_ascii=False),
                row["content_hash"],
            ),
        )
        if cur.rowcount:
            inserted += 1
        else:
            skipped += 1
    conn.execute(
        """
        INSERT INTO dataset_registry (dataset_name, version, source, license, task_category, n_samples, notes, imported_at)
        VALUES (?,?,?,?,?,?,?,?)
        ON CONFLICT(dataset_name) DO UPDATE SET
            version=excluded.version, source=excluded.source, license=excluded.license,
            task_category=excluded.task_category, n_samples=excluded.n_samples,
            notes=excluded.notes, imported_at=excluded.imported_at
        """,
        (
            registry["dataset_name"],
            registry.get("version"),
            registry.get("source"),
            registry.get("license"),
            registry.get("task_category"),
            registry.get("n_samples"),
            registry.get("notes"),
            utcnow(),
        ),
    )
    conn.commit()
    return {"inserted": inserted, "already_present": skipped}


def create_experiment(conn: sqlite3.Connection, name: str, config: dict) -> int:
    init_db(conn)
    now = utcnow()
    cur = conn.execute(
        "INSERT INTO experiments (name, status, config, created_at, updated_at) VALUES (?,?,?,?,?)",
        (name, "queued", json.dumps(config, ensure_ascii=False), now, now),
    )
    conn.commit()
    return int(cur.lastrowid)


def set_status(conn: sqlite3.Connection, experiment_id: int, status: str, note: str | None = None) -> None:
    now = utcnow()
    if status == "running":
        conn.execute(
            "UPDATE experiments SET status=?, updated_at=?, started_at=COALESCE(started_at, ?), note=COALESCE(?, note) WHERE id=?",
            (status, now, now, note, experiment_id),
        )
    elif status in {"completed", "failed", "interrupted"}:
        conn.execute(
            "UPDATE experiments SET status=?, updated_at=?, finished_at=?, note=COALESCE(?, note) WHERE id=?",
            (status, now, now, note, experiment_id),
        )
    else:
        conn.execute(
            "UPDATE experiments SET status=?, updated_at=?, note=COALESCE(?, note) WHERE id=?",
            (status, now, note, experiment_id),
        )
    conn.commit()


def insert_inference(conn: sqlite3.Connection, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO inferences (
            experiment_id, question_row_id, repetition, seed, temperature,
            raw_response, predicted, correct, invalid, latency_ms, ttft_ms,
            input_tokens, output_tokens, prompt_tps, gen_tps,
            peak_ram_used_mb, min_ram_available_mb, hardware, error, created_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            row["experiment_id"],
            row["question_row_id"],
            row["repetition"],
            row["seed"],
            row.get("temperature"),
            row.get("raw_response"),
            row.get("predicted"),
            row.get("correct"),
            row.get("invalid"),
            row.get("latency_ms"),
            row.get("ttft_ms"),
            row.get("input_tokens"),
            row.get("output_tokens"),
            row.get("prompt_tps"),
            row.get("gen_tps"),
            row.get("peak_ram_used_mb"),
            row.get("min_ram_available_mb"),
            json.dumps(row.get("hardware") or {}, ensure_ascii=False),
            row.get("error"),
            utcnow(),
        ),
    )
    conn.commit()


def json_loads(value: str | None, default=None):
    if not value:
        return default
    return json.loads(value)
