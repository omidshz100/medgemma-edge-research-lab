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
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS judge_runs (
            id INTEGER PRIMARY KEY,
            experiment_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            rubric_version TEXT NOT NULL,
            question_row_ids TEXT NOT NULL,
            config_json TEXT NOT NULL,
            estimate_usd REAL,
            estimate_note TEXT,
            data_approved INTEGER NOT NULL DEFAULT 0,
            retry_epoch INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            note TEXT,
            FOREIGN KEY(experiment_id) REFERENCES experiments(id)
        );
        CREATE TABLE IF NOT EXISTS judge_response_scores (
            id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            experiment_id INTEGER NOT NULL,
            question_row_id INTEGER NOT NULL,
            inference_id INTEGER NOT NULL,
            pass_kind TEXT NOT NULL,
            verdict TEXT NOT NULL,
            factual_correctness TEXT NOT NULL,
            completeness TEXT NOT NULL,
            reference_agreement TEXT NOT NULL,
            reasoning_quality TEXT NOT NULL,
            unsupported_claims TEXT NOT NULL,
            contradicts_reference INTEGER NOT NULL,
            potentially_harmful INTEGER NOT NULL,
            explanation TEXT NOT NULL,
            evidence TEXT NOT NULL,
            deterministic_correct INTEGER,
            deterministic_predicted TEXT,
            raw_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(run_id, inference_id, pass_kind),
            FOREIGN KEY(run_id) REFERENCES judge_runs(id),
            FOREIGN KEY(inference_id) REFERENCES inferences(id)
        );
        CREATE TABLE IF NOT EXISTS judge_pairs (
            id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            experiment_id INTEGER NOT NULL,
            question_row_id INTEGER NOT NULL,
            inference_low_id INTEGER NOT NULL,
            inference_high_id INTEGER NOT NULL,
            pass_kind TEXT NOT NULL,
            shown_first_id INTEGER NOT NULL,
            similarity INTEGER NOT NULL CHECK(similarity >= 0 AND similarity <= 100),
            equivalence TEXT NOT NULL,
            contradiction INTEGER NOT NULL,
            clinically_significant INTEGER NOT NULL,
            same_conclusion INTEGER NOT NULL,
            different_words_same_meaning INTEGER NOT NULL,
            different_facts INTEGER NOT NULL,
            different_numbers INTEGER NOT NULL,
            different_anatomy INTEGER NOT NULL,
            different_severity INTEGER NOT NULL,
            different_uncertainty INTEGER NOT NULL,
            omits_information INTEGER NOT NULL,
            explanation TEXT NOT NULL,
            excerpt_low TEXT NOT NULL,
            excerpt_high TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(run_id, inference_low_id, inference_high_id, pass_kind),
            FOREIGN KEY(run_id) REFERENCES judge_runs(id)
        );
        CREATE TABLE IF NOT EXISTS judge_api_calls (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            validation_run_id INTEGER,
            job_key TEXT,
            retry_epoch INTEGER,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            model TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            estimated_cost_usd REAL,
            latency_ms REAL,
            error TEXT,
            raw_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS judge_reference_cases (
            case_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            gold_relation TEXT NOT NULL,
            text_a TEXT NOT NULL,
            text_b TEXT NOT NULL,
            expected_similarity_min INTEGER,
            expected_similarity_max INTEGER,
            label_source TEXT NOT NULL,
            notes TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS judge_validation_runs (
            id INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            rubric_version TEXT NOT NULL,
            config_json TEXT NOT NULL,
            estimate_usd REAL,
            estimate_note TEXT,
            data_approved INTEGER NOT NULL DEFAULT 0,
            retry_epoch INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            note TEXT
        );
        CREATE TABLE IF NOT EXISTS judge_validation_results (
            id INTEGER PRIMARY KEY,
            validation_run_id INTEGER NOT NULL,
            case_id TEXT NOT NULL,
            pass_kind TEXT NOT NULL,
            shown_first TEXT NOT NULL,
            similarity INTEGER NOT NULL CHECK(similarity >= 0 AND similarity <= 100),
            equivalence TEXT NOT NULL,
            contradiction INTEGER NOT NULL,
            clinically_significant INTEGER NOT NULL,
            explanation TEXT NOT NULL,
            excerpt_a TEXT NOT NULL,
            excerpt_b TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(validation_run_id, case_id, pass_kind),
            FOREIGN KEY(validation_run_id) REFERENCES judge_validation_runs(id)
        );
        CREATE TABLE IF NOT EXISTS playground_tests (
            id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            prompt TEXT NOT NULL,
            reference TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            judge_json TEXT,
            model TEXT,
            estimated_cost_usd REAL
        );
        CREATE TABLE IF NOT EXISTS mcp_preparations (
            id INTEGER PRIMARY KEY,
            playground_test_id INTEGER NOT NULL,
            response_ids_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY(playground_test_id) REFERENCES playground_tests(id)
        );
        CREATE TABLE IF NOT EXISTS external_judgments (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            target_kind TEXT NOT NULL,
            playground_test_id INTEGER,
            experiment_id INTEGER,
            question_row_id INTEGER,
            response_ids_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            judge_model TEXT,
            rubric_version TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            summary TEXT,
            agreement_rate REAL,
            contradiction_rate REAL,
            matrix_json TEXT NOT NULL,
            groups_json TEXT NOT NULL,
            pair_count INTEGER NOT NULL,
            raw_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_external_judgments_playground
            ON external_judgments(playground_test_id, id);
        CREATE TABLE IF NOT EXISTS mcp_oauth_clients (
            client_id TEXT PRIMARY KEY,
            client_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mcp_oauth_transactions (
            txn TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mcp_oauth_codes (
            code_hash TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            expires_at REAL NOT NULL,
            used INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mcp_oauth_tokens (
            token_hash TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            expires_at REAL NOT NULL,
            revoked INTEGER NOT NULL
        );
        """
    )
    _seed_reference_cases(conn)
    _migrate_model_identity(conn)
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


def _add_column(conn: sqlite3.Connection, table: str, name: str, declaration: str) -> None:
    have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if name not in have:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _migrate_model_identity(conn: sqlite3.Connection) -> None:
    """Add nullable identity columns. Existing rows stay null, which means unknown."""
    for name, declaration in (
        ("model_id", "TEXT"),
        ("model_version", "TEXT"),
        ("model_repository", "TEXT"),
        ("model_revision", "TEXT"),
        ("gguf_filename", "TEXT"),
        ("model_sha256", "TEXT"),
        ("quantization", "TEXT"),
        ("engine", "TEXT"),
        ("engine_version", "TEXT"),
        ("context_size", "INTEGER"),
    ):
        _add_column(conn, "experiments", name, declaration)
    for name, declaration in (
        ("model_id", "TEXT"),
        ("model_version", "TEXT"),
        ("model_repository", "TEXT"),
        ("model_revision", "TEXT"),
        ("gguf_filename", "TEXT"),
        ("model_sha256", "TEXT"),
        ("quantization", "TEXT"),
        ("engine", "TEXT"),
        ("engine_version", "TEXT"),
        ("context_size", "INTEGER"),
        ("top_p", "REAL"),
        ("top_k", "INTEGER"),
        ("repeat_penalty", "REAL"),
        ("max_output_tokens", "INTEGER"),
    ):
        _add_column(conn, "inferences", name, declaration)
    _add_column(conn, "playground_tests", "evaluated_model_json", "TEXT")


def create_experiment(conn: sqlite3.Connection, name: str, config: dict) -> int:
    init_db(conn)
    now = utcnow()
    cur = conn.execute(
        "INSERT INTO experiments (name, status, config, created_at, updated_at) VALUES (?,?,?,?,?)",
        (name, "queued", json.dumps(config, ensure_ascii=False), now, now),
    )
    identity = config.get("evaluated_model") if isinstance(config.get("evaluated_model"), dict) else {}
    if identity.get("model_id"):
        conn.execute(
            """
            UPDATE experiments SET
                model_id=?, model_version=?, model_repository=?, model_revision=?,
                gguf_filename=?, model_sha256=?, quantization=?, engine=?, engine_version=?, context_size=?
            WHERE id=?
            """,
            (
                identity.get("model_id"),
                identity.get("model_version"),
                identity.get("model_repository"),
                identity.get("model_revision"),
                identity.get("gguf_filename"),
                identity.get("model_sha256"),
                identity.get("quantization"),
                identity.get("engine"),
                identity.get("engine_version"),
                identity.get("context_size"),
                int(cur.lastrowid),
            ),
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
            peak_ram_used_mb, min_ram_available_mb, hardware, error, created_at,
            model_id, model_version, model_repository, model_revision, gguf_filename,
            model_sha256, quantization, engine, engine_version, context_size,
            top_p, top_k, repeat_penalty, max_output_tokens
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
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
            row.get("model_id"),
            row.get("model_version"),
            row.get("model_repository"),
            row.get("model_revision"),
            row.get("gguf_filename"),
            row.get("model_sha256"),
            row.get("quantization"),
            row.get("engine"),
            row.get("engine_version"),
            row.get("context_size"),
            row.get("top_p"),
            row.get("top_k"),
            row.get("repeat_penalty"),
            row.get("max_output_tokens"),
        ),
    )
    conn.commit()


def json_loads(value: str | None, default=None):
    if not value:
        return default
    return json.loads(value)


def _seed_reference_cases(conn: sqlite3.Connection) -> None:
    path = ROOT / "judge" / "reference_cases.json"
    if not path.exists():
        return
    cases = json.loads(path.read_text(encoding="utf-8"))
    for case in cases:
        conn.execute(
            """
            INSERT OR IGNORE INTO judge_reference_cases (
                case_id, category, gold_relation, text_a, text_b,
                expected_similarity_min, expected_similarity_max, label_source, notes
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                case["case_id"],
                case["category"],
                case["gold_relation"],
                case["text_a"],
                case["text_b"],
                case.get("expected_similarity_min"),
                case.get("expected_similarity_max"),
                case["label_source"],
                case["notes"],
            ),
        )
