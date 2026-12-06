"""Persistence for judge runs. Existing inference rows are not updated."""

from __future__ import annotations

import json

from judge.settings import redact
from storage.db import init_db, json_loads, utcnow


def create_run(conn, experiment_id: int, model: str, question_row_ids: list[int], config: dict, estimate_usd: float | None, estimate_note: str, approved: bool) -> int:
    init_db(conn)
    now = utcnow()
    cur = conn.execute(
        """
        INSERT INTO judge_runs (
            experiment_id, status, model, prompt_version, rubric_version, question_row_ids,
            config_json, estimate_usd, estimate_note, data_approved, retry_epoch, created_at, updated_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,0,?,?)
        """,
        (
            experiment_id,
            "queued",
            model,
            config["prompt_version"],
            config["rubric_version"],
            json.dumps(question_row_ids),
            json.dumps(config, ensure_ascii=False),
            estimate_usd,
            estimate_note,
            1 if approved else 0,
            now,
            now,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def create_validation_run(conn, model: str, config: dict, estimate_usd: float | None, estimate_note: str, approved: bool) -> int:
    init_db(conn)
    now = utcnow()
    cur = conn.execute(
        """
        INSERT INTO judge_validation_runs (
            status, model, prompt_version, rubric_version, config_json, estimate_usd,
            estimate_note, data_approved, retry_epoch, created_at, updated_at
        ) VALUES (?,?,?,?,?,?,?,?,0,?,?)
        """,
        (
            "queued",
            model,
            config["prompt_version"],
            config["rubric_version"],
            json.dumps(config, ensure_ascii=False),
            estimate_usd,
            estimate_note,
            1 if approved else 0,
            now,
            now,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def set_run_status(conn, run_id: int, status: str, note: str | None = None, validation: bool = False) -> None:
    table = "judge_validation_runs" if validation else "judge_runs"
    now = utcnow()
    if status == "queued" and note == "resumed":
        conn.execute(
            f"UPDATE {table} SET status=?, note=?, retry_epoch=retry_epoch+1, updated_at=? WHERE id=?",
            (status, note, now, run_id),
        )
    else:
        conn.execute(
            f"UPDATE {table} SET status=?, note=COALESCE(?, note), updated_at=? WHERE id=?",
            (status, note, now, run_id),
        )
    conn.commit()


def load_run(conn, run_id: int, validation: bool = False):
    table = "judge_validation_runs" if validation else "judge_runs"
    row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (run_id,)).fetchone()
    return row


def run_config(row) -> dict:
    return json_loads(row["config_json"], {})


def question_ids(row) -> list[int]:
    return [int(item) for item in json.loads(row["question_row_ids"])]


def active_run(conn, experiment_id: int):
    return conn.execute(
        """
        SELECT * FROM judge_runs
        WHERE experiment_id=? AND status IN ('queued', 'running', 'paused')
        ORDER BY id DESC LIMIT 1
        """,
        (experiment_id,),
    ).fetchone()


def completed_pilot(conn, experiment_id: int) -> bool:
    rows = conn.execute(
        "SELECT question_row_ids FROM judge_runs WHERE experiment_id=? AND status='completed'",
        (experiment_id,),
    ).fetchall()
    for row in rows:
        if len(json.loads(row["question_row_ids"])) == 1:
            return True
    return False


def judged_question_ids(conn, experiment_id: int) -> set[int]:
    found = set()
    rows = conn.execute(
        "SELECT question_row_ids FROM judge_runs WHERE experiment_id=? AND status='completed'",
        (experiment_id,),
    ).fetchall()
    for row in rows:
        found.update(int(item) for item in json.loads(row["question_row_ids"]))
    return found


def record_call(conn, **row) -> None:
    secret = row.pop("secret", None)
    conn.execute(
        """
        INSERT INTO judge_api_calls (
            run_id, validation_run_id, job_key, retry_epoch, kind, status, model,
            input_tokens, output_tokens, estimated_cost_usd, latency_ms, error, raw_json, created_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            row.get("run_id"),
            row.get("validation_run_id"),
            row.get("job_key"),
            row.get("retry_epoch"),
            row["kind"],
            row["status"],
            row["model"],
            row.get("input_tokens"),
            row.get("output_tokens"),
            row.get("estimated_cost_usd"),
            row.get("latency_ms"),
            redact(row.get("error"), secret),
            redact(row.get("raw_json"), secret),
            utcnow(),
        ),
    )


def failure_count(conn, *, run_id: int | None, validation_run_id: int | None, job_key: str, epoch: int) -> int:
    if validation_run_id is not None:
        row = conn.execute(
            """
            SELECT COUNT(*) c FROM judge_api_calls
            WHERE validation_run_id=? AND job_key=? AND retry_epoch=? AND status!='ok'
            """,
            (validation_run_id, job_key, epoch),
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT COUNT(*) c FROM judge_api_calls
            WHERE run_id=? AND job_key=? AND retry_epoch=? AND status!='ok'
            """,
            (run_id, job_key, epoch),
        ).fetchone()
    return int(row["c"])


def save_response_scores(conn, run, rows: list[dict], call: dict) -> None:
    try:
        record_call(conn, **call)
        for row in rows:
            conn.execute(
                """
                INSERT INTO judge_response_scores (
                    run_id, experiment_id, question_row_id, inference_id, pass_kind, verdict,
                    factual_correctness, completeness, reference_agreement, reasoning_quality,
                    unsupported_claims, contradicts_reference, potentially_harmful, explanation,
                    evidence, deterministic_correct, deterministic_predicted, raw_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run["id"],
                    run["experiment_id"],
                    row["question_row_id"],
                    row["inference_id"],
                    row["pass_kind"],
                    row["verdict"],
                    row["factual_correctness"],
                    row["completeness"],
                    row["reference_agreement"],
                    row["reasoning_quality"],
                    json.dumps(row["unsupported_claims"], ensure_ascii=False),
                    1 if row["contradicts_reference"] else 0,
                    1 if row["potentially_harmful"] else 0,
                    row["explanation"],
                    row["evidence"],
                    row["deterministic_correct"],
                    row["deterministic_predicted"],
                    row["raw_json"],
                    utcnow(),
                ),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def save_pairs(conn, run, rows: list[dict], call: dict) -> None:
    try:
        record_call(conn, **call)
        for row in rows:
            conn.execute(
                """
                INSERT INTO judge_pairs (
                    run_id, experiment_id, question_row_id, inference_low_id, inference_high_id,
                    pass_kind, shown_first_id, similarity, equivalence, contradiction,
                    clinically_significant, same_conclusion, different_words_same_meaning,
                    different_facts, different_numbers, different_anatomy, different_severity,
                    different_uncertainty, omits_information, explanation, excerpt_low, excerpt_high,
                    raw_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run["id"],
                    run["experiment_id"],
                    row["question_row_id"],
                    row["inference_low_id"],
                    row["inference_high_id"],
                    row["pass_kind"],
                    row["shown_first_id"],
                    row["similarity"],
                    row["equivalence"],
                    1 if row["contradiction"] else 0,
                    1 if row["clinically_significant"] else 0,
                    1 if row["same_conclusion"] else 0,
                    1 if row["different_words_same_meaning"] else 0,
                    1 if row["different_facts"] else 0,
                    1 if row["different_numbers"] else 0,
                    1 if row["different_anatomy"] else 0,
                    1 if row["different_severity"] else 0,
                    1 if row["different_uncertainty"] else 0,
                    1 if row["omits_information"] else 0,
                    row["explanation"],
                    row["excerpt_low"],
                    row["excerpt_high"],
                    row["raw_json"],
                    utcnow(),
                ),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def save_validation_results(conn, validation_run_id: int, rows: list[dict], call: dict) -> None:
    try:
        record_call(conn, **call)
        for row in rows:
            conn.execute(
                """
                INSERT INTO judge_validation_results (
                    validation_run_id, case_id, pass_kind, shown_first, similarity, equivalence,
                    contradiction, clinically_significant, explanation, excerpt_a, excerpt_b, raw_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    validation_run_id,
                    row["case_id"],
                    row["pass_kind"],
                    row["shown_first"],
                    row["similarity"],
                    row["equivalence"],
                    1 if row["contradiction"] else 0,
                    1 if row["clinically_significant"] else 0,
                    row["explanation"],
                    row["excerpt_a"],
                    row["excerpt_b"],
                    row["raw_json"],
                    utcnow(),
                ),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def spent_usd(conn) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(estimated_cost_usd), 0) total FROM judge_api_calls WHERE estimated_cost_usd IS NOT NULL"
    ).fetchone()
    return float(row["total"])


def usage_summary(conn) -> dict:
    row = conn.execute(
        """
        SELECT COUNT(*) calls,
               SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) ok_calls,
               SUM(CASE WHEN status!='ok' THEN 1 ELSE 0 END) failed_calls,
               SUM(input_tokens) input_tokens,
               SUM(output_tokens) output_tokens,
               SUM(estimated_cost_usd) cost,
               AVG(latency_ms) latency_ms
        FROM judge_api_calls
        """
    ).fetchone()
    return {
        "calls": row["calls"] or 0,
        "ok_calls": row["ok_calls"] or 0,
        "failed_calls": row["failed_calls"] or 0,
        "input_tokens": row["input_tokens"],
        "output_tokens": row["output_tokens"],
        "estimated_cost_usd": row["cost"],
        "mean_latency_ms": row["latency_ms"],
    }


def done_response_ids(conn, run_id: int, pass_kind: str) -> set[int]:
    rows = conn.execute(
        "SELECT inference_id FROM judge_response_scores WHERE run_id=? AND pass_kind=?",
        (run_id, pass_kind),
    ).fetchall()
    return {int(row["inference_id"]) for row in rows}


def done_pair_keys(conn, run_id: int, pass_kind: str) -> set[tuple[int, int]]:
    rows = conn.execute(
        "SELECT inference_low_id, inference_high_id FROM judge_pairs WHERE run_id=? AND pass_kind=?",
        (run_id, pass_kind),
    ).fetchall()
    return {(int(row["inference_low_id"]), int(row["inference_high_id"])) for row in rows}


def done_validation_cases(conn, validation_run_id: int, pass_kind: str) -> set[str]:
    rows = conn.execute(
        "SELECT case_id FROM judge_validation_results WHERE validation_run_id=? AND pass_kind=?",
        (validation_run_id, pass_kind),
    ).fetchall()
    return {row["case_id"] for row in rows}
