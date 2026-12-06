import json

from experiments.worker import next_item
from storage.db import connect, create_experiment, init_db, insert_inference, upsert_questions


def _question(qid="q1"):
    return {
        "question_id": qid,
        "dataset_name": "Fixture",
        "dataset_version": "v",
        "dataset_split": "validation",
        "medical_specialty": None,
        "task_category": "multiple-choice question answering",
        "difficulty_level": None,
        "language": "en",
        "prompt": f"Question {qid}",
        "context": None,
        "answer_options": {"A": "one", "B": "two", "C": "three", "D": "four"},
        "ground_truth": "A",
        "reference_source": "fixture",
        "evaluation_method": "exact_match_option_letter",
        "metadata": {},
        "content_hash": f"hash-{qid}",
    }


def test_duplicate_import_and_checkpoint(tmp_path):
    conn = connect(tmp_path / "lab.sqlite")
    init_db(conn)
    registry = {"dataset_name": "Fixture", "version": "v", "source": "test", "license": "test", "task_category": "multiple-choice question answering", "n_samples": 1, "notes": "{}"}
    first = upsert_questions(conn, [_question(), _question("q2")], registry)
    second = upsert_questions(conn, [_question(), _question("q2")], registry)
    assert first["inserted"] == 2
    assert second["inserted"] == 0
    assert second["already_present"] == 2
    ids = [row["id"] for row in conn.execute("SELECT id FROM questions ORDER BY id")]
    exp = create_experiment(conn, "checkpoint", {"question_row_ids": ids, "repetitions": 2})
    assert next_item(conn, exp, ids, 2) == (ids[0], 0)
    insert_inference(conn, {
        "experiment_id": exp, "question_row_id": ids[0], "repetition": 0, "seed": 1009,
        "temperature": 0.7, "raw_response": "Answer: A", "predicted": "A", "correct": 1,
        "invalid": 0, "latency_ms": 10, "ttft_ms": 5, "input_tokens": 20, "output_tokens": 4,
        "prompt_tps": None, "gen_tps": None, "peak_ram_used_mb": 1000, "min_ram_available_mb": 4000,
        "hardware": {}, "error": None,
    })
    assert next_item(conn, exp, ids, 2) == (ids[0], 1)
    saved = json.loads(conn.execute("SELECT config FROM experiments WHERE id=?", (exp,)).fetchone()["config"])
    assert saved["question_row_ids"] == ids
