import json

from analysis.comparison import compare, matched
from inference.catalog import by_key, generation_allowed, preflight, unknown_model
from judge.playground import save_test
from lab_mcp import service
from storage.db import connect, create_experiment, init_db, insert_inference, upsert_questions


def _question():
    return {
        "question_id": "q1",
        "dataset_name": "Fixture",
        "dataset_version": "v",
        "dataset_split": "validation",
        "medical_specialty": "cardiology",
        "task_category": "multiple-choice question answering",
        "difficulty_level": None,
        "language": "en",
        "prompt": "Question",
        "context": None,
        "answer_options": {"A": "one", "B": "two", "C": "three", "D": "four"},
        "ground_truth": "A",
        "reference_source": "fixture",
        "evaluation_method": "exact_match_option_letter",
        "metadata": {},
        "content_hash": "hash-q1",
    }


def test_medgemma_2_q4_does_not_fit(monkeypatch):
    monkeypatch.setattr(
        "inference.catalog.memory_bytes",
        lambda: {"total": 7599228 * 1024, "available": 1326644 * 1024, "reclaimable": 3639192 * 1024},
    )
    decision = preflight(by_key("medgemma-2-e4b-it"))
    assert decision["weight_bytes"] == 5648984352
    assert decision["allowed"] is False
    assert any("5648984352" in reason for reason in decision["reasons"])


def test_historical_rows_stay_unknown_and_new_rows_keep_their_model(tmp_path):
    conn = connect(tmp_path / "lab.sqlite")
    init_db(conn)
    upsert_questions(conn, [_question()], {"dataset_name": "Fixture", "version": "v", "source": "t", "license": "t", "task_category": "multiple-choice question answering", "n_samples": 1, "notes": "{}"})
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    old = create_experiment(conn, "old", {"question_row_ids": [question_id], "repetitions": 1, "temperature": 0.7})
    insert_inference(conn, {
        "experiment_id": old, "question_row_id": question_id, "repetition": 0, "seed": 1009,
        "temperature": 0.7, "raw_response": "A", "predicted": "A", "correct": 1, "invalid": 0,
        "latency_ms": 1, "ttft_ms": 1, "input_tokens": 1, "output_tokens": 1, "prompt_tps": None,
        "gen_tps": None, "peak_ram_used_mb": 1, "min_ram_available_mb": 1, "hardware": {}, "error": None,
    })
    assert conn.execute("SELECT model_id FROM inferences WHERE experiment_id=?", (old,)).fetchone()["model_id"] is None
    assert conn.execute("SELECT model_id FROM experiments WHERE id=?", (old,)).fetchone()["model_id"] is None
    identity = {
        "model_id": "google/medgemma-1.5-4b-it",
        "model_version": "1.5",
        "model_repository": "google/medgemma-1.5-4b-it",
        "model_revision": None,
        "gguf_filename": "medgemma-1.5-4b-it-Q4_K_M.gguf",
        "model_sha256": "abc",
        "quantization": "Q4_K_M",
        "engine": "llama.cpp",
        "engine_version": "test",
        "context_size": 4096,
        "display_name": "MedGemma 1.5 4B IT",
    }
    new = create_experiment(conn, "new", {"question_row_ids": [question_id], "repetitions": 1, "evaluated_model": identity, "temperature": 0.0, "seeds": [1009]})
    assert conn.execute("SELECT model_id, quantization FROM experiments WHERE id=?", (new,)).fetchone()["model_id"] == "google/medgemma-1.5-4b-it"
    assert unknown_model()["identity_status"] == "unknown"
    assert generation_allowed(None, identity)[0] is True
    assert generation_allowed(identity, {"model_id": "google/medgemma-2-E4B-it", "quantization": "Q4_K_M"})[0] is False
    saved = save_test(conn, "prompt", "", [{"seed": 1009, "text": "A", "evaluated_model": identity}])
    stored = json.loads(conn.execute("SELECT evaluated_model_json FROM playground_tests WHERE id=?", (saved,)).fetchone()["evaluated_model_json"])
    assert stored["model_id"] == "google/medgemma-1.5-4b-it"
    packet = service.experiment_results(conn, old)
    assert packet["questions"][0]["evaluated_model"]["identity_status"] == "unknown"
    assert packet["questions"][0]["evaluated_model"]["model_id"] is None


def test_comparison_marks_different_configurations(tmp_path):
    conn = connect(tmp_path / "lab.sqlite")
    init_db(conn)
    upsert_questions(conn, [_question()], {"dataset_name": "Fixture", "version": "v", "source": "t", "license": "t", "task_category": "multiple-choice question answering", "n_samples": 1, "notes": "{}"})
    question_id = conn.execute("SELECT id FROM questions").fetchone()["id"]
    left = create_experiment(conn, "left", {"question_row_ids": [question_id], "repetitions": 1, "temperature": 0.7, "seeds": [1009]})
    right = create_experiment(conn, "right", {"question_row_ids": [question_id], "repetitions": 1, "temperature": 0.0, "seeds": [1009]})
    assert matched({"temperature": 0.7}, {"temperature": 0.0}) is False
    report = compare(conn, left, right)
    assert report["matched"] is False
    assert report["comparison"] == "different questions or configuration"
    assert report["left"]["semantic_status"] == "not_judged"
    assert report["left"]["judge_model"] is None
