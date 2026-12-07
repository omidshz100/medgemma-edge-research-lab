from datasets.explore import count_matching, experiment_config, fetch_page, find_by_correct_answer, overview, playground_prompt
from inference.probe import brand_prompts, contains_target
from storage.db import connect, init_db, upsert_questions


def _question(qid, specialty="Medicine", prompt=None, truth="B"):
    return {
        "question_id": qid,
        "dataset_name": "Fixture",
        "dataset_version": "v",
        "dataset_split": "validation",
        "medical_specialty": specialty,
        "task_category": "multiple-choice question answering",
        "difficulty_level": None,
        "language": "en",
        "prompt": prompt or f"Question {qid} about a stored symptom",
        "context": None,
        "answer_options": {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"},
        "ground_truth": truth,
        "reference_source": "fixture",
        "evaluation_method": "exact_match_option_letter",
        "metadata": {},
        "content_hash": f"hash-{qid}",
    }


def _lab(tmp_path, rows):
    conn = connect(tmp_path / "lab.sqlite")
    init_db(conn)
    registry = {
        "dataset_name": "Fixture",
        "version": "v",
        "source": "test-source",
        "license": "test",
        "task_category": "multiple-choice question answering",
        "n_samples": len(rows),
        "notes": "{}",
    }
    upsert_questions(conn, rows, registry)
    return conn


def test_overview_counts_come_from_stored_rows(tmp_path):
    conn = _lab(tmp_path, [_question("a", "Medicine"), _question("b", "Medicine"), _question("c", "Dental")])
    stats = overview(conn, "Fixture")
    assert stats["total"] == 3
    assert stats["specialty_count"] == 2
    assert stats["by_specialty"][0] == ("Medicine", 2)
    assert stats["splits"] == ["validation"]
    assert stats["tasks"] == ["multiple-choice question answering"]
    assert stats["source"] == "test-source"


def test_search_and_paging_cover_every_stored_question(tmp_path):
    rows = [_question(f"q{i:04d}", prompt=f"ordinary question {i}") for i in range(201)]
    rows[-1]["prompt"] = "unique zebra diagnosis marker"
    conn = _lab(tmp_path, rows)
    filters = {"dataset": "Fixture", "specialty": "(any)", "task": "(any)", "split": "(any)", "query": "zebra"}
    assert count_matching(conn, filters) == 1
    found = fetch_page(conn, filters, 0, 1)
    assert found[0]["question_id"] == "q0200"
    page = fetch_page(conn, {"dataset": "Fixture"}, 200, 1)
    assert page[0]["question_id"] == "q0200"


def test_playground_prompt_does_not_fill_in_the_correct_letter(tmp_path):
    conn = _lab(tmp_path, [_question("a", truth="C")])
    row = fetch_page(conn, {"dataset": "Fixture"}, 0, 1)[0]
    text = playground_prompt(row)
    assert "Answer: C" not in text
    assert "C. gamma" in text
    assert row["ground_truth"] == "C"


def test_brand_probe_does_not_put_the_target_in_the_prompt():
    prompts = brand_prompts("flurbiprofen")
    assert len(prompts) == 3
    assert all("froben" not in prompt.casefold() for prompt in prompts)
    assert contains_target("The brand is Froben.", "forben") is False
    assert contains_target("Sold as Froben tablets", "Froben") is True


def test_correct_answer_lookup_returns_only_the_matching_choice(tmp_path):
    decoy = _question("decoy", prompt="Which drug is a loop diuretic?")
    decoy["answer_options"] = {"A": "flurbiprofen", "B": "furosemide", "C": "propranolol", "D": "aspirin"}
    decoy["ground_truth"] = "B"
    target = _question("target", prompt="Which brand name contains flurbiprofen?")
    target["answer_options"] = {"A": "Lasix", "B": "Froben", "C": "Inderal", "D": "Panadol"}
    target["ground_truth"] = "B"
    conn = _lab(tmp_path, [decoy, target])
    total, rows = find_by_correct_answer(conn, "Fixture", "Froben")
    assert total == 1
    assert rows[0]["question_id"] == "target"
    assert rows[0]["prompt"] == "Which brand name contains flurbiprofen?"
    missed, _ = find_by_correct_answer(conn, "Fixture", "forben")
    assert missed == 0


def test_experiment_config_keeps_the_selected_ids_and_repetitions():
    chosen = [{"id": 4, "question_id": "aa"}, {"id": 9, "question_id": "bb"}]
    config = experiment_config(
        chosen,
        {"dataset": "Fixture", "specialty": "Medicine", "task": "(any)"},
        3,
        0.7,
        [1009, 1013, 1019, 1021],
        {"context_size": 4096, "max_output_tokens": 256, "top_p": 0.95, "top_k": 64, "quantization": "Q4", "model_path": "m.gguf"},
        "medmcqa_mcq_v1",
    )
    assert config["question_row_ids"] == [4, 9]
    assert config["repetitions"] == 3
    assert config["seeds"] == [1009, 1013, 1019]
    assert "ground_truth" not in config
