"""Read-only queries for the dataset explorer. These functions do not change questions."""

from __future__ import annotations

import json

from experiments.prompts import render


def _like(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def where(filters: dict) -> tuple[str, list]:
    clauses = ["dataset_name=?"]
    args: list = [filters["dataset"]]
    specialty = filters.get("specialty")
    if specialty and specialty != "(any)":
        clauses.append("IFNULL(medical_specialty,'(blank)')=?")
        args.append(specialty)
    split = filters.get("split")
    if split and split != "(any)":
        clauses.append("IFNULL(dataset_split,'(blank)')=?")
        args.append(split)
    task = filters.get("task")
    if task and task != "(any)":
        clauses.append("IFNULL(task_category,'(blank)')=?")
        args.append(task)
    query = (filters.get("query") or "").strip()
    if query:
        pattern = _like(query)
        clauses.append(
            "(prompt LIKE ? ESCAPE '\\' OR IFNULL(answer_options,'') LIKE ? ESCAPE '\\' OR question_id LIKE ? ESCAPE '\\')"
        )
        args.extend([pattern, pattern, pattern])
    return " AND ".join(clauses), args


def overview(conn, dataset: str) -> dict:
    total = conn.execute("SELECT COUNT(*) c FROM questions WHERE dataset_name=?", (dataset,)).fetchone()["c"]
    specialties = conn.execute(
        """
        SELECT IFNULL(medical_specialty,'(blank)') specialty, COUNT(*) n
        FROM questions WHERE dataset_name=?
        GROUP BY specialty ORDER BY n DESC, specialty
        """,
        (dataset,),
    ).fetchall()
    splits = [
        row["dataset_split"] or "(blank)"
        for row in conn.execute(
            "SELECT DISTINCT dataset_split FROM questions WHERE dataset_name=? ORDER BY 1",
            (dataset,),
        )
    ]
    tasks = [
        row["task_category"] or "(blank)"
        for row in conn.execute(
            "SELECT DISTINCT task_category FROM questions WHERE dataset_name=? ORDER BY 1",
            (dataset,),
        )
    ]
    registry = conn.execute("SELECT * FROM dataset_registry WHERE dataset_name=?", (dataset,)).fetchone()
    return {
        "dataset_name": dataset,
        "total": int(total),
        "specialty_count": len(specialties),
        "by_specialty": [(row["specialty"], int(row["n"])) for row in specialties],
        "splits": splits,
        "tasks": tasks,
        "source": registry["source"] if registry else None,
        "license": registry["license"] if registry else None,
        "version": registry["version"] if registry else None,
    }


def count_matching(conn, filters: dict) -> int:
    clause, args = where(filters)
    return int(conn.execute(f"SELECT COUNT(*) c FROM questions WHERE {clause}", args).fetchone()["c"])


def fetch_page(conn, filters: dict, offset: int, limit: int) -> list[dict]:
    clause, args = where(filters)
    rows = conn.execute(
        f"""
        SELECT id, question_id, dataset_name, dataset_split, medical_specialty, task_category,
               language, prompt, context, answer_options, ground_truth, reference_source,
               evaluation_method, metadata, content_hash
        FROM questions WHERE {clause}
        ORDER BY question_id
        LIMIT ? OFFSET ?
        """,
        [*args, int(limit), int(offset)],
    ).fetchall()
    return [dict(row) for row in rows]


def find_by_correct_answer(conn, dataset: str, term: str, limit: int = 20) -> tuple[int, list[dict]]:
    """Questions whose stored correct choice contains this text. No question is created."""
    pattern = _like(term.strip().lower())
    match = """
        dataset_name=?
        AND upper(trim(ground_truth)) IN ('A','B','C','D')
        AND lower(json_extract(answer_options, '$.' || upper(trim(ground_truth)))) LIKE ? ESCAPE '\\'
    """
    total = int(
        conn.execute(f"SELECT COUNT(*) c FROM questions WHERE {match}", (dataset, pattern)).fetchone()["c"]
    )
    rows = conn.execute(
        f"""
        SELECT id, question_id, dataset_name, dataset_split, medical_specialty, task_category,
               prompt, answer_options, ground_truth
        FROM questions WHERE {match}
        ORDER BY question_id
        LIMIT ?
        """,
        (dataset, pattern, int(limit)),
    ).fetchall()
    return total, [dict(row) for row in rows]


def matching_ids(conn, filters: dict) -> list[int]:
    clause, args = where(filters)
    rows = conn.execute(f"SELECT id FROM questions WHERE {clause} ORDER BY question_id", args).fetchall()
    return [int(row["id"]) for row in rows]


def rows_for_ids(conn, ids: list[int]) -> list:
    found = []
    for start in range(0, len(ids), 400):
        chunk = ids[start : start + 400]
        marks = ",".join("?" * len(chunk))
        found.extend(conn.execute(f"SELECT id, question_id FROM questions WHERE id IN ({marks})", chunk).fetchall())
    order = {int(value): index for index, value in enumerate(ids)}
    found.sort(key=lambda row: order[int(row["id"])])
    return found


def parse_options(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def playground_prompt(question: dict) -> str:
    """Prompt for the playground. The stored correct letter is not filled in."""
    copied = dict(question)
    copied["answer_options"] = parse_options(question.get("answer_options"))
    return render(copied, "medmcqa_mcq_v1" if copied["answer_options"] else "free_text_v1")


def experiment_config(chosen: list, name_filters: dict, repetitions: int, temperature: float, seeds: list, inference: dict, template: str) -> dict:
    return {
        "dataset_name": name_filters.get("dataset"),
        "specialty_filter": name_filters.get("specialty") or "(any)",
        "task_filter": name_filters.get("task") or "(any)",
        "question_row_ids": [int(row["id"]) for row in chosen],
        "question_ids": [row["question_id"] for row in chosen],
        "selection_rule": "questions chosen in the dataset explorer, ordered by question_id, before inference",
        "repetitions": int(repetitions),
        "temperature": float(temperature),
        "seeds": list(seeds[: int(repetitions)]),
        "template": template,
        "context_size": int(inference["context_size"]),
        "max_output_tokens": int(inference["max_output_tokens"]),
        "top_p": float(inference["top_p"]),
        "top_k": int(inference["top_k"]),
        "quantization": inference.get("quantization"),
        "model_path": inference.get("model_path"),
    }
