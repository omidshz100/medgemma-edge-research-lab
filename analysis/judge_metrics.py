"""Question-level GPT judge summaries. Deterministic accuracy stays a separate field."""

from __future__ import annotations

from judge.metrics import letter_verdict_table, repeated_agreement
from judge.pairs import off_diagonal_stats, similarity_matrix
from evaluation.stats import bootstrap_mean_ci, group_means


def question_judge_rows(conn, run_id: int) -> list[dict]:
    run = conn.execute("SELECT * FROM judge_runs WHERE id=?", (run_id,)).fetchone()
    if run is None:
        return []
    questions = conn.execute(
        """
        SELECT DISTINCT s.question_row_id, q.question_id, q.medical_specialty, q.task_category, q.prompt, q.ground_truth
        FROM judge_response_scores s
        JOIN questions q ON q.id = s.question_row_id
        WHERE s.run_id=? AND s.pass_kind='primary'
        ORDER BY s.question_row_id
        """,
        (run_id,),
    ).fetchall()
    rows = []
    for question in questions:
        qid = question["question_row_id"]
        scores = conn.execute(
            """
            SELECT s.*, i.repetition, i.raw_response, i.predicted
            FROM judge_response_scores s
            JOIN inferences i ON i.id = s.inference_id
            WHERE s.run_id=? AND s.question_row_id=? AND s.pass_kind='primary'
            ORDER BY i.repetition, i.id
            """,
            (run_id, qid),
        ).fetchall()
        pairs = conn.execute(
            """
            SELECT * FROM judge_pairs
            WHERE run_id=? AND question_row_id=? AND pass_kind='primary'
            ORDER BY inference_low_id, inference_high_id
            """,
            (run_id, qid),
        ).fetchall()
        ids = [int(row["inference_id"]) for row in scores]
        pair_scores = {
            (int(row["inference_low_id"]), int(row["inference_high_id"])): int(row["similarity"])
            for row in pairs
        }
        stats = off_diagonal_stats(
            [int(row["similarity"]) for row in pairs],
            [row["equivalence"] for row in pairs],
            [bool(row["contradiction"]) for row in pairs],
        )
        unverified = sum(1 for row in scores if row["verdict"] == "UNVERIFIED")
        letter_correct = [row["deterministic_correct"] for row in scores if row["deterministic_correct"] is not None]
        accuracy = (sum(int(item) for item in letter_correct) / len(letter_correct)) if letter_correct else None
        rows.append(
            {
                "question_row_id": qid,
                "question_id": question["question_id"],
                "medical_specialty": question["medical_specialty"],
                "task_category": question["task_category"],
                "prompt": question["prompt"],
                "ground_truth": question["ground_truth"],
                "n_responses": len(scores),
                "n_pairs": len(pairs),
                "ground_truth_accuracy": accuracy,
                "mean_semantic_similarity": stats["mean"],
                "median_semantic_similarity": stats["median"],
                "minimum_semantic_similarity": stats["minimum"],
                "std_semantic_similarity": stats["std"],
                "semantic_consistency": stats["semantic_consistency"],
                "contradiction_rate": stats["contradiction_rate"],
                "unverified_rate": (unverified / len(scores)) if scores else None,
                "all_runs_correct": bool(letter_correct) and all(int(item) == 1 for item in letter_correct),
                "matrix": similarity_matrix(ids, pair_scores),
                "response_ids": ids,
                "flags": _flags(accuracy, stats, unverified, len(scores)),
            }
        )
    return rows


def _flags(accuracy, stats, unverified: int, n_scores: int) -> list[str]:
    flags = []
    if accuracy == 1:
        flags.append("consistently_correct")
    if accuracy == 0:
        flags.append("consistently_incorrect")
    consistency = stats.get("semantic_consistency")
    if consistency is not None and consistency < 0.8:
        flags.append("semantically_inconsistent")
    if stats.get("contradiction_rate"):
        flags.append("medically_contradictory")
    if n_scores and unverified / n_scores > 0:
        flags.append("insufficiently_verified")
    return flags


def run_overview(conn, run_id: int) -> dict:
    rows = question_judge_rows(conn, run_id)
    similarities = [row["mean_semantic_similarity"] for row in rows if row["mean_semantic_similarity"] is not None]
    consistencies = [row["semantic_consistency"] for row in rows if row["semantic_consistency"] is not None]
    contradictions = [row["contradiction_rate"] for row in rows if row["contradiction_rate"] is not None]
    unverified = [row["unverified_rate"] for row in rows if row["unverified_rate"] is not None]
    accuracy = [row["ground_truth_accuracy"] for row in rows if row["ground_truth_accuracy"] is not None]
    return {
        "n_questions": len(rows),
        "ground_truth_accuracy": bootstrap_mean_ci(accuracy),
        "mean_semantic_similarity": bootstrap_mean_ci(similarities),
        "semantic_consistency": bootstrap_mean_ci(consistencies),
        "contradiction_rate": bootstrap_mean_ci(contradictions),
        "unverified_rate": bootstrap_mean_ci(unverified),
        "by_specialty_accuracy": group_means(rows, "medical_specialty", "ground_truth_accuracy"),
        "by_specialty_similarity": group_means(rows, "medical_specialty", "mean_semantic_similarity"),
        "by_specialty_contradiction": group_means(rows, "medical_specialty", "contradiction_rate"),
        "by_task_similarity": group_means(rows, "task_category", "mean_semantic_similarity"),
        "rows": rows,
    }


def response_detail(conn, run_id: int, question_row_id: int) -> dict:
    scores = [
        dict(row)
        for row in conn.execute(
            """
            SELECT s.*, i.repetition, i.raw_response, i.predicted, i.correct
            FROM judge_response_scores s
            JOIN inferences i ON i.id = s.inference_id
            WHERE s.run_id=? AND s.question_row_id=? AND s.pass_kind='primary'
            ORDER BY i.repetition, i.id
            """,
            (run_id, question_row_id),
        )
    ]
    pairs = [
        dict(row)
        for row in conn.execute(
            """
            SELECT * FROM judge_pairs
            WHERE run_id=? AND question_row_id=? AND pass_kind='primary'
            ORDER BY inference_low_id, inference_high_id
            """,
            (run_id, question_row_id),
        )
    ]
    primary = {
        (int(row["inference_low_id"]), int(row["inference_high_id"])): (row["equivalence"], int(row["similarity"]))
        for row in conn.execute(
            """
            SELECT inference_low_id, inference_high_id, equivalence, similarity
            FROM judge_pairs WHERE run_id=? AND question_row_id=? AND pass_kind='primary'
            """,
            (run_id, question_row_id),
        )
    }
    repeated = {
        (int(row["inference_low_id"]), int(row["inference_high_id"])): (row["equivalence"], int(row["similarity"]))
        for row in conn.execute(
            """
            SELECT inference_low_id, inference_high_id, equivalence, similarity
            FROM judge_pairs WHERE run_id=? AND question_row_id=? AND pass_kind='repeat'
            """,
            (run_id, question_row_id),
        )
    }
    reversed_rows = {
        (int(row["inference_low_id"]), int(row["inference_high_id"])): (row["equivalence"], int(row["similarity"]))
        for row in conn.execute(
            """
            SELECT inference_low_id, inference_high_id, equivalence, similarity
            FROM judge_pairs WHERE run_id=? AND question_row_id=? AND pass_kind='reversed'
            """,
            (run_id, question_row_id),
        )
    }
    return {
        "scores": scores,
        "pairs": pairs,
        "letter_comparison": letter_verdict_table(scores),
        "judge_repeat": repeated_agreement(primary, repeated),
        "position_bias": repeated_agreement(primary, reversed_rows),
    }
