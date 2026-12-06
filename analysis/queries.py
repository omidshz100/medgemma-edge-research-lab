"""Read-only aggregates for the dashboard and reports."""

from __future__ import annotations

import json
from collections import defaultdict

from evaluation.metrics import aggregate, question_metrics
from evaluation.stats import bootstrap_mean_ci, group_means, summarize


def experiment_question_rows(conn, experiment_id: int) -> list[dict]:
    inferences = conn.execute(
        """
        SELECT i.*, q.question_id, q.medical_specialty, q.task_category, q.dataset_name,
               q.ground_truth, q.prompt, q.context, q.answer_options, q.evaluation_method
        FROM inferences i
        JOIN questions q ON q.id = i.question_row_id
        WHERE i.experiment_id=?
        ORDER BY q.id, i.repetition
        """,
        (experiment_id,),
    ).fetchall()
    grouped = defaultdict(list)
    meta = {}
    for row in inferences:
        grouped[row["question_row_id"]].append(row)
        meta[row["question_row_id"]] = row
    out = []
    for qid, runs in grouped.items():
        preds = []
        for run in runs:
            if run["error"] or run["invalid"]:
                preds.append(None)
            else:
                preds.append(run["predicted"])
        metrics = question_metrics(preds, runs[0]["ground_truth"])
        latencies = [r["latency_ms"] for r in runs if r["latency_ms"] is not None]
        speeds = [r["gen_tps"] for r in runs if r["gen_tps"] is not None]
        out.append(
            {
                "question_row_id": qid,
                "question_id": meta[qid]["question_id"],
                "dataset_name": meta[qid]["dataset_name"],
                "medical_specialty": meta[qid]["medical_specialty"],
                "task_category": meta[qid]["task_category"],
                "prompt": meta[qid]["prompt"],
                "ground_truth": meta[qid]["ground_truth"],
                "answer_options": meta[qid]["answer_options"],
                "runs": [dict(r) for r in runs],
                **metrics,
                "latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
                "gen_tps": (sum(speeds) / len(speeds)) if speeds else None,
            }
        )
    return out


def experiment_summary(conn, experiment_id: int) -> dict:
    rows = experiment_question_rows(conn, experiment_id)
    summary = aggregate(rows)
    summary["accuracy_ci"] = bootstrap_mean_ci([r["accuracy"] for r in rows])
    summary["consistency_ci"] = bootstrap_mean_ci(
        [r["majority_agreement"] for r in rows if r.get("majority_agreement") is not None]
    )
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    summary["latency"] = summarize(lat)
    summary["by_specialty"] = group_means(rows, "medical_specialty", "accuracy")
    summary["by_task"] = group_means(rows, "task_category", "accuracy")
    summary["consistency_by_specialty"] = group_means(rows, "medical_specialty", "majority_agreement")
    summary["consistency_by_task"] = group_means(rows, "task_category", "majority_agreement")
    exp = conn.execute("SELECT status, name, config FROM experiments WHERE id=?", (experiment_id,)).fetchone()
    summary["status"] = exp["status"] if exp else None
    summary["name"] = exp["name"] if exp else None
    summary["partial"] = summary["status"] != "completed"
    summary["config"] = json.loads(exp["config"]) if exp else {}
    n_inf = conn.execute("SELECT COUNT(*) c FROM inferences WHERE experiment_id=?", (experiment_id,)).fetchone()["c"]
    n_fail = conn.execute(
        "SELECT COUNT(*) c FROM inferences WHERE experiment_id=? AND error IS NOT NULL",
        (experiment_id,),
    ).fetchone()["c"]
    summary["n_inferences"] = n_inf
    summary["n_failed"] = n_fail
    return summary
