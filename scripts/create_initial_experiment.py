"""Queue the pre-registered 10x10 MedMCQA validation experiment.

Question selection is the first 10 validation ids in lexicographic order.
It does not depend on model output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.medmcqa import load_validation
from storage.db import connect, create_experiment, init_db, upsert_questions


def main() -> None:
    parquet = ROOT / "datasets" / "medmcqa" / "validation.parquet"
    questions, registry = load_validation(parquet)
    conn = connect()
    init_db(conn)
    upsert_questions(conn, questions, registry)
    chosen = conn.execute(
        """
        SELECT id, question_id FROM questions
        WHERE dataset_name='MedMCQA' AND dataset_split='validation'
        ORDER BY question_id
        LIMIT 10
        """
    ).fetchall()
    if len(chosen) != 10:
        sys.exit(f"expected 10 questions, found {len(chosen)}")
    seeds = json.loads((ROOT / "configs" / "seeds.json").read_text())["seeds"][:10]
    inference = json.loads((ROOT / "configs" / "inference.json").read_text())
    config = {
        "dataset_name": "MedMCQA",
        "dataset_split": "validation",
        "selection_rule": "official validation split sorted by question_id ascending, first 10, chosen before inference",
        "question_row_ids": [row["id"] for row in chosen],
        "question_ids": [row["question_id"] for row in chosen],
        "repetitions": 10,
        "temperature": 0.7,
        "seeds": seeds,
        "template": "medmcqa_mcq_v1",
        "context_size": inference["context_size"],
        "max_output_tokens": inference["max_output_tokens"],
        "top_p": inference["top_p"],
        "top_k": inference["top_k"],
        "repeat_penalty": inference["repeat_penalty"],
        "quantization": inference["quantization"],
        "model_path": inference["model_path"],
        "execution": "sequential",
    }
    exp_id = create_experiment(conn, "initial-medmcqa-10x10-t0.7", config)
    print(json.dumps({"experiment_id": exp_id, "question_ids": config["question_ids"], "seeds": seeds}, indent=2))


if __name__ == "__main__":
    main()
