"""Import the official MedMCQA validation split.

Source file: Hugging Face openlifescienceai/medmcqa validation parquet.
License declared on that dataset card: apache-2.0.
The correct option is the dataset field `cop`. Explanations are stored in
metadata and are never placed in the model prompt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

LETTERS = "ABCD"


def _letter(cop, values_are_zero_based: bool) -> str | None:
    if cop is None:
        return None
    if isinstance(cop, str) and cop.strip().lower() in list("abcd"):
        return cop.strip().upper()
    try:
        index = int(cop)
    except (TypeError, ValueError):
        return None
    if not values_are_zero_based:
        index -= 1
    if index < 0 or index > 3:
        return None
    return LETTERS[index]


def _zero_based(values: list) -> bool:
    ints = []
    for value in values:
        if isinstance(value, str) and value.strip().lower() in list("abcd"):
            continue
        try:
            ints.append(int(value))
        except (TypeError, ValueError):
            continue
    if not ints:
        return True
    if set(ints) <= {0, 1, 2, 3}:
        return True
    if set(ints) <= {1, 2, 3, 4}:
        return False
    raise ValueError(f"cop values are neither 0-based nor 1-based: {sorted(set(ints))[:12]}")


def load_validation(path: Path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    columns = table.column_names
    required = ["id", "question", "opa", "opb", "opc", "opd", "cop"]
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"MedMCQA file is missing columns: {missing}")
    rows_raw = table.to_pydict()
    n = table.num_rows
    zero_based = _zero_based(rows_raw["cop"])
    questions = []
    for i in range(n):
        options = {
            "A": rows_raw["opa"][i] or "",
            "B": rows_raw["opb"][i] or "",
            "C": rows_raw["opc"][i] or "",
            "D": rows_raw["opd"][i] or "",
        }
        question = (rows_raw["question"][i] or "").strip()
        qid = str(rows_raw["id"][i])
        specialty = rows_raw.get("subject_name", [None] * n)[i]
        specialty = specialty.strip() if isinstance(specialty, str) and specialty.strip() else None
        topic = rows_raw.get("topic_name", [None] * n)[i]
        explanation = rows_raw.get("exp", [None] * n)[i]
        choice_type = rows_raw.get("choice_type", [None] * n)[i]
        truth = _letter(rows_raw["cop"][i], zero_based)
        digest = hashlib.sha256(f"medmcqa|{qid}|{question}".encode()).hexdigest()
        questions.append(
            {
                "question_id": qid,
                "dataset_name": "MedMCQA",
                "dataset_version": "hf-openlifescienceai-validation",
                "dataset_split": "validation",
                "medical_specialty": specialty,
                "task_category": "multiple-choice question answering",
                "difficulty_level": None,
                "language": "en",
                "prompt": question,
                "context": None,
                "answer_options": options,
                "ground_truth": truth,
                "reference_source": "MedMCQA validation field cop",
                "evaluation_method": "exact_match_option_letter",
                "metadata": {
                    "topic_name": topic,
                    "choice_type": choice_type,
                    "explanation": explanation,
                    "cop_raw": rows_raw["cop"][i],
                    "cop_index_base": 0 if zero_based else 1,
                },
                "content_hash": digest,
            }
        )
    registry = {
        "dataset_name": "MedMCQA",
        "version": "validation split, 4183 items in the Hugging Face card",
        "source": "https://huggingface.co/datasets/openlifescienceai/medmcqa",
        "license": "apache-2.0",
        "task_category": "multiple-choice question answering",
        "n_samples": len(questions),
        "notes": json.dumps(
            {
                "original_project": "https://medmcqa.github.io/",
                "language": "en, declared on the dataset card",
                "specialty_field": "subject_name is stored as medical_specialty. Rows with a blank subject stay null.",
                "task_category": "Taken from the dataset card task (multiple-choice question answering), not assigned per question.",
                "ground_truth": "Letter A-D mapped from cop. The card defines 0=a, 1=b, 2=c, 3=d. The importer also accepts 1-4 if that is what the file contains.",
                "contamination": "These are public exam-style questions and may overlap text seen during Gemma pretraining. Accuracy is not an uncontaminated estimate.",
                "not_imported": "The official test split is not used for scoring in this lab.",
            }
        ),
    }
    return questions, registry
