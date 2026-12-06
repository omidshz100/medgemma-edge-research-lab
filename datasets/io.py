"""Import and export the unified question schema. JSON, JSONL, and CSV."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

FIELDS = [
    "question_id",
    "dataset_name",
    "dataset_version",
    "dataset_split",
    "medical_specialty",
    "task_category",
    "difficulty_level",
    "language",
    "prompt",
    "context",
    "answer_options",
    "ground_truth",
    "reference_source",
    "evaluation_method",
    "metadata",
]


def content_hash(row: dict) -> str:
    payload = f"{row.get('dataset_name')}|{row.get('question_id')}|{row.get('prompt')}"
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_row(raw: dict) -> dict:
    row = {key: raw.get(key) for key in FIELDS}
    if not row.get("question_id") or not row.get("prompt") or not row.get("dataset_name"):
        raise ValueError("question_id, dataset_name, and prompt are required")
    options = row.get("answer_options")
    if isinstance(options, str) and options:
        row["answer_options"] = json.loads(options)
    metadata = row.get("metadata")
    if isinstance(metadata, str) and metadata:
        row["metadata"] = json.loads(metadata)
    row["evaluation_method"] = row.get("evaluation_method") or "human_review"
    row["content_hash"] = raw.get("content_hash") or content_hash(row)
    return row


def read_records(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(normalize_row(json.loads(line)))
        return rows
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("questions", [])
        return [normalize_row(item) for item in data]
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [normalize_row(dict(row)) for row in csv.DictReader(handle)]
    raise ValueError(f"unsupported dataset file: {path.suffix}")


def find_duplicate_hashes(rows: list[dict]) -> list[str]:
    seen = {}
    dups = []
    for row in rows:
        digest = row["content_hash"]
        if digest in seen:
            dups.append(digest)
        seen[digest] = row["question_id"]
    return dups


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else FIELDS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            for key in ("answer_options", "metadata", "hardware"):
                if isinstance(flat.get(key), (dict, list)):
                    flat[key] = json.dumps(flat[key], ensure_ascii=False)
            writer.writerow(flat)
