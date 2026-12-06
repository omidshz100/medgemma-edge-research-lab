"""Question-level correctness and consistency.

Repeated runs of one question are not independent medical cases.
Accuracy and consistency are reported separately. A model can be perfectly
consistent and completely wrong.
"""

from __future__ import annotations

import math
from collections import Counter


def _majority(labels: list[str]) -> tuple[str | None, int]:
    if not labels:
        return None, 0
    counts = Counter(labels)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None, top[0][1]
    return top[0][0], top[0][1]


def pairwise_agreement(labels: list[str]) -> float | None:
    n = len(labels)
    if n < 2:
        return None
    pairs = n * (n - 1) / 2
    same = 0
    counts = Counter(labels)
    for count in counts.values():
        same += count * (count - 1) / 2
    return same / pairs


def answer_entropy(labels: list[str]) -> float | None:
    n = len(labels)
    if n == 0:
        return None
    total = 0.0
    for count in Counter(labels).values():
        p = count / n
        total -= p * math.log2(p)
    return total


def question_metrics(predictions: list[str | None], ground_truth: str | None) -> dict:
    """predictions may contain None for invalid parses. None is the label INVALID."""
    labels = ["INVALID" if p is None else p for p in predictions]
    n = len(labels)
    truth = ground_truth
    correct_flags = [p is not None and truth is not None and p == truth for p in predictions]
    n_correct = sum(correct_flags)
    n_invalid = sum(p is None for p in predictions)
    majority, majority_count = _majority(labels)
    return {
        "n": n,
        "n_correct": n_correct,
        "n_invalid": n_invalid,
        "n_incorrect": n - n_correct - n_invalid,
        "accuracy": (n_correct / n) if n else None,
        "invalid_rate": (n_invalid / n) if n else None,
        "incorrect_rate": ((n - n_correct - n_invalid) / n) if n else None,
        "majority_answer": majority,
        "majority_vote_correct": bool(majority is not None and truth is not None and majority == truth),
        "majority_agreement": (majority_count / n) if n and majority is not None else (None if n else None),
        "pairwise_agreement": pairwise_agreement(labels) if n else None,
        "all_runs_correct": bool(n) and n_correct == n,
        "unique_answer_count": len(set(labels)),
        "answer_entropy": answer_entropy(labels) if n else None,
        "reliability": reliability_class(n_correct, n_invalid, n, majority),
    }


def reliability_class(n_correct: int, n_invalid: int, n: int, majority: str | None) -> str:
    if n == 0:
        return "unevaluated"
    if n_invalid == n:
        return "invalid"
    if n_correct == n:
        return "consistently_correct"
    if n_correct == 0 and n_invalid == 0 and majority is not None:
        return "consistently_incorrect"
    return "inconsistent"


def aggregate(question_rows: list[dict]) -> dict:
    """Unweighted mean across questions. Each question counts once."""
    if not question_rows:
        return {"n_questions": 0}
    def mean(key):
        vals = [r[key] for r in question_rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None
    return {
        "n_questions": len(question_rows),
        "accuracy": mean("accuracy"),
        "consistency": mean("majority_agreement"),
        "pairwise_agreement": mean("pairwise_agreement"),
        "majority_vote_accuracy": sum(1 for r in question_rows if r.get("majority_vote_correct")) / len(question_rows),
        "all_runs_correct_rate": sum(1 for r in question_rows if r.get("all_runs_correct")) / len(question_rows),
        "invalid_rate": mean("invalid_rate"),
        "incorrect_rate": mean("incorrect_rate"),
    }
