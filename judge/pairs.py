"""Unordered response pairs and the similarity matrix.

The diagonal is not a comparison and is excluded from every aggregate.
"""

from __future__ import annotations

import random

from evaluation.stats import summarize


def unordered_pairs(ids: list[int]) -> list[tuple[int, int]]:
    ordered = sorted(int(i) for i in ids)
    pairs = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            pairs.append((left, right))
    return pairs


def pair_id(low: int, high: int) -> str:
    return f"{low}-{high}"


def parse_pair_id(value: str) -> tuple[int, int]:
    left, right = value.split("-", 1)
    low, high = int(left), int(right)
    if low >= high:
        raise ValueError(f"pair id {value} is not an unordered pair")
    return low, high


def chunked(items: list, size: int) -> list[list]:
    step = max(1, int(size))
    return [items[index : index + step] for index in range(0, len(items), step)]


def choose_subset(pairs: list[tuple[int, int]], count: int, seed: int, salt: str) -> list[tuple[int, int]]:
    if count <= 0 or not pairs:
        return []
    rng = random.Random(f"{seed}:{salt}")
    chosen = list(pairs)
    rng.shuffle(chosen)
    return chosen[: min(count, len(chosen))]


def shown_first(low: int, high: int, seed: int, salt: str) -> int:
    rng = random.Random(f"{seed}:{salt}:{low}:{high}")
    return high if rng.random() < 0.5 else low


def presentation(low: int, high: int, seed: int, question_row_id: int, pass_kind: str) -> int:
    """Primary order is seeded. A reversed pass swaps that order. Repeats keep the primary order."""
    primary = shown_first(low, high, seed, f"primary:{question_row_id}")
    if pass_kind == "reversed":
        return high if primary == low else low
    return primary


def validation_side(case_id: str, seed: int, pass_kind: str) -> str:
    rng = random.Random(f"{seed}:validation:{case_id}")
    primary = "b" if rng.random() < 0.5 else "a"
    if pass_kind == "reversed":
        return "b" if primary == "a" else "a"
    return primary


def repeat_count(n: int, fraction: float) -> int:
    if n <= 0 or fraction <= 0:
        return 0
    return int(round(n * float(fraction)))


def similarity_matrix(ids: list[int], scores: dict[tuple[int, int], int]) -> list[list[int | None]]:
    index = {inference_id: position for position, inference_id in enumerate(ids)}
    matrix: list[list[int | None]] = [[None for _ in ids] for _ in ids]
    for (low, high), score in scores.items():
        if low not in index or high not in index:
            continue
        matrix[index[low]][index[high]] = score
        matrix[index[high]][index[low]] = score
    return matrix


def off_diagonal_stats(scores: list[float], equivalences: list[str], contradictions: list[bool]) -> dict:
    stats = summarize(scores)
    n = len(scores)
    if n == 0:
        return {
            **stats,
            "minimum": None,
            "semantic_consistency": None,
            "contradiction_rate": None,
        }
    consistent = 0
    contradicted = 0
    for equivalence, contradiction in zip(equivalences, contradictions):
        if contradiction:
            contradicted += 1
        if equivalence in {"EQUIVALENT", "MOSTLY_EQUIVALENT"} and not contradiction:
            consistent += 1
    return {
        **stats,
        "minimum": min(scores),
        "semantic_consistency": consistent / n,
        "contradiction_rate": contradicted / n,
    }
