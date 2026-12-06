"""Judge metrics that stay separate from ground-truth accuracy.

No composite reliability score is calculated.
"""

from __future__ import annotations

EQUIVALENT_LABELS = {"EQUIVALENT", "MOSTLY_EQUIVALENT"}


def predicted_relation(equivalence: str, contradiction: bool) -> str:
    if contradiction or equivalence == "CONTRADICTORY":
        return "contradictory"
    if equivalence == "UNVERIFIABLE":
        return "unverifiable"
    if equivalence in EQUIVALENT_LABELS:
        return "equivalent"
    return "different"


def classification_counts(rows: list[dict]) -> dict:
    """rows need gold_relation, equivalence, and contradiction. Empty input stays empty."""
    labels = ["equivalent", "different", "contradictory", "unverifiable"]
    if not rows:
        return {
            "n": 0,
            "per_class": {},
            "false_acceptance_rate": None,
            "false_rejection_rate": None,
            "reference_case_agreement": None,
            "human_agreement": None,
            "human_agreement_note": "No human-rater labels are stored.",
        }
    per_class = {}
    correct = 0
    false_accept = 0
    not_equivalent = 0
    false_reject = 0
    equivalent = 0
    for row in rows:
        gold = row["gold_relation"]
        predicted = predicted_relation(row["equivalence"], bool(row["contradiction"]))
        if predicted == gold:
            correct += 1
        if gold != "equivalent":
            not_equivalent += 1
            if predicted == "equivalent":
                false_accept += 1
        if gold == "equivalent":
            equivalent += 1
            if predicted != "equivalent":
                false_reject += 1
    for label in labels:
        tp = sum(1 for row in rows if row["gold_relation"] == label and predicted_relation(row["equivalence"], bool(row["contradiction"])) == label)
        fp = sum(1 for row in rows if row["gold_relation"] != label and predicted_relation(row["equivalence"], bool(row["contradiction"])) == label)
        fn = sum(1 for row in rows if row["gold_relation"] == label and predicted_relation(row["equivalence"], bool(row["contradiction"])) != label)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return {
        "n": len(rows),
        "per_class": per_class,
        "false_acceptance_rate": false_accept / not_equivalent if not_equivalent else None,
        "false_rejection_rate": false_reject / equivalent if equivalent else None,
        "reference_case_agreement": correct / len(rows),
        "human_agreement": None,
        "human_agreement_note": "No human-rater labels are stored. Agreement above is with authored reference cases only.",
    }


def repeated_agreement(primary: dict, repeat: dict) -> dict:
    """primary and repeat map the same id to (equivalence, similarity)."""
    shared = sorted(set(primary) & set(repeat))
    if not shared:
        return {"n": 0, "same_equivalence_rate": None, "mean_absolute_score_difference": None}
    same = 0
    gaps = []
    for key in shared:
        if primary[key][0] == repeat[key][0]:
            same += 1
        gaps.append(abs(primary[key][1] - repeat[key][1]))
    return {
        "n": len(shared),
        "same_equivalence_rate": same / len(shared),
        "mean_absolute_score_difference": sum(gaps) / len(gaps),
    }


def equivalence_groups(ids: list[int], pairs: list[dict]) -> list[list[int]]:
    """Group responses that the primary pass called equivalent and not contradictory."""
    parent = {int(item): int(item) for item in ids}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for row in pairs:
        if row.get("pass_kind", "primary") != "primary":
            continue
        if row["equivalence"] in EQUIVALENT_LABELS and not row["contradiction"]:
            left = find(int(row["inference_low_id"]))
            right = find(int(row["inference_high_id"]))
            parent[left] = right
    groups: dict[int, list[int]] = {}
    for item in ids:
        groups.setdefault(find(int(item)), []).append(int(item))
    return list(groups.values())


def letter_verdict_table(rows: list[dict]) -> dict:
    """Count deterministic letter results beside GPT verdicts. Neither overwrites the other."""
    counts = {
        "letter_correct_judge_correct": 0,
        "letter_correct_judge_other": 0,
        "letter_incorrect_judge_correct": 0,
        "letter_incorrect_judge_other": 0,
        "unscored": 0,
    }
    for row in rows:
        letter = row.get("deterministic_correct")
        verdict = row.get("verdict")
        if letter is None or verdict is None:
            counts["unscored"] += 1
            continue
        letter_ok = bool(letter)
        judge_ok = verdict == "CORRECT"
        if letter_ok and judge_ok:
            counts["letter_correct_judge_correct"] += 1
        elif letter_ok:
            counts["letter_correct_judge_other"] += 1
        elif judge_ok:
            counts["letter_incorrect_judge_correct"] += 1
        else:
            counts["letter_incorrect_judge_other"] += 1
    return counts
