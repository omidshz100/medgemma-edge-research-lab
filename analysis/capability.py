"""Research screening. Thresholds are not clinical acceptance criteria."""

from __future__ import annotations


def screen(groups: list[dict], thresholds: dict, accuracy_key: str = "mean") -> list[dict]:
    screened = []
    for group in groups:
        n = group.get("n") or 0
        accuracy = group.get(accuracy_key)
        consistency = group.get("consistency")
        all_runs = group.get("all_runs_correct_rate")
        invalid = group.get("invalid_rate")
        latency = group.get("latency_ms")
        reasons = []
        if n < thresholds["min_sample_size"]:
            reasons.append(f"sample size {n} is below {thresholds['min_sample_size']}")
        if accuracy is None or accuracy < thresholds["min_accuracy"]:
            reasons.append("accuracy is below the research threshold or missing")
        if consistency is None or consistency < thresholds["min_consistency"]:
            reasons.append("consistency is below the research threshold or missing")
        if all_runs is None or all_runs < thresholds["min_all_runs_correct"]:
            reasons.append("all-runs-correct rate is below the research threshold or missing")
        if invalid is not None and invalid > thresholds["max_invalid_rate"]:
            reasons.append("invalid rate is above the research threshold")
        if latency is not None and latency > thresholds["max_latency_ms"]:
            reasons.append("latency is above the research threshold")
        screened.append(
            {
                **group,
                "meets_research_screen": not reasons,
                "screen_notes": reasons,
                "criteria_label": thresholds.get("label"),
            }
        )
    return screened


def profile(question_metrics: list[dict]) -> dict:
    """Split observed behavior. High consistency is not treated as success."""
    buckets = {
        "consistently_correct": [],
        "consistently_incorrect": [],
        "inconsistent": [],
        "invalid": [],
        "unevaluated": [],
    }
    for row in question_metrics:
        buckets.setdefault(row.get("reliability") or "unevaluated", []).append(row)
    return {key: len(value) for key, value in buckets.items()}
