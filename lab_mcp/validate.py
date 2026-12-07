"""Validate a submitted judgment and aggregate it with the existing pairwise metrics."""

from __future__ import annotations

from judge.pairs import pair_id, unordered_pairs
from judge.playground import answer_form, assemble_result
from judge.schema import VERDICTS, validate_pair_batch


class JudgmentRejected(ValueError):
    """The submission is incomplete or inconsistent. Nothing was stored."""


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JudgmentRejected(f"{field} must be a non-empty string")
    return value.strip()


def _responses(payload: list, expected_ids: list[str]) -> list[dict]:
    if not isinstance(payload, list):
        raise JudgmentRejected("responses must be a list")
    cleaned = []
    seen = []
    allowed = {"response_id", "verdict", "explanation", "evidence"}
    for row in payload:
        if not isinstance(row, dict) or set(row) != allowed:
            raise JudgmentRejected("each response evaluation must contain response_id, verdict, explanation, and evidence")
        response_id = row["response_id"]
        if response_id not in expected_ids:
            raise JudgmentRejected("a response id was not requested")
        verdict = row["verdict"]
        if verdict not in VERDICTS:
            raise JudgmentRejected("verdict is not an allowed value")
        cleaned.append(
            {
                "response_id": response_id,
                "verdict": verdict,
                "explanation": _text(row["explanation"], "explanation"),
                "evidence": _text(row["evidence"], "evidence"),
            }
        )
        seen.append(response_id)
    if len(seen) != len(expected_ids) or sorted(seen) != sorted(expected_ids):
        raise JudgmentRejected("responses were not evaluated exactly once")
    return cleaned


def validate_submission(stored: list[dict], reference: str, responses: list, pairs: list, summary: str) -> dict:
    """stored items have response_id, pair_token, and text. pair_token is the integer used in pair ids."""
    if len({item["response_id"] for item in stored}) != len(stored):
        raise JudgmentRejected("stored response ids are not unique")
    tokens = [int(item["pair_token"]) for item in stored]
    if len(set(tokens)) != len(tokens):
        raise JudgmentRejected("stored pair tokens are not unique")
    expected_pairs = [pair_id(low, high) for low, high in unordered_pairs(sorted(tokens))]
    expected_ids = [item["response_id"] for item in stored]
    cleaned_responses = _responses(responses, expected_ids)
    reference_text = (reference or "").strip()
    if not reference_text:
        for row in cleaned_responses:
            if row["verdict"] != "UNVERIFIED":
                raise JudgmentRejected("No reference was provided, so medical correctness must be UNVERIFIED.")
    try:
        cleaned_pairs = validate_pair_batch({"pairs": pairs}, expected_pairs)
    except Exception as exc:
        raise JudgmentRejected(str(exc)) from exc
    adapted = [{"seed": int(item["pair_token"]), "text": item["text"]} for item in stored]
    by_id = {item["response_id"]: item for item in stored}
    correctness = []
    for row in cleaned_responses:
        stored_row = by_id[row["response_id"]]
        correctness.append(
            {
                "answer_id": row["response_id"],
                "verdict": row["verdict"],
                "form": answer_form(stored_row["text"]),
                "explanation": row["explanation"],
                "evidence": row["evidence"],
            }
        )
    aggregated = assemble_result(adapted, cleaned_pairs, correctness)
    aggregated["summary"] = _text(summary, "summary")
    aggregated["response_ids"] = expected_ids
    if aggregated["contradictory"] and aggregated["agreement_rate"] is not None and aggregated["agreement_rate"] >= 1:
        aggregated["agreement_rate"] = None
    return aggregated
