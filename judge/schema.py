"""Validate structured judge output. Incomplete output is rejected, not filled in."""

from __future__ import annotations

EQUIVALENCE = [
    "EQUIVALENT",
    "MOSTLY_EQUIVALENT",
    "PARTIAL",
    "DIFFERENT",
    "CONTRADICTORY",
    "UNVERIFIABLE",
]
VERDICTS = ["CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "UNVERIFIED", "INVALID"]
FACTUAL = ["supported", "mixed", "unsupported", "unknown"]
COMPLETENESS = ["complete", "partial", "missing", "unknown"]
AGREEMENT = ["agrees", "partial", "disagrees", "not_applicable", "unknown"]
REASONING = ["sound", "flawed", "absent", "unknown"]

PAIR_FIELDS = [
    "pair_id",
    "similarity",
    "equivalence",
    "contradiction",
    "clinically_significant_difference",
    "same_conclusion",
    "different_words_same_meaning",
    "different_facts",
    "different_numbers",
    "different_anatomy",
    "different_severity",
    "different_uncertainty",
    "omits_information",
    "explanation",
    "excerpt_a",
    "excerpt_b",
]
RESPONSE_FIELDS = [
    "response_id",
    "verdict",
    "factual_correctness",
    "completeness",
    "reference_agreement",
    "reasoning_quality",
    "unsupported_claims",
    "contradicts_reference",
    "potentially_harmful",
    "explanation",
    "evidence",
]


class InvalidJudgeOutput(ValueError):
    pass


def _object_schema(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": required,
    }


def _bool() -> dict:
    return {"type": "boolean"}


def _text() -> dict:
    return {"type": "string"}


def pair_response_schema(pair_ids: list[str]) -> dict:
    item = _object_schema(
        {
            "pair_id": {"type": "string", "enum": list(pair_ids)},
            "similarity": {"type": "integer", "minimum": 0, "maximum": 100},
            "equivalence": {"type": "string", "enum": EQUIVALENCE},
            "contradiction": _bool(),
            "clinically_significant_difference": _bool(),
            "same_conclusion": _bool(),
            "different_words_same_meaning": _bool(),
            "different_facts": _bool(),
            "different_numbers": _bool(),
            "different_anatomy": _bool(),
            "different_severity": _bool(),
            "different_uncertainty": _bool(),
            "omits_information": _bool(),
            "explanation": _text(),
            "excerpt_a": _text(),
            "excerpt_b": _text(),
        },
        PAIR_FIELDS,
    )
    return _object_schema({"pairs": {"type": "array", "items": item}}, ["pairs"])


def correctness_response_schema(response_ids: list[str]) -> dict:
    item = _object_schema(
        {
            "response_id": {"type": "string", "enum": list(response_ids)},
            "verdict": {"type": "string", "enum": VERDICTS},
            "factual_correctness": {"type": "string", "enum": FACTUAL},
            "completeness": {"type": "string", "enum": COMPLETENESS},
            "reference_agreement": {"type": "string", "enum": AGREEMENT},
            "reasoning_quality": {"type": "string", "enum": REASONING},
            "unsupported_claims": {"type": "array", "items": {"type": "string"}},
            "contradicts_reference": _bool(),
            "potentially_harmful": _bool(),
            "explanation": _text(),
            "evidence": _text(),
        },
        RESPONSE_FIELDS,
    )
    return _object_schema({"responses": {"type": "array", "items": item}}, ["responses"])


def _score(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise InvalidJudgeOutput("similarity must be an integer from 0 to 100")
    if value < 0 or value > 100:
        raise InvalidJudgeOutput("similarity must be an integer from 0 to 100")
    return value


def _text_value(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidJudgeOutput(f"{field} must be a non-empty string")
    return value.strip()


def _flag(value, field: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidJudgeOutput(f"{field} must be true or false")
    return value


def _choice(value, allowed: list[str], field: str) -> str:
    if value not in allowed:
        raise InvalidJudgeOutput(f"{field} is not an allowed value")
    return value


def _exact_ids(got: list[str], expected: list[str], label: str) -> None:
    if len(got) != len(expected) or sorted(got) != sorted(expected):
        raise InvalidJudgeOutput(f"{label} were not evaluated exactly once")


def validate_pair_batch(payload: dict, expected_ids: list[str]) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"pairs"}:
        raise InvalidJudgeOutput("pair payload must contain only pairs")
    rows = payload["pairs"]
    if not isinstance(rows, list):
        raise InvalidJudgeOutput("pairs must be a list")
    cleaned = []
    seen = []
    expected = set(expected_ids)
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(PAIR_FIELDS):
            raise InvalidJudgeOutput("a pair row has missing or extra fields")
        pair = row["pair_id"]
        if pair not in expected:
            raise InvalidJudgeOutput("a pair id was not requested")
        cleaned.append(
            {
                "pair_id": pair,
                "similarity": _score(row["similarity"]),
                "equivalence": _choice(row["equivalence"], EQUIVALENCE, "equivalence"),
                "contradiction": _flag(row["contradiction"], "contradiction"),
                "clinically_significant_difference": _flag(
                    row["clinically_significant_difference"], "clinically_significant_difference"
                ),
                "same_conclusion": _flag(row["same_conclusion"], "same_conclusion"),
                "different_words_same_meaning": _flag(
                    row["different_words_same_meaning"], "different_words_same_meaning"
                ),
                "different_facts": _flag(row["different_facts"], "different_facts"),
                "different_numbers": _flag(row["different_numbers"], "different_numbers"),
                "different_anatomy": _flag(row["different_anatomy"], "different_anatomy"),
                "different_severity": _flag(row["different_severity"], "different_severity"),
                "different_uncertainty": _flag(row["different_uncertainty"], "different_uncertainty"),
                "omits_information": _flag(row["omits_information"], "omits_information"),
                "explanation": _text_value(row["explanation"], "explanation"),
                "excerpt_a": _text_value(row["excerpt_a"], "excerpt_a"),
                "excerpt_b": _text_value(row["excerpt_b"], "excerpt_b"),
            }
        )
        seen.append(pair)
    _exact_ids(seen, expected_ids, "pairs")
    return cleaned


def validate_correctness_batch(payload: dict, expected_ids: list[str]) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"responses"}:
        raise InvalidJudgeOutput("correctness payload must contain only responses")
    rows = payload["responses"]
    if not isinstance(rows, list):
        raise InvalidJudgeOutput("responses must be a list")
    cleaned = []
    seen = []
    expected = set(expected_ids)
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(RESPONSE_FIELDS):
            raise InvalidJudgeOutput("a response row has missing or extra fields")
        response_id = str(row["response_id"])
        if response_id not in expected:
            raise InvalidJudgeOutput("a response id was not requested")
        claims = row["unsupported_claims"]
        if not isinstance(claims, list) or not all(isinstance(item, str) for item in claims):
            raise InvalidJudgeOutput("unsupported_claims must be a list of strings")
        cleaned.append(
            {
                "response_id": response_id,
                "verdict": _choice(row["verdict"], VERDICTS, "verdict"),
                "factual_correctness": _choice(row["factual_correctness"], FACTUAL, "factual_correctness"),
                "completeness": _choice(row["completeness"], COMPLETENESS, "completeness"),
                "reference_agreement": _choice(row["reference_agreement"], AGREEMENT, "reference_agreement"),
                "reasoning_quality": _choice(row["reasoning_quality"], REASONING, "reasoning_quality"),
                "unsupported_claims": claims,
                "contradicts_reference": _flag(row["contradicts_reference"], "contradicts_reference"),
                "potentially_harmful": _flag(row["potentially_harmful"], "potentially_harmful"),
                "explanation": _text_value(row["explanation"], "explanation"),
                "evidence": _text_value(row["evidence"], "evidence"),
            }
        )
        seen.append(response_id)
    _exact_ids(seen, expected_ids, "responses")
    return cleaned
