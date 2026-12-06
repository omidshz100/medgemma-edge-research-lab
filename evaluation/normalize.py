"""Answer extraction. No second model is used."""

from __future__ import annotations

import re
import string

_YESNO = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)
_ANSWER_LETTER = re.compile(r"(?i)\banswer\s*[:\-]\s*([A-D])\b")
_LEADING_LETTER = re.compile(r"(?i)^\s*([A-D])(?:\b|[.)])")


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    lowered = text.lower().strip()
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip(string.punctuation + " ")


def tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def extract_option_letter(text: str | None) -> str | None:
    if not text:
        return None
    match = _ANSWER_LETTER.search(text)
    if match:
        return match.group(1).upper()
    match = _LEADING_LETTER.search(text.strip())
    if match:
        return match.group(1).upper()
    return None


def extract_yes_no_maybe(text: str | None) -> str | None:
    if not text:
        return None
    found = [m.group(1).lower() for m in _YESNO.finditer(text)]
    if not found:
        return None
    # The first explicit label is the prediction. Conflicting later labels
    # make the response invalid rather than silently choosing one.
    if any(item != found[0] for item in found):
        return None
    return found[0]


def extract_prediction(text: str | None, evaluation_method: str) -> str | None:
    if evaluation_method == "exact_match_option_letter":
        return extract_option_letter(text)
    if evaluation_method == "exact_match_yes_no_maybe":
        return extract_yes_no_maybe(text)
    if evaluation_method == "human_review":
        return None
    return normalize_text(text) or None
