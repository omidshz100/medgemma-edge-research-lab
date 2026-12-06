"""Surface-form comparisons. These are not medical correctness."""

from __future__ import annotations

import math
from collections import Counter

from evaluation.normalize import tokens


def exact_match(a: str | None, b: str | None) -> bool:
    return (a or "").strip() == (b or "").strip()


def normalized_exact_match(a: str | None, b: str | None) -> bool:
    from evaluation.normalize import normalize_text

    return normalize_text(a) == normalize_text(b) and normalize_text(a) != ""


def token_f1(a: str | None, b: str | None) -> float | None:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return None
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(cb.values())
    recall = overlap / sum(ca.values())
    return 2 * precision * recall / (precision + recall)


def jaccard(a: str | None, b: str | None) -> float | None:
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta and not tb:
        return None
    union = ta | tb
    if not union:
        return None
    return len(ta & tb) / len(union)


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(a: str | None, b: str | None) -> float | None:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return None
    lcs = _lcs(ta, tb)
    precision = lcs / len(tb)
    recall = lcs / len(ta)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def tfidf_cosine(a: str | None, b: str | None) -> float | None:
    """Cosine of raw term frequencies. A two-document TF-IDF reduces to TF cosine."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return None
    ca, cb = Counter(ta), Counter(tb)
    vocab = set(ca) | set(cb)
    dot = sum(ca[t] * cb[t] for t in vocab)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return None
    return dot / (na * nb)


def terminology_overlap(a: str | None, b: str | None, terms: list[str]) -> float | None:
    if not terms:
        return None
    ta = set(tokens(a))
    tb = set(tokens(b))
    wanted = {t.lower() for t in terms}
    left = ta & wanted
    right = tb & wanted
    if not left and not right:
        return None
    union = left | right
    return len(left & right) / len(union) if union else None
