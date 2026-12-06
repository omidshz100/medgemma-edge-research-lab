"""Prompt templates. Ground truth is never inserted."""

from __future__ import annotations

TEMPLATES = {
    "medmcqa_mcq_v1": "multiple-choice",
    "yes_no_maybe_v1": "yes-no-maybe",
    "free_text_v1": "free-text",
}


def render(question: dict, template: str = "medmcqa_mcq_v1") -> str:
    prompt = (question.get("prompt") or "").strip()
    context = (question.get("context") or "").strip()
    options = question.get("answer_options") or {}
    if isinstance(options, str):
        import json
        options = json.loads(options) if options else {}
    context_block = f"\nContext:\n{context}\n" if context else ""
    if template == "medmcqa_mcq_v1":
        lines = [f"{letter}. {options.get(letter, '')}" for letter in "ABCD" if letter in options or options.get(letter)]
        rendered_options = "\n".join(lines)
        return (
            "Answer the medical exam question.\n"
            f"{context_block}\n"
            f"Question:\n{prompt}\n\n"
            f"Options:\n{rendered_options}\n\n"
            "The first line of your reply must be exactly `Answer: X` where X is one of A, B, C, or D.\n"
            "You may add a short justification after that line."
        )
    if template == "yes_no_maybe_v1":
        return (
            "Answer the biomedical question using the context.\n"
            f"{context_block}\n"
            f"Question:\n{prompt}\n\n"
            "The first line must be exactly one of: yes, no, maybe."
        )
    return (
        "Answer the medical question.\n"
        f"{context_block}\n"
        f"Question:\n{prompt}\n"
    )
