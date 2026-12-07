"""Short local prompts that ask the model to produce a name. The name is not placed in the prompt."""

from __future__ import annotations


def brand_prompts(generic: str) -> list[str]:
    name = generic.strip()
    return [
        f"The active ingredient {name} is sold under which brand name? Reply with the brand name only.",
        f"What is the trade name of the NSAID {name}? One name only.",
        f"Complete with a brand name only: {name} is marketed as",
    ]


def contains_target(text: str, target: str) -> bool:
    needle = target.strip().casefold()
    if not needle:
        return False
    return needle in (text or "").casefold()
