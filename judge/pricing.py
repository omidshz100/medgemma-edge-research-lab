"""Planning prices. A missing price stays missing. It is not replaced with a guess."""

from __future__ import annotations


def lookup_price(model: str, table: dict, overrides: dict | None = None) -> dict | None:
    if not model:
        return None
    overrides = overrides or {}
    if model in overrides:
        rate = overrides[model]
        return {"input": float(rate["input"]), "output": float(rate["output"]), "source": "override"}
    prices = table.get("prices") or table
    for key in sorted(prices, key=len, reverse=True):
        if model == key or model.startswith(key + "-"):
            rate = prices[key]
            return {"input": float(rate["input"]), "output": float(rate["output"]), "source": "list"}
    return None


def cost_usd(input_tokens: int | None, output_tokens: int | None, rate: dict | None) -> float | None:
    if rate is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens / 1_000_000) * rate["input"] + (output_tokens / 1_000_000) * rate["output"]


def planning_tokens(text: str) -> int:
    """Rough input size for a cost preview. This is not the API's tokenizer."""
    return max(1, len(text) // 4)
