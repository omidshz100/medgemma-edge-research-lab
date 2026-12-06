"""Local GPT-judge settings and the API key file.

The key is never written into experiment rows, reports, or logs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from storage.db import ROOT

KEY_PATH = ROOT / "configs" / "openai.key"
SETTINGS_PATH = ROOT / "configs" / "gpt_judge.json"
PRICES_PATH = ROOT / "configs" / "openai_prices.json"

DEFAULTS = {
    "enabled": False,
    "model": "",
    "temperature": 0.0,
    "max_output_tokens": 4096,
    "pair_batch_size": 5,
    "correctness_batch_size": 5,
    "judge_repeat_fraction": 0.0,
    "position_bias_pairs": 2,
    "validation_include_reversed": True,
    "validation_include_repeat": False,
    "max_spend_usd": 5.0,
    "prompt_version": "judge_prompt_v1",
    "rubric_version": "semantic_similarity_v1",
    "request_timeout_seconds": 120,
    "max_retries": 4,
    "seed": 20251206,
    "planning_output_tokens_per_response": 250,
    "planning_output_tokens_per_pair": 180,
    "price_overrides": {},
}


def load_settings() -> dict:
    data = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        data.update(stored)
    if not isinstance(data.get("price_overrides"), dict):
        data["price_overrides"] = {}
    return data


def save_settings(settings: dict) -> None:
    clean = dict(DEFAULTS)
    clean.update(settings)
    clean.pop("api_key", None)
    clean["price_overrides"] = {
        str(model): {"input": float(rate["input"]), "output": float(rate["output"])}
        for model, rate in (clean.get("price_overrides") or {}).items()
    }
    SETTINGS_PATH.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")


def load_prices() -> dict:
    if not PRICES_PATH.exists():
        return {"prices": {}, "note": "price file missing"}
    return json.loads(PRICES_PATH.read_text(encoding="utf-8"))


def key_is_stored() -> bool:
    return bool(load_api_key())


def load_api_key(path: Path | None = None) -> str | None:
    target = path or KEY_PATH
    if not target.exists():
        return None
    text = target.read_text(encoding="utf-8").strip()
    return text or None


def save_api_key(key: str, path: Path | None = None) -> None:
    target = path or KEY_PATH
    cleaned = key.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError("The API key must be one line with no spaces.")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".key.tmp")
    tmp.write_text(cleaned + "\n", encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(target)
    target.chmod(0o600)


def delete_api_key(path: Path | None = None) -> None:
    target = path or KEY_PATH
    if target.exists():
        target.unlink()


def redact(text: str | None, secret: str | None = None) -> str:
    value = text or ""
    value = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "[redacted-key]", value)
    if secret and secret in value:
        value = value.replace(secret, "[redacted-key]")
    return value
