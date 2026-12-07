"""Local MCP settings. The access phrase is never returned to a tool."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "mcp.json"
SECRET_PATH = ROOT / "configs" / "mcp.secret"
INFERENCE_PATH = ROOT / "configs" / "inference.json"
PID_PATH = ROOT / "data" / "mcp.pid"


def load_config() -> dict:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    host = str(data.get("host") or "127.0.0.1")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The MCP server listens on 127.0.0.1 only. Use an HTTPS tunnel for ChatGPT.")
    data["host"] = "127.0.0.1"
    data["port"] = int(data.get("port") or 8765)
    data["public_base_url"] = str(data.get("public_base_url") or "").rstrip("/")
    return data


def issuer_url(config: dict | None = None) -> str:
    cfg = config or load_config()
    if cfg["public_base_url"]:
        return cfg["public_base_url"]
    return f"http://127.0.0.1:{cfg['port']}"


def study_profile() -> dict:
    data = json.loads(INFERENCE_PATH.read_text(encoding="utf-8"))
    return {
        "study_model_id": data.get("model_id"),
        "quantization": data.get("quantization"),
        "profile_note": "This is the lab's current MedGemma profile. A stored answer does not carry its own model id.",
    }


def read_secret() -> str:
    override = os.environ.get("LAB_MCP_SECRET")
    if override and override.strip():
        return override.strip()
    if not SECRET_PATH.exists():
        raise FileNotFoundError("configs/mcp.secret is missing. Start the MCP server once so the access phrase file is created.")
    phrase = SECRET_PATH.read_text(encoding="utf-8").strip()
    if not phrase:
        raise FileNotFoundError("configs/mcp.secret is empty.")
    return phrase
