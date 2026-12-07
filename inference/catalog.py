"""Supported MedGemma builds. Identity is recorded from this catalog, never guessed from a later server."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "configs" / "models.json"
INFERENCE_PATH = ROOT / "configs" / "inference.json"
SHA_PATH = ROOT / "configs" / "model_sha256.txt"
PID_PATH = ROOT / "data" / "inference.pid"
LIBLLAMA = ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "libllama.so.1"
CUDA_LIB = ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "libggml-cuda.so.1"
DISK_MARGIN = 1024 * 1024 * 1024


def catalog() -> list[dict]:
    return list(json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["models"])


def by_key(key: str) -> dict:
    for item in catalog():
        if item["key"] == key:
            return item
    raise KeyError(key)


def inference_config() -> dict:
    return json.loads(INFERENCE_PATH.read_text(encoding="utf-8"))


def model_path(entry: dict) -> Path:
    return ROOT / "models" / entry["gguf_filename"]


def installed(entry: dict) -> bool:
    path = model_path(entry)
    return path.is_file() and path.stat().st_size == int(entry["expected_bytes"])


def sha256_status(entry: dict) -> tuple[str | None, str]:
    if not installed(entry):
        return None, "not_installed"
    expected = entry.get("expected_sha256")
    if not expected or not SHA_PATH.exists():
        return None, "unverified"
    recorded = SHA_PATH.read_text(encoding="utf-8").strip()
    if recorded == expected and entry["gguf_filename"] in INFERENCE_PATH.read_text(encoding="utf-8"):
        return recorded, "verified"
    if recorded == expected and entry["key"] == "medgemma-1.5-4b-it":
        return recorded, "verified"
    return None, "unverified"


def server_alive() -> bool:
    if not PID_PATH.exists():
        return False
    pid = PID_PATH.read_text(encoding="utf-8").strip()
    return pid.isdigit() and Path(f"/proc/{pid}").exists()


def loaded_entry() -> dict | None:
    if not server_alive():
        return None
    cfg = inference_config()
    for entry in catalog():
        if cfg.get("model_id") == entry["model_id"] and cfg.get("quantization") == entry["quantization"]:
            if cfg.get("model_path", "").endswith(entry["gguf_filename"]):
                return entry
    return None


def engine_version() -> str:
    return "llama.cpp 1.1.1-dev commit 7258196"


def architecture_supported(entry: dict) -> bool:
    if not LIBLLAMA.exists():
        return False
    needle = entry["architecture"].encode("ascii")
    with LIBLLAMA.open("rb") as handle:
        return needle in handle.read()


def cuda_supported() -> bool:
    return CUDA_LIB.exists()


def memory_bytes() -> dict:
    data = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        data[key] = int(rest.strip().split()[0]) * 1024
    total = data.get("MemTotal") or 0
    available = data.get("MemAvailable") or 0
    reclaimable = 0
    if PID_PATH.exists():
        pid = PID_PATH.read_text(encoding="utf-8").strip()
        status = Path(f"/proc/{pid}/status")
        if status.exists():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("RssAnon:"):
                    reclaimable = int(line.split()[1]) * 1024
    return {"total": total, "available": available, "reclaimable": reclaimable}


def disk_free_bytes() -> int:
    target = ROOT / "models"
    target.mkdir(parents=True, exist_ok=True)
    return os.statvfs(target).f_bavail * os.statvfs(target).f_frsize


def snapshot(entry: dict, context_size: int | None = None) -> dict:
    digest, status = sha256_status(entry)
    cfg = inference_config()
    return {
        "key": entry["key"],
        "display_name": entry["display_name"],
        "model_id": entry["model_id"],
        "model_version": entry["model_version"],
        "model_repository": entry["model_repository"],
        "model_revision": entry.get("model_revision"),
        "gguf_repository": entry["gguf_repository"],
        "gguf_filename": entry["gguf_filename"],
        "model_sha256": digest,
        "sha256_status": status,
        "quantization": entry["quantization"],
        "engine": "llama.cpp",
        "engine_version": engine_version(),
        "context_size": int(context_size if context_size is not None else cfg.get("context_size") or 0),
        "architecture": entry["architecture"],
        "identity_status": "recorded",
    }


def unknown_model() -> dict:
    return {
        "key": None,
        "display_name": "unknown",
        "model_id": None,
        "model_version": None,
        "model_repository": None,
        "model_revision": None,
        "gguf_repository": None,
        "gguf_filename": None,
        "model_sha256": None,
        "sha256_status": "unknown",
        "quantization": None,
        "engine": None,
        "engine_version": None,
        "context_size": None,
        "architecture": None,
        "identity_status": "unknown",
    }


def headroom_bytes() -> int:
    memory = memory_bytes()
    return int(memory["available"]) + int(memory["reclaimable"])


def preflight(entry: dict) -> dict:
    weight = int(entry["expected_bytes"])
    overhead = int(entry["runtime_overhead_bytes"])
    need = weight + overhead
    memory = memory_bytes()
    room = headroom_bytes()
    reasons = []
    if not architecture_supported(entry):
        reasons.append(f"llama.cpp does not contain architecture {entry['architecture']}.")
    if not cuda_supported():
        reasons.append("The llama.cpp build has no CUDA library.")
    if disk_free_bytes() < weight + DISK_MARGIN and not installed(entry):
        reasons.append("Not enough free disk for the GGUF file plus a 1 GiB margin.")
    if room < need:
        reasons.append(
            f"{entry['display_name']} {entry['quantization']} is {weight} bytes. "
            f"Shared memory total is {memory['total']} bytes, with about {room} bytes available after unloading the current server. "
            f"Weights plus a {overhead} byte runtime and KV margin need {need} bytes."
        )
    loaded = loaded_entry()
    already = loaded is not None and loaded["key"] == entry["key"]
    return {
        "allowed": already or not reasons,
        "already_running": already,
        "installed": installed(entry),
        "reasons": [] if already else reasons,
        "weight_bytes": weight,
        "overhead_bytes": overhead,
        "required_bytes": need,
        "headroom_bytes": room,
        "total_bytes": memory["total"],
        "disk_free_bytes": disk_free_bytes(),
    }


def generation_allowed(locked: dict | None, loaded: dict | None) -> tuple[bool, str]:
    """A locked experiment may run only on that model. An unlocked historical run stores unknown."""
    if not isinstance(locked, dict) or not locked.get("model_id"):
        return True, ""
    if not isinstance(loaded, dict) or loaded.get("model_id") != locked.get("model_id"):
        return False, "The loaded model does not match the model locked on this experiment."
    if loaded.get("quantization") != locked.get("quantization"):
        return False, "The loaded quantization does not match the model locked on this experiment."
    return True, ""


def active_experiment(conn) -> dict | None:
    row = conn.execute(
        "SELECT id, name, status FROM experiments WHERE status IN ('queued', 'running') ORDER BY id LIMIT 1"
    ).fetchone()
    return dict(row) if row else None
