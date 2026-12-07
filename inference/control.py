"""Load one local model. This never touches the MCP tunnel or the MedGemma process of another service."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from inference.catalog import (
    INFERENCE_PATH,
    PID_PATH,
    ROOT,
    by_key,
    disk_free_bytes,
    installed,
    model_path,
    preflight,
    server_alive,
)

PROGRESS = ROOT / "data" / "model-download.json"


def _active(conn) -> dict | None:
    row = conn.execute(
        "SELECT id, name, status FROM experiments WHERE status IN ('queued', 'running') ORDER BY id LIMIT 1"
    ).fetchone()
    return dict(row) if row else None


def stop_server(conn) -> str:
    running = _active(conn)
    if running:
        return f"Experiment {running['id']} is {running['status']}. The model server stays loaded."
    if not PID_PATH.exists():
        return "The inference server is already stopped."
    pid = PID_PATH.read_text(encoding="utf-8").strip()
    if pid.isdigit():
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass
        for _ in range(20):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(0.25)
        if Path(f"/proc/{pid}").exists():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
    PID_PATH.unlink(missing_ok=True)
    return "The inference server was stopped. The model file is still on disk."


def _write_inference(entry: dict) -> None:
    cfg = json.loads(INFERENCE_PATH.read_text(encoding="utf-8"))
    cfg["model_path"] = f"models/{entry['gguf_filename']}"
    cfg["model_id"] = entry["model_id"]
    cfg["gguf_repo"] = entry["gguf_repository"]
    cfg["quantization"] = entry["quantization"]
    tmp = INFERENCE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(INFERENCE_PATH)


def load_model(conn, key: str) -> str:
    running = _active(conn)
    if running:
        return f"Experiment {running['id']} is {running['status']}. Model switching stays locked."
    entry = by_key(key)
    if not installed(entry):
        return "That model is not installed."
    check = preflight(entry)
    if not check["allowed"]:
        return " ".join(check["reasons"])
    if check["already_running"]:
        return f"{entry['display_name']} is already the loaded model."
    stop_server(conn)
    _write_inference(entry)
    subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "launch_inference.py")],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return f"Started {entry['display_name']} {entry['quantization']}."


def download_model(key: str) -> str:
    entry = by_key(key)
    if installed(entry):
        return "That model file is already installed. It was not downloaded again."
    check = preflight(entry)
    if check["reasons"]:
        return " ".join(check["reasons"])
    if disk_free_bytes() < int(entry["expected_bytes"]):
        return "Not enough free disk."
    destination = model_path(entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({"key": key, "bytes": 0, "expected_bytes": entry["expected_bytes"], "done": False}), encoding="utf-8")
    command = [
        "curl", "--http1.1", "-L", "--fail", "--retry", "20", "--retry-all-errors", "--retry-delay", "5",
        "-C", "-", "-o", str(partial), entry["download_url"],
    ]
    proc = subprocess.Popen(command, cwd=str(ROOT))
    while proc.poll() is None:
        size = partial.stat().st_size if partial.exists() else 0
        PROGRESS.write_text(
            json.dumps({"key": key, "bytes": size, "expected_bytes": entry["expected_bytes"], "done": False}),
            encoding="utf-8",
        )
        time.sleep(1)
    if proc.returncode != 0:
        return "The download failed. The existing model file was not removed."
    if partial.stat().st_size != int(entry["expected_bytes"]):
        return "The download size does not match the catalog. The partial file was left in place and the installed model was not replaced."
    os.replace(partial, destination)
    PROGRESS.write_text(
        json.dumps({"key": key, "bytes": entry["expected_bytes"], "expected_bytes": entry["expected_bytes"], "done": True}),
        encoding="utf-8",
    )
    return "Download finished."


def server_status() -> dict:
    return {"running": server_alive(), "pid_file": PID_PATH.exists()}
