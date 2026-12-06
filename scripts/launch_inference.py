"""Start llama-server from configs/inference.json. Binds to 127.0.0.1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def server_binary() -> Path:
    candidates = [
        ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "llama-server",
        ROOT / "third_party" / "llama.cpp" / "build" / "llama-server",
    ]
    for path in candidates:
        if path.exists():
            return path
    sys.exit("llama-server binary was not found. Build it with scripts/build_llama.sh.")


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "inference.json").read_text())
    binary = server_binary()
    help_text = subprocess.run([str(binary), "--help"], capture_output=True, text=True).stdout
    help_text += subprocess.run([str(binary), "--help"], capture_output=True, text=True).stderr
    model = ROOT / cfg["model_path"]
    if not model.exists():
        sys.exit(f"model file is missing: {model}")
    argv = [
        str(binary),
        "-m", str(model),
        "--host", cfg["host"],
        "--port", str(cfg["port"]),
        "-ngl", str(cfg["gpu_layers"]),
        "-c", str(cfg["context_size"]),
        "-b", str(cfg["batch_size"]),
        "-ub", str(cfg["ubatch_size"]),
        "-t", str(cfg["threads"]),
    ]
    if cfg.get("flash_attention") and ("--flash-attn" in help_text or "-fa" in help_text):
        argv.extend(["-fa", "on"])
    if cfg.get("cache_type_k") and "--cache-type-k" in help_text:
        argv.extend(["--cache-type-k", cfg["cache_type_k"], "--cache-type-v", cfg["cache_type_v"]])
    log = ROOT / "logs" / "inference.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("a", encoding="utf-8")
    handle.write("\nARGV " + " ".join(argv) + "\n")
    handle.flush()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
    pid_path = ROOT / "data" / "inference.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(proc.pid))
    print(proc.pid)


if __name__ == "__main__":
    main()
