"""Overview. Streamlit uses this file as the main page."""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.common import db, read_json, require_login
from monitoring.hardware import snapshot

st.set_page_config(page_title="MedGemma lab", layout="wide")
require_login()

st.title("Overview")
st.caption("Research prototype for local MedGemma evaluation. Not a clinically validated device.")
st.page_link("pages/1_How_to_use.py", label="How to use this app", icon=":material/menu_book:")
st.page_link("pages/10_GPT_Judge.py", label="GPT Judge", icon=":material/balance:")

cfg = read_json("inference.json")
conn = db()
hw = snapshot()
experiments = conn.execute("SELECT status, COUNT(*) c FROM experiments GROUP BY status").fetchall()
counts = {row["status"]: row["c"] for row in experiments}
n_datasets = conn.execute("SELECT COUNT(*) c FROM dataset_registry").fetchone()["c"]
n_inf = conn.execute("SELECT COUNT(*) c FROM inferences").fetchone()["c"]
server_pid = ROOT / "data" / "inference.pid"
worker_pid = ROOT / "data" / "worker.pid"


def alive(path: Path) -> bool:
    if not path.exists():
        return False
    pid = path.read_text().strip()
    return Path(f"/proc/{pid}").exists()


col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", "MedGemma 1.5 4B IT")
col2.metric("Quantization", cfg["quantization"])
col3.metric("Inference server", "up" if alive(server_pid) else "down")
col4.metric("Worker", "up" if alive(worker_pid) else "down")

ram = hw.get("ram_used_mb")
avail = hw.get("ram_available_mb")
gpu = hw.get("gpu_util_percent")
st.subheader("Jetson")
st.write(
    {
        "board": "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super",
        "ram_used_mb": None if ram is None else round(ram, 1),
        "ram_available_mb": None if avail is None else round(avail, 1),
        "ram_total_mb": None if hw.get("ram_total_mb") is None else round(hw["ram_total_mb"], 1),
        "gpu_util_percent": gpu,
        "cpu_temp_c": hw.get("cpu_temp_c"),
        "gpu_temp_c": hw.get("gpu_temp_c"),
        "swap_used_mb": None if hw.get("swap_used_mb") is None else round(hw["swap_used_mb"], 1),
    }
)
if avail is not None and avail < 800:
    st.error("Available RAM is under 800 MB.")
if hw.get("gpu_temp_c") and hw["gpu_temp_c"] >= 80:
    st.error("GPU temperature is at or above 80 C.")

st.subheader("Experiments")
st.write(
    {
        "running": counts.get("running", 0),
        "queued": counts.get("queued", 0),
        "paused": counts.get("paused", 0),
        "completed": counts.get("completed", 0),
        "interrupted": counts.get("interrupted", 0),
        "datasets": n_datasets,
        "stored_inferences": n_inf,
    }
)
sha_path = ROOT / "configs" / "model_sha256.txt"
commit_path = ROOT / "configs" / "llama_cpp_commit.txt"
st.subheader("Provenance")
st.write(
    {
        "official_model": cfg["model_id"],
        "gguf_repo": cfg["gguf_repo"],
        "model_sha256": sha_path.read_text().strip() if sha_path.exists() else "not recorded yet",
        "llama_cpp_commit": commit_path.read_text().strip() if commit_path.exists() else "not recorded yet",
        "context_size": cfg["context_size"],
        "gpu_layers": cfg["gpu_layers"],
    }
)
st.caption("Shared GPU memory is the same physical DRAM. nvidia-smi does not report a separate framebuffer total on this unified-memory board.")
