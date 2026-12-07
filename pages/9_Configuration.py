import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, require_login
from inference.catalog import active_experiment

st.set_page_config(page_title="Configuration", layout="wide")
require_login()
st.title("System configuration")
st.caption("Only the fields below are written. The dashboard does not run shell text typed into the page.")
path = ROOT / "configs" / "inference.json"
cfg = json.loads(path.read_text(encoding="utf-8"))
with st.form("config"):
    model_path = st.text_input("Model path, relative to the project", cfg["model_path"])
    quantization = st.selectbox("Quantization label", ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"], index=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"].index(cfg["quantization"]))
    gpu_layers = st.number_input("GPU layers", 0, 99, int(cfg["gpu_layers"]))
    context = st.selectbox("Context size", [512, 1024, 2048, 4096, 8192], index=[512, 1024, 2048, 4096, 8192].index(int(cfg["context_size"])))
    batch = st.selectbox("Batch size", [128, 256, 512, 1024], index=[128, 256, 512, 1024].index(int(cfg["batch_size"])))
    ubatch = st.selectbox("Micro-batch", [64, 128, 256, 512], index=[64, 128, 256, 512].index(int(cfg["ubatch_size"])))
    threads = st.number_input("CPU threads", 1, 6, int(cfg["threads"]))
    flash = st.checkbox("Flash attention", value=bool(cfg["flash_attention"]))
    cache_k = st.selectbox("KV cache K", ["f16", "q8_0", "q4_0"], index=["f16", "q8_0", "q4_0"].index(cfg["cache_type_k"]))
    cache_v = st.selectbox("KV cache V", ["f16", "q8_0", "q4_0"], index=["f16", "q8_0", "q4_0"].index(cfg["cache_type_v"]))
    save = st.form_submit_button("Save configuration")
if save:
    if active_experiment(db()):
        st.error("Configuration is locked while an experiment is queued or running.")
    elif model_path != cfg["model_path"] or quantization != cfg["quantization"]:
        st.error("Use the Models page to change the model or quantization.")
    elif ubatch > batch:
        st.error("Micro-batch cannot exceed batch size.")
    else:
        cfg.update(
            {
                "model_path": model_path,
                "quantization": quantization,
                "gpu_layers": int(gpu_layers),
                "context_size": int(context),
                "batch_size": int(batch),
                "ubatch_size": int(ubatch),
                "threads": int(threads),
                "flash_attention": bool(flash),
                "cache_type_k": cache_k,
                "cache_type_v": cache_v,
            }
        )
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (ROOT / "data" / "restart_required").write_text("inference configuration changed\n", encoding="utf-8")
        st.success("Saved. Restart the inference server before the new context, batch, or GPU settings are used.")

st.subheader("Safety limits")
st.json(json.loads((ROOT / "configs" / "safety.json").read_text()))
if st.button("Restart inference server"):
    script = ROOT / "scripts" / "restart_inference.sh"
    if active_experiment(db()):
        st.error("Cannot restart while an experiment is queued or running.")
    elif not script.exists():
        st.error("Restart script is not present.")
    else:
        subprocess.Popen([str(script)], cwd=str(ROOT))
        st.info("Restart requested. Check the Overview page for server status.")
