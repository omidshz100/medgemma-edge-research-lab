import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, require_login
from inference.catalog import catalog, disk_free_bytes, loaded_entry, memory_bytes, preflight, server_alive
from inference.control import download_model, load_model, stop_server
from monitoring.hardware import fast_snapshot

st.set_page_config(page_title="Models", layout="wide")
require_login()
st.title("Models")
st.caption("One MedGemma model is loaded at a time. Historical rows keep the identity stored with them.")
conn = db()
loaded = loaded_entry()
memory = memory_bytes()
hardware = fast_snapshot()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Inference server", "running" if server_alive() else "stopped")
c2.metric("Loaded model", loaded["display_name"] if loaded else "none")
c3.metric("RAM available", f"{memory['available'] / 1024 / 1024:.0f} MB")
c4.metric("Disk free", f"{disk_free_bytes() / 1024 / 1024 / 1024:.1f} GB")
st.write(
    {
        "ram_used_mb": None if hardware.get("ram_used_mb") is None else round(hardware["ram_used_mb"]),
        "gpu_temp_c": hardware.get("gpu_temp_c"),
        "power_mw": hardware.get("power_vdd_in_mw"),
        "shared_memory_total_mb": round(memory["total"] / 1024 / 1024),
    }
)
st.caption("GPU memory is the same shared pool as RAM on this Jetson. Power is shown when the sensor reading is present.")

for entry in catalog():
    check = preflight(entry)
    st.subheader(entry["display_name"])
    st.write(
        {
            "model_id": entry["model_id"],
            "quantization": entry["quantization"],
            "file": entry["gguf_filename"],
            "size_bytes": entry["expected_bytes"],
            "architecture": entry["architecture"],
            "installed": check["installed"],
            "loaded": check["already_running"],
            "load_allowed": check["allowed"],
        }
    )
    if check["reasons"]:
        st.error(" ".join(check["reasons"]))
    else:
        st.success("This model can be loaded on the current hardware." if not check["already_running"] else "This model is loaded.")
    download, load, unload = st.columns(3)
    if download.button("Download", key=f"download-{entry['key']}", disabled=check["installed"] or bool(check["reasons"])):
        st.write(download_model(entry["key"]))
    if load.button("Load", key=f"load-{entry['key']}", disabled=not check["installed"] or not check["allowed"] or check["already_running"]):
        st.write(load_model(conn, entry["key"]))
        st.rerun()
    if unload.button("Unload", key=f"unload-{entry['key']}", disabled=not check["already_running"]):
        st.write(stop_server(conn))
        st.rerun()
