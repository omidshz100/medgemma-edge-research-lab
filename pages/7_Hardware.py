import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import read_json, require_login
from monitoring.hardware import snapshot

st.set_page_config(page_title="Hardware", layout="wide")
require_login()
st.title("Hardware monitoring")
cfg = read_json("inference.json")
st.write("Server configuration", {k: cfg[k] for k in ("model_path", "quantization", "gpu_layers", "context_size", "batch_size", "ubatch_size", "threads", "flash_attention", "cache_type_k", "cache_type_v", "host", "port")})


@st.fragment(run_every="2s")
def live():
    sample = snapshot()
    avail = sample.get("ram_available_mb")
    gpu_temp = sample.get("gpu_temp_c")
    if avail is not None and avail < 800:
        st.error(f"Available RAM is {avail:.0f} MB.")
    if gpu_temp is not None and gpu_temp >= 80:
        st.error(f"GPU temperature is {gpu_temp:.1f} C.")
    st.write(
        {
            "ram_used_mb": sample.get("ram_used_mb"),
            "ram_available_mb": avail,
            "ram_total_mb": sample.get("ram_total_mb"),
            "swap_used_mb": sample.get("swap_used_mb"),
            "gpu_util_percent": sample.get("gpu_util_percent"),
            "cpu_freq_mhz": sample.get("cpu_freq_mhz"),
            "cpu_temp_c": sample.get("cpu_temp_c"),
            "gpu_temp_c": gpu_temp,
            "power_vdd_in_mw": sample.get("power_vdd_in_mw"),
            "thermal_throttling": sample.get("thermal_throttling"),
            "thermal_throttling_note": sample.get("thermal_throttling_note"),
            "disk": sample.get("disk"),
        }
    )
    tegra = sample.get("tegrastats") or {}
    st.caption("GPU utilization and power come from tegrastats when that line is present. Fields left null were not reported.")
    if tegra.get("raw"):
        st.code(tegra["raw"])


live()
st.caption("This page refreshes every 2 seconds. Historical curves are the per-inference rows in Results, not a second database.")
