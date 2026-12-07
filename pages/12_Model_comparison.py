import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.comparison import compare
from dashboard.common import db, require_login

st.set_page_config(page_title="Model comparison", layout="wide")
require_login()
st.title("Model comparison")
st.caption("Scores come from stored experiments. A missing model identity stays unknown. The judge model is separate from the evaluated model.")
conn = db()
rows = conn.execute("SELECT id, name, status, model_id, quantization FROM experiments ORDER BY id DESC").fetchall()
if len(rows) < 2:
    st.info("Two stored experiments are required.")
    st.stop()
labels = [
    f"{row['id']}: {row['name']} ({row['model_id'] or 'unknown'}, {row['quantization'] or 'unknown'})"
    for row in rows
]
left = st.selectbox("First experiment", labels, index=0)
right = st.selectbox("Second experiment", labels, index=1)
if left == right:
    st.info("Choose two different experiments.")
    st.stop()
report = compare(conn, int(left.split(":", 1)[0]), int(right.split(":", 1)[0]))
st.subheader(report["comparison"])
st.write(report["note"])
frame = pd.DataFrame([report["left"], report["right"]])
show = [
    "experiment_id",
    "name",
    "identity_status",
    "evaluated_model_id",
    "quantization",
    "medical_accuracy",
    "semantic_agreement",
    "contradiction_rate",
    "semantic_status",
    "incomplete_response_rate",
    "invalid_response_rate",
    "latency_ms",
    "tokens_per_second",
    "peak_ram_used_mb",
    "temperature",
    "gpu_temp_c",
    "gpu_temp_status",
    "power_mw",
    "power_status",
    "judge_model",
]
st.dataframe(frame[show], use_container_width=True)
for side in (report["left"], report["right"]):
    st.markdown(f"**Specialty accuracy · experiment {side['experiment_id']}**")
    if side["by_specialty"]:
        st.dataframe(pd.DataFrame(side["by_specialty"]), use_container_width=True)
    else:
        st.write("No specialty rows.")
