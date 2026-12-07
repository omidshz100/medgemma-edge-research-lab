import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, read_json, require_login
from inference.catalog import active_experiment, catalog, preflight, snapshot
from storage.db import create_experiment, set_status

st.set_page_config(page_title="Experiments", layout="wide")
require_login()
st.title("Experiment manager")
conn = db()
cfg = read_json("inference.json")
seeds = read_json("seeds.json")["seeds"]
datasets = [row["dataset_name"] for row in conn.execute("SELECT DISTINCT dataset_name FROM questions ORDER BY 1")]
if not datasets:
    st.info("Import a dataset before creating an experiment.")
    st.stop()

busy = active_experiment(conn)
if busy:
    st.warning(f"Experiment {busy['id']} is {busy['status']}. The loaded model stays locked until that experiment leaves the queue.")
model_entries = catalog()
model_labels = [f"{entry['display_name']} · {entry['quantization']}" for entry in model_entries]

with st.form("new-experiment"):
    name = st.text_input("Experiment name", "medgemma-run")
    model_label = st.selectbox("Model", model_labels)
    dataset = st.selectbox("Dataset", datasets)
    specialties = ["(any)"] + [
        row["medical_specialty"] or "(blank)"
        for row in conn.execute("SELECT DISTINCT medical_specialty FROM questions WHERE dataset_name=? ORDER BY 1", (dataset,))
    ]
    tasks = ["(any)"] + [
        row["task_category"] or "(blank)"
        for row in conn.execute("SELECT DISTINCT task_category FROM questions WHERE dataset_name=? ORDER BY 1", (dataset,))
    ]
    specialty = st.selectbox("Medical specialty", specialties)
    task = st.selectbox("Task category", tasks)
    n_questions = st.number_input("Number of questions", 1, 500, 10, 1)
    repetitions = st.selectbox("Repetitions", [1, 5, 10, 20, 50], index=2)
    custom_reps = st.number_input("Custom repetition count (used when greater than 0 and at most 50)", 0, 50, 0, 1)
    temperature = st.selectbox("Temperature", [0.0, 0.3, 0.7, 1.0], index=2)
    context = st.number_input("Context size recorded in the config", 512, 8192, int(cfg["context_size"]), 512)
    max_tokens = st.number_input("Maximum output tokens", 16, 2048, int(cfg["max_output_tokens"]), 16)
    top_p = st.number_input("Top-p", 0.0, 1.0, float(cfg["top_p"]), 0.05)
    top_k = st.number_input("Top-k", 0, 200, int(cfg["top_k"]), 1)
    template = st.selectbox("Prompt template", ["medmcqa_mcq_v1", "yes_no_maybe_v1", "free_text_v1"])
    submitted = st.form_submit_button("Queue experiment")

if submitted:
    reps = int(custom_reps) if int(custom_reps) > 0 else int(repetitions)
    sql = "SELECT id, question_id FROM questions WHERE dataset_name=?"
    args = [dataset]
    if specialty != "(any)":
        sql += " AND IFNULL(medical_specialty,'(blank)')=?"
        args.append(specialty)
    if task != "(any)":
        sql += " AND IFNULL(task_category,'(blank)')=?"
        args.append(task)
    sql += " ORDER BY question_id LIMIT ?"
    args.append(int(n_questions))
    chosen = conn.execute(sql, args).fetchall()
    if not chosen:
        st.error("The filter matched no questions.")
    elif reps > len(seeds):
        st.error(f"Repetitions cannot exceed the documented seed list ({len(seeds)}).")
    else:
        chosen_model = model_entries[model_labels.index(model_label)]
        model_gate = preflight(chosen_model)
        if not model_gate["already_running"]:
            st.error(" ".join(model_gate["reasons"]) or "Load the selected model on the Models page before queuing.")
            st.stop()
        if int(context) != int(cfg["context_size"]):
            st.error("The experiment context size must match the running server. Apply and restart the configuration first.")
            st.stop()
        config = {
            "dataset_name": dataset,
            "evaluated_model": snapshot(chosen_model, int(context)),
            "specialty_filter": specialty,
            "task_filter": task,
            "question_row_ids": [row["id"] for row in chosen],
            "question_ids": [row["question_id"] for row in chosen],
            "selection_rule": "matching questions ordered by question_id, then truncated to the requested count, before inference",
            "repetitions": reps,
            "temperature": float(temperature),
            "seeds": seeds[:reps],
            "template": template,
            "context_size": int(context),
            "max_output_tokens": int(max_tokens),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "quantization": chosen_model["quantization"],
            "model_path": f"models/{chosen_model['gguf_filename']}",
            "repeat_penalty": float(cfg.get("repeat_penalty", 1.0)),
        }
        exp_id = create_experiment(conn, name, config)
        st.success(f"Queued experiment {exp_id} with {len(chosen)} questions and {reps} repetitions.")

st.subheader("Queue")
rows = conn.execute("SELECT id, name, status, note, created_at FROM experiments ORDER BY id DESC LIMIT 30").fetchall()
for row in rows:
    done = conn.execute("SELECT COUNT(*) c FROM inferences WHERE experiment_id=?", (row["id"],)).fetchone()["c"]
    config = json.loads(conn.execute("SELECT config FROM experiments WHERE id=?", (row["id"],)).fetchone()["config"])
    total = len(config.get("question_row_ids", [])) * int(config.get("repetitions") or 1)
    identity = (config.get("evaluated_model") or {}).get("display_name") or "unknown"
    st.write(f"**{row['id']} {row['name']}** — {row['status']} — {done}/{total} — model {identity}")
    if total:
        st.progress(min(done / total, 1.0))
    lat = conn.execute(
        "SELECT AVG(latency_ms) m FROM inferences WHERE experiment_id=? AND latency_ms IS NOT NULL",
        (row["id"],),
    ).fetchone()["m"]
    if lat and total > done:
        st.caption(f"Estimated remaining time from measured latency: {(total - done) * lat / 1000:.0f} seconds")
    failed = conn.execute(
        "SELECT COUNT(*) c FROM inferences WHERE experiment_id=? AND error IS NOT NULL",
        (row["id"],),
    ).fetchone()["c"]
    st.caption(f"Failed stored requests: {failed}. Note: {row['note'] or 'none'}")
    b1, b2, b3 = st.columns(3)
    if b1.button("Pause", key=f"pause-{row['id']}"):
        set_status(conn, row["id"], "paused", "paused from the dashboard")
        st.rerun()
    if b2.button("Resume", key=f"resume-{row['id']}"):
        set_status(conn, row["id"], "queued", "resumed from the dashboard")
        st.rerun()
    if b3.button("Stop", key=f"stop-{row['id']}"):
        set_status(conn, row["id"], "interrupted", "stopped from the dashboard")
        st.rerun()

live = ROOT / "data" / "live_inference.json"
if live.exists():
    st.subheader("Live response")
    st.caption("Partial text from the worker. It is not a final result until the inference row is stored.")
    st.json(json.loads(live.read_text()))
