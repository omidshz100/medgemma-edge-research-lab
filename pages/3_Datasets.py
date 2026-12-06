import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, require_login
from datasets.io import read_records
from datasets.medmcqa import load_validation
from storage.db import upsert_questions

st.set_page_config(page_title="Datasets", layout="wide")
require_login()
st.title("Dataset manager")
conn = db()

parquet = ROOT / "datasets" / "medmcqa" / "validation.parquet"
if st.button("Import MedMCQA validation split"):
    if not parquet.exists():
        st.error(f"Missing {parquet}")
    else:
        questions, registry = load_validation(parquet)
        result = upsert_questions(conn, questions, registry)
        st.success(result)

upload = st.file_uploader("Import JSON, JSONL, or CSV in the unified schema", type=["json", "jsonl", "csv"])
if upload is not None:
    dest = ROOT / "datasets" / "uploads" / upload.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(upload.getvalue())
    try:
        rows = read_records(dest)
        registry = {
            "dataset_name": rows[0]["dataset_name"],
            "version": rows[0].get("dataset_version"),
            "source": f"uploaded file {upload.name}",
            "license": "not declared by the uploader",
            "task_category": rows[0].get("task_category"),
            "n_samples": len(rows),
            "notes": "Imported from a local file. License was not inferred.",
        }
        st.write(upsert_questions(conn, rows, registry))
    except (ValueError, KeyError) as exc:
        st.error(str(exc))

registries = conn.execute("SELECT * FROM dataset_registry").fetchall()
st.subheader("Imported datasets")
if registries:
    st.dataframe(pd.DataFrame([dict(row) for row in registries]), use_container_width=True)
else:
    st.info("No dataset has been imported.")

names = [row["dataset_name"] for row in conn.execute("SELECT DISTINCT dataset_name FROM questions ORDER BY 1")]
if not names:
    st.stop()
name = st.selectbox("Dataset", names)
specialties = ["(any)"] + [
    row["medical_specialty"] or "(blank)"
    for row in conn.execute(
        "SELECT DISTINCT medical_specialty FROM questions WHERE dataset_name=? ORDER BY 1",
        (name,),
    )
]
tasks = ["(any)"] + [
    row["task_category"] or "(blank)"
    for row in conn.execute(
        "SELECT DISTINCT task_category FROM questions WHERE dataset_name=? ORDER BY 1",
        (name,),
    )
]
splits = ["(any)"] + [
    row["dataset_split"] or "(blank)"
    for row in conn.execute(
        "SELECT DISTINCT dataset_split FROM questions WHERE dataset_name=? ORDER BY 1",
        (name,),
    )
]
c1, c2, c3 = st.columns(3)
spec = c1.selectbox("Medical specialty", specialties)
task = c2.selectbox("Task category", tasks)
split = c3.selectbox("Split", splits)
query = st.text_input("Search prompt text")
sql = "SELECT question_id, dataset_split, medical_specialty, task_category, prompt, ground_truth FROM questions WHERE dataset_name=?"
args = [name]
if spec != "(any)":
    sql += " AND IFNULL(medical_specialty,'(blank)')=?"
    args.append(spec)
if task != "(any)":
    sql += " AND IFNULL(task_category,'(blank)')=?"
    args.append(task)
if split != "(any)":
    sql += " AND IFNULL(dataset_split,'(blank)')=?"
    args.append(split)
if query.strip():
    sql += " AND prompt LIKE ?"
    args.append(f"%{query.strip()}%")
sql += " ORDER BY question_id LIMIT 200"
rows = conn.execute(sql, args).fetchall()
count = conn.execute(
    "SELECT COUNT(*) c FROM questions WHERE dataset_name=?",
    (name,),
).fetchone()["c"]
st.write({"stored_questions": count, "showing": len(rows)})
st.dataframe(pd.DataFrame([dict(row) for row in rows]), use_container_width=True)
st.caption("The preview is limited to 200 rows. Ground truth is stored separately and is not sent to the model.")
