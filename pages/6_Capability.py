import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.capability import profile, screen
from analysis.queries import experiment_question_rows, experiment_summary
from dashboard.common import db, experiment_filter, partial_banner, read_json, require_login
from evaluation.stats import group_means

st.set_page_config(page_title="Capability", layout="wide")
require_login()
st.title("Capability discovery")
st.warning("Screening thresholds are research filters. They are not a statement that a task is clinically safe.")
conn = db()
experiments = experiment_filter(conn)
if not experiments:
    st.stop()
label = st.selectbox("Experiment", [f"{row['id']}: {row['name']}" for row in experiments])
exp_id = int(label.split(":", 1)[0])
chosen = next(row for row in experiments if row["id"] == exp_id)
st.caption(f"Evaluated model: {chosen['model_id'] or 'unknown'}. Quantization: {chosen['quantization'] or 'unknown'}.")
summary = experiment_summary(conn, exp_id)
partial_banner(summary["status"])
thresholds = read_json("thresholds.json")
st.write("Current research thresholds", thresholds)
rows = experiment_question_rows(conn, exp_id)
st.write("Reliability counts", profile(rows))

def pack(groups, value_name):
    packed = []
    for group in groups:
        match = next((row for row in rows if (row.get("medical_specialty") or "unspecified") == group["group"] or (row.get("task_category") or "unspecified") == group["group"]), None)
        packed.append({**group, "consistency": None, "all_runs_correct_rate": None, "invalid_rate": None, "latency_ms": None, value_name: group["mean"]})
    return packed

specialty_accuracy = group_means(rows, "medical_specialty", "accuracy")
task_accuracy = group_means(rows, "task_category", "accuracy")
# Attach the other question-level means onto the same groups.
extra = {}
for row in rows:
    key = row.get("medical_specialty") or "unspecified"
    extra.setdefault(key, []).append(row)

def enrich(groups, key_name):
    enriched = []
    for group in groups:
        members = [row for row in rows if (row.get(key_name) or "unspecified") == group["group"]]
        def avg(name):
            vals = [m[name] for m in members if m.get(name) is not None]
            return sum(vals) / len(vals) if vals else None
        enriched.append(
            {
                **group,
                "consistency": avg("majority_agreement"),
                "all_runs_correct_rate": avg("all_runs_correct"),
                "invalid_rate": avg("invalid_rate"),
                "latency_ms": avg("latency_ms"),
            }
        )
    return enriched

spec_screen = screen(enrich(specialty_accuracy, "medical_specialty"), thresholds)
task_screen = screen(enrich(task_accuracy, "task_category"), thresholds)
st.subheader("Specialty ranking")
st.dataframe(pd.DataFrame(spec_screen), use_container_width=True)
st.subheader("Task ranking")
st.dataframe(pd.DataFrame(task_screen), use_container_width=True)
st.subheader("Observed versus hypothesis")
st.markdown(
    """
Observed results are the tables above, including sample size and the question-level confidence interval.
A category that fails the sample-size rule is not a finding about MedGemma's medical ability.
No category on this page is classified as clinically safe.
Potential healthcare applications would require a larger held-out evaluation, a prospective study, and regulatory review. This prototype does not perform that step.
"""
)
if spec_screen:
    heat = pd.DataFrame(spec_screen)[["group", "mean"]].set_index("group")
    st.bar_chart(heat)
    st.caption("With one task category the specialty chart is the capability view. A two-way heatmap appears when more than one task category has data.")

st.subheader("GPT semantic evaluation")
st.caption("These figures come from the GPT judge. Ground-truth accuracy above does not. A similar answer is not a correct answer. This is not a clinical reliability claim.")
judge_runs = conn.execute(
    "SELECT id, status, model FROM judge_runs WHERE experiment_id=? ORDER BY id DESC",
    (exp_id,),
).fetchall()
if not judge_runs:
    st.info("No GPT judge run is stored for this experiment. MedGemma can still be scored locally without an API key.")
else:
    from analysis.judge_metrics import run_overview

    judge_label = st.selectbox("Judge run", [f"{row['id']}: {row['status']} ({row['model']})" for row in judge_runs])
    judge_id = int(judge_label.split(":", 1)[0])
    overview = run_overview(conn, judge_id)
    st.write(
        {
            "questions": overview["n_questions"],
            "ground_truth_accuracy": overview["ground_truth_accuracy"],
            "mean_semantic_similarity": overview["mean_semantic_similarity"],
            "semantic_consistency": overview["semantic_consistency"],
            "contradiction_rate": overview["contradiction_rate"],
            "unverified_rate": overview["unverified_rate"],
        }
    )
    if overview["rows"]:
        st.dataframe(
            pd.DataFrame(overview["rows"])[
                [
                    "question_id",
                    "medical_specialty",
                    "task_category",
                    "n_responses",
                    "n_pairs",
                    "ground_truth_accuracy",
                    "mean_semantic_similarity",
                    "semantic_consistency",
                    "contradiction_rate",
                    "unverified_rate",
                    "all_runs_correct",
                    "flags",
                ]
            ],
            use_container_width=True,
        )
        st.caption("Intervals above resample questions. A specialty or task with fewer than 30 questions is not a finding.")
