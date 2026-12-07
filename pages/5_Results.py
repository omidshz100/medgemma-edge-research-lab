import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.queries import experiment_question_rows, experiment_summary
from dashboard.common import db, experiment_filter, partial_banner, require_login
from evaluation.similarity import jaccard, rouge_l, token_f1
from experiments.worker import reevaluate

st.set_page_config(page_title="Results", layout="wide")
require_login()
st.title("Results and evaluation")
conn = db()
experiments = experiment_filter(conn)
if not experiments:
    st.info("No experiments yet.")
    st.stop()
label = st.selectbox("Experiment", [f"{row['id']}: {row['name']} ({row['status']})" for row in experiments])
exp_id = int(label.split(":", 1)[0])
chosen = next(row for row in experiments if row["id"] == exp_id)
st.caption(f"Evaluated model: {chosen['model_id'] or 'unknown'}. Quantization: {chosen['quantization'] or 'unknown'}.")
summary = experiment_summary(conn, exp_id)
partial_banner(summary["status"])
if st.button("Re-score stored responses"):
    n = reevaluate(conn, exp_id)
    st.success(f"Re-scored {n} stored responses without calling MedGemma.")
    st.rerun()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", "n/a" if summary.get("accuracy") is None else f"{summary['accuracy']:.3f}")
c2.metric("Consistency", "n/a" if summary.get("consistency") is None else f"{summary['consistency']:.3f}")
c3.metric("Majority-vote accuracy", "n/a" if summary.get("majority_vote_accuracy") is None else f"{summary['majority_vote_accuracy']:.3f}")
c4.metric("All-runs-correct", "n/a" if summary.get("all_runs_correct_rate") is None else f"{summary['all_runs_correct_rate']:.3f}")
st.write(
    {
        "questions": summary.get("n_questions"),
        "pairwise_agreement": summary.get("pairwise_agreement"),
        "invalid_rate": summary.get("invalid_rate"),
        "accuracy_ci": summary.get("accuracy_ci"),
        "stored_inferences": summary.get("n_inferences"),
        "failed_requests": summary.get("n_failed"),
    }
)
st.caption("Consistency is majority-answer agreement. It is not reliability. The confidence interval resamples questions, not individual runs.")

def chart(rows, title):
    st.subheader(title)
    if not rows:
        st.write("No rows.")
        return
    frame = pd.DataFrame(rows)
    st.dataframe(frame, use_container_width=True)
    if "mean" in frame and "group" in frame:
        st.bar_chart(frame.set_index("group")["mean"])

chart(summary["by_specialty"], "Accuracy by medical specialty")
chart(summary["by_task"], "Accuracy by task category")
chart(summary["consistency_by_specialty"], "Consistency by medical specialty")

questions = experiment_question_rows(conn, exp_id)
if questions:
    scatter = pd.DataFrame(
        {
            "accuracy": [q["accuracy"] for q in questions],
            "consistency": [q["majority_agreement"] for q in questions],
        }
    ).dropna()
    st.subheader("Accuracy versus consistency")
    if not scatter.empty:
        st.scatter_chart(scatter, x="accuracy", y="consistency")
    choice = st.selectbox("Inspect one question", [f"{q['question_id']}  acc={q['accuracy']}" for q in questions])
    selected = questions[[f"{q['question_id']}  acc={q['accuracy']}" for q in questions].index(choice)]
    st.write({"ground_truth": selected["ground_truth"], "accuracy": selected["accuracy"], "consistency": selected["majority_agreement"], "reliability": selected["reliability"]})
    st.markdown("**Question**")
    st.write(selected["prompt"])
    for run in selected["runs"]:
        st.markdown(f"Repetition {run['repetition']} seed {run['seed']} correct={run['correct']} invalid={run['invalid']}")
        st.write(run["raw_response"] or run["error"])
        if selected["ground_truth"] and run["raw_response"]:
            st.caption(
                {
                    "token_f1": token_f1(selected["ground_truth"], run["predicted"] or ""),
                    "rouge_l": rouge_l(selected["ground_truth"], run["raw_response"]),
                    "jaccard": jaccard(selected["ground_truth"], run["predicted"] or ""),
                    "latency_ms": run["latency_ms"],
                    "gen_tps": run["gen_tps"],
                    "min_ram_available_mb": run["min_ram_available_mb"],
                }
            )
    st.caption("Token overlap with a one-letter ground truth is not evidence of medical correctness. Correctness is the exact option match.")
