import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.queries import experiment_summary
from dashboard.common import db, experiment_filter, partial_banner, require_login
from datasets.io import write_csv, write_jsonl

st.set_page_config(page_title="Reports", layout="wide")
require_login()
st.title("Research reports")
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
out = ROOT / "reports" / "generated"
out.mkdir(parents=True, exist_ok=True)

if st.button("Export this experiment"):
    raw_rows = [dict(row) for row in conn.execute("SELECT * FROM inferences WHERE experiment_id=?", (exp_id,))]
    write_jsonl(out / f"experiment_{exp_id}_raw.jsonl", raw_rows)
    (out / f"experiment_{exp_id}_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / f"experiment_{exp_id}_config.json").write_text(json.dumps(summary.get("config"), indent=2), encoding="utf-8")
    flat = []
    for key in ("by_specialty", "by_task", "consistency_by_specialty", "consistency_by_task"):
        for row in summary.get(key) or []:
            flat.append({"table": key, **row})
    write_csv(out / f"experiment_{exp_id}_aggregates.csv", flat)
    md = [
        f"# Experiment {exp_id}: {summary.get('name')}",
        "",
        f"Status: {summary.get('status')}. Partial: {summary.get('partial')}.",
        "",
        "This report contains only values computed from stored inferences.",
        "",
        f"- Questions: {summary.get('n_questions')}",
        f"- Accuracy: {summary.get('accuracy')}",
        f"- Consistency (majority agreement): {summary.get('consistency')}",
        f"- Pairwise agreement: {summary.get('pairwise_agreement')}",
        f"- Majority-vote accuracy: {summary.get('majority_vote_accuracy')}",
        f"- All-runs-correct rate: {summary.get('all_runs_correct_rate')}",
        f"- Invalid rate: {summary.get('invalid_rate')}",
        f"- Accuracy CI: {summary.get('accuracy_ci')}",
        "",
        "Repeated runs of one question were aggregated before the mean and the bootstrap.",
        "High consistency with low accuracy is a failure mode, not evidence of reliability.",
    ]
    (out / f"experiment_{exp_id}.md").write_text("\n".join(md), encoding="utf-8")
    html = "<html><body><pre>" + "\n".join(md).replace("<", "&lt;") + "</pre></body></html>"
    (out / f"experiment_{exp_id}.html").write_text(html, encoding="utf-8")
    if flat:
        frame = pd.DataFrame(flat)
        plot_path = out / f"experiment_{exp_id}_specialty.png"
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            spec = [row for row in flat if row["table"] == "by_specialty"]
            if spec:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar([row["group"] for row in spec], [row["mean"] for row in spec])
                ax.set_ylabel("Accuracy")
                ax.set_ylim(0, 1)
                fig.tight_layout()
                fig.savefig(plot_path)
                fig.savefig(out / f"experiment_{exp_id}_specialty.svg")
                plt.close(fig)
        except Exception as exc:  # chart export should not destroy the tables
            (out / f"experiment_{exp_id}_chart_error.txt").write_text(str(exc), encoding="utf-8")
    st.success(f"Wrote exports under {out}")
st.caption("JSONL raw rows, JSON summary, CSV aggregates, Markdown, HTML, and a specialty PNG/SVG when that table has rows.")
