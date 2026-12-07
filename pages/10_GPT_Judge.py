"""GPT judge dashboard. MedGemma answers are read from storage and are not rewritten."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.judge_metrics import question_judge_rows, response_detail, run_overview
from dashboard.common import db, require_login
from judge.export import export_run
from judge.metrics import classification_counts, equivalence_groups
from judge.plan import freeze_config, validation_jobs
from judge.pricing import lookup_price
from judge.prompts import RUBRIC
from judge.runner import preview, run_progress
from judge.settings import (
    delete_api_key,
    key_is_stored,
    load_prices,
    load_settings,
    save_api_key,
    save_settings,
)
from judge.store import (
    active_run,
    completed_pilot,
    create_run,
    create_validation_run,
    judged_question_ids,
    set_run_status,
    spent_usd,
    usage_summary,
)
from judge.worker import start_worker, worker_alive
from judge.plan import estimate_jobs

st.set_page_config(page_title="GPT Judge", layout="wide")
require_login()
st.title("GPT Judge")
st.caption("GPT scores stored MedGemma responses. It does not replace MedGemma, and it is not a medical authority.")

conn = db()
settings = load_settings()
prices = load_prices()
MODEL_CACHE = ROOT / "data" / "openai_models.json"


def cached_models() -> list[str]:
    if not MODEL_CACHE.exists():
        return []
    try:
        return list(json.loads(MODEL_CACHE.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        return []


def stored_questions(experiment_id: int):
    return conn.execute(
        """
        SELECT q.id, q.question_id, COUNT(i.id) AS n
        FROM questions q
        JOIN inferences i ON i.question_row_id = q.id
        WHERE i.experiment_id=? AND i.error IS NULL AND i.raw_response IS NOT NULL AND i.raw_response != ''
        GROUP BY q.id
        ORDER BY q.id
        """,
        (experiment_id,),
    ).fetchall()


@st.fragment(run_every="2s")
def live_progress():
    run_id = st.session_state.get("judge_progress_run")
    validation = st.session_state.get("judge_progress_validation", False)
    if not run_id:
        return
    row = conn.execute(
        "SELECT * FROM judge_validation_runs WHERE id=?" if validation else "SELECT * FROM judge_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    if row is None:
        return
    counts = run_progress(conn, row, validation=validation)
    total = counts["total"] or 1
    st.progress(min(counts["finished"] / total, 1.0))
    st.write(
        {
            "status": row["status"],
            "finished_calls": counts["finished"],
            "planned_calls": counts["total"],
            "worker": "up" if worker_alive() else "down",
            "note": row["note"],
        }
    )


tab_config, tab_run, tab_detail, tab_charts, tab_valid, tab_usage = st.tabs(
    ["Configuration", "Evaluate", "Comparison", "Charts", "Judge validation", "API usage"]
)

with tab_config:
    st.subheader("API key")
    st.caption("The key is stored only in configs/openai.key on this Jetson, mode 600. It is not shown again and it is not written to Git.")
    if key_is_stored():
        st.success("API key is saved. The box below stays empty because the saved key is hidden.")
    else:
        st.warning("No API key is saved yet.")
    entered = st.text_input(
        "Replace saved API key" if key_is_stored() else "OpenAI API key",
        type="password",
        key="gpt-key-entry",
        placeholder="Leave blank to keep the saved key" if key_is_stored() else "",
    )
    key_cols = st.columns(3)
    if key_cols[0].button("Save API key"):
        try:
            save_api_key(entered)
            st.success("Key saved.")
        except ValueError as exc:
            st.error(str(exc))
    if key_cols[1].button("Remove API key"):
        delete_api_key()
        st.success("Key removed.")
    if key_cols[2].button("Test connection"):
        from judge.client import JudgeAPIError, OpenAIJudge

        try:
            names = OpenAIJudge().list_models()
            MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
            MODEL_CACHE.write_text(json.dumps(names), encoding="utf-8")
            st.success(f"Connection succeeded. {len(names)} chat models were listed.")
        except JudgeAPIError as exc:
            st.error(str(exc))

    st.subheader("Model and evaluation settings")
    models = cached_models()
    options = [""] + models
    if settings.get("model") and settings["model"] not in options:
        options.append(settings["model"])
    model = st.selectbox("GPT model", options, index=options.index(settings.get("model") or ""))
    enabled = st.checkbox("Enable GPT evaluation", value=bool(settings.get("enabled")))
    c1, c2, c3 = st.columns(3)
    temperature = c1.number_input("Temperature", 0.0, 2.0, float(settings["temperature"]), 0.1)
    max_output = c2.number_input("Maximum output tokens", 256, 16000, int(settings["max_output_tokens"]), 128)
    max_spend = c3.number_input("Maximum spend in USD", 0.0, 1000.0, float(settings["max_spend_usd"]), 0.5)
    c4, c5, c6 = st.columns(3)
    pair_batch = c4.number_input("Pair batch size", 1, 15, int(settings["pair_batch_size"]), 1)
    correct_batch = c5.number_input("Correctness batch size", 1, 15, int(settings["correctness_batch_size"]), 1)
    bias_pairs = c6.number_input("Reversed pairs per question", 0, 45, int(settings["position_bias_pairs"]), 1)
    repeat_fraction = st.slider("Judge repeat fraction", 0.0, 1.0, float(settings["judge_repeat_fraction"]), 0.05)
    rate = lookup_price(model, prices, settings.get("price_overrides"))
    st.caption(prices.get("note") or "")
    if rate:
        st.write({"model": model, "usd_per_million_input": rate["input"], "usd_per_million_output": rate["output"], "price_source": rate["source"]})
    else:
        st.warning("This model has no stored price. Enter one before starting an evaluation. The lab will not invent a price.")
    override_in = st.number_input("Override input USD per 1M tokens (0 keeps the current price)", 0.0, 1000.0, 0.0, 0.01)
    override_out = st.number_input("Override output USD per 1M tokens (0 keeps the current price)", 0.0, 1000.0, 0.0, 0.01)
    if st.button("Save judge settings"):
        updated = dict(settings)
        updated.update(
            {
                "enabled": bool(enabled),
                "model": model,
                "temperature": float(temperature),
                "max_output_tokens": int(max_output),
                "max_spend_usd": float(max_spend),
                "pair_batch_size": int(pair_batch),
                "correctness_batch_size": int(correct_batch),
                "position_bias_pairs": int(bias_pairs),
                "judge_repeat_fraction": float(repeat_fraction),
            }
        )
        if override_in > 0 and override_out > 0 and model:
            updated["price_overrides"] = dict(updated.get("price_overrides") or {})
            updated["price_overrides"][model] = {"input": float(override_in), "output": float(override_out)}
        save_settings(updated)
        st.success("Settings saved. The API key was not written into this file.")
    with st.expander("Scoring rubric"):
        st.text(RUBRIC)
        st.caption("This rubric is a research instrument. A score is not a calibrated probability and it is not clinical acceptance.")

with tab_run:
    experiments = conn.execute("SELECT id, name, status FROM experiments ORDER BY id DESC").fetchall()
    if not experiments:
        st.info("No MedGemma experiment is stored yet.")
    else:
        label = st.selectbox("Experiment", [f"{row['id']}: {row['name']} ({row['status']})" for row in experiments])
        experiment_id = int(label.split(":", 1)[0])
        questions = stored_questions(experiment_id)
        if not questions:
            st.info("This experiment has no stored responses to judge.")
        else:
            pilot = completed_pilot(conn, experiment_id)
            already = judged_question_ids(conn, experiment_id)
            scope_options = ["One question"]
            if pilot:
                scope_options.append("Remaining questions")
            scope = st.radio("What to send", scope_options, horizontal=True)
            labels = {f"{row['id']}: {row['question_id']} ({row['n']} stored responses)": int(row["id"]) for row in questions}
            chosen = []
            if scope == "One question":
                picked = st.selectbox("Question", list(labels))
                chosen = [labels[picked]]
                st.caption("Start with one question. After that run completes, the remaining questions can be queued from here.")
            else:
                chosen = [int(row["id"]) for row in questions if int(row["id"]) not in already]
                st.write({"remaining_questions": len(chosen)})
            running = active_run(conn, experiment_id)
            if running is not None:
                st.session_state["judge_progress_run"] = int(running["id"])
                st.session_state["judge_progress_validation"] = False
                st.subheader(f"Judge run {running['id']} is {running['status']}")
                live_progress()
                b1, b2, b3 = st.columns(3)
                if b1.button("Pause"):
                    set_run_status(conn, running["id"], "paused", "Paused from the dashboard.")
                    st.rerun()
                if b2.button("Resume"):
                    set_run_status(conn, running["id"], "queued", "resumed")
                    start_worker()
                    st.rerun()
                if b3.button("Stop"):
                    set_run_status(conn, running["id"], "stopped", "Stopped from the dashboard. Stored judgments were kept.")
                    st.rerun()
            elif chosen:
                config = freeze_config(load_settings(), prices)
                summary = preview(conn, experiment_id, chosen, config, prices)
                st.subheader("Cost preview")
                st.write(
                    {
                        "calls": summary["calls"],
                        "primary_pairs": summary["primary_pairs"],
                        "primary_responses": summary["responses"],
                        "planning_input_tokens": summary["planning_input_tokens"],
                        "planning_output_tokens": summary["planning_output_tokens"],
                        "estimate_usd": summary["estimate_usd"],
                        "spent_usd": round(spent_usd(conn), 6),
                        "spend_limit_usd": config["max_spend_usd"],
                        "model": config.get("model") or None,
                    }
                )
                st.caption("The token preview uses a character estimate plus a planning allowance for output. The stored cost uses the token counts returned by the API. Missing token counts stay blank.")
                approve = st.checkbox(
                    "I approve sending these public benchmark questions and stored MedGemma responses to OpenAI. This send does not include patient records.",
                    key=f"approve-{experiment_id}-{scope}",
                )
                blocked = []
                if not config.get("enabled"):
                    blocked.append("GPT evaluation is disabled.")
                if not config.get("model"):
                    blocked.append("Choose a GPT model.")
                if not key_is_stored():
                    blocked.append("Save an API key.")
                if summary["estimate_usd"] is None:
                    blocked.append("This model has no price.")
                elif spent_usd(conn) + summary["estimate_usd"] > float(config["max_spend_usd"]):
                    blocked.append("The estimate exceeds the remaining spend limit.")
                if not approve:
                    blocked.append("Approval is required before any text is sent.")
                if not chosen:
                    blocked.append("No questions are left in this scope.")
                for item in blocked:
                    st.warning(item)
            else:
                st.info("No questions are left in this scope.")
            if chosen and running is None and st.button("Queue evaluation", disabled=bool(blocked) if chosen else True):
                    run_id = create_run(
                        conn,
                        experiment_id,
                        config["model"],
                        chosen,
                        config,
                        summary["estimate_usd"],
                        "Planning estimate from character counts and the stored token prices. Not an invoice.",
                        True,
                    )
                    st.session_state["judge_progress_run"] = run_id
                    st.session_state["judge_progress_validation"] = False
                    start_worker()
                    st.success(f"Queued judge run {run_id}.")
                    st.rerun()

with tab_detail:
    runs = conn.execute(
        "SELECT id, experiment_id, status, model FROM judge_runs ORDER BY id DESC LIMIT 30"
    ).fetchall()
    if not runs:
        st.info("No judge run has been stored.")
    else:
        run_label = st.selectbox("Judge run", [f"{row['id']}: experiment {row['experiment_id']} ({row['status']}, {row['model']})" for row in runs])
        run_id = int(run_label.split(":", 1)[0])
        details = question_judge_rows(conn, run_id)
        if not details:
            st.info("This run has no stored response scores yet.")
        else:
            qlabel = st.selectbox(
                "Question",
                [f"{row['question_row_id']}: {row['question_id']}" for row in details],
            )
            qid = int(qlabel.split(":", 1)[0])
            question = next(row for row in details if row["question_row_id"] == qid)
            source = conn.execute("SELECT prompt, ground_truth, answer_options, metadata FROM questions WHERE id=?", (qid,)).fetchone()
            st.subheader("Question and reference")
            st.write(source["prompt"])
            st.write({"reference_answer": source["ground_truth"], "answer_options": source["answer_options"]})
            meta = json.loads(source["metadata"] or "{}")
            if meta.get("explanation"):
                st.caption("Reference rationale stored with the dataset. It was not part of the MedGemma prompt.")
                st.write(meta["explanation"])
            view = response_detail(conn, run_id, qid)
            st.subheader("Stored MedGemma responses")
            st.caption("Ground-truth letter correctness stays the primary multiple-choice metric. The GPT verdict does not replace it.")
            for score in view["scores"]:
                st.markdown(f"**Repetition {score['repetition']}** — letter `{score['predicted']}` — deterministic correct `{score['correct']}` — GPT `{score['verdict']}`")
                st.write(score["raw_response"])
                st.write(
                    {
                        "factual_correctness": score["factual_correctness"],
                        "completeness": score["completeness"],
                        "reference_agreement": score["reference_agreement"],
                        "reasoning_quality": score["reasoning_quality"],
                        "contradicts_reference": bool(score["contradicts_reference"]),
                        "potentially_harmful": bool(score["potentially_harmful"]),
                        "explanation": score["explanation"],
                        "evidence": score["evidence"],
                    }
                )
            st.write({"letter_versus_gpt": view["letter_comparison"], "judge_repeat": view["judge_repeat"], "position_bias": view["position_bias"]})
            st.subheader("Semantic similarity matrix")
            st.caption("The diagonal is empty because a response is not compared with itself. Aggregates use only the off-diagonal pairs.")
            labels = [f"R{index + 1}" for index in range(len(question["response_ids"]))]
            if question["matrix"]:
                frame = pd.DataFrame(question["matrix"], index=labels, columns=labels)
                st.dataframe(frame, use_container_width=True)
            groups = equivalence_groups(question["response_ids"], view["pairs"])
            st.write({"equivalence_groups": groups})
            st.caption("A group contains responses judged equivalent and not contradictory. It is a display aid, not a reliability score.")
            if view["pairs"]:
                pair_labels = {
                    f"{row['inference_low_id']} vs {row['inference_high_id']} — {row['similarity']}": row
                    for row in view["pairs"]
                }
                picked_pair = st.selectbox("Pair", list(pair_labels))
                pair = pair_labels[picked_pair]
                left = next(row for row in view["scores"] if row["inference_id"] == pair["inference_low_id"])
                right = next(row for row in view["scores"] if row["inference_id"] == pair["inference_high_id"])
                col_a, col_b = st.columns(2)
                col_a.write(left["raw_response"])
                col_b.write(right["raw_response"])
                st.write(
                    {
                        "similarity": pair["similarity"],
                        "equivalence": pair["equivalence"],
                        "contradiction": bool(pair["contradiction"]),
                        "clinically_significant": bool(pair["clinically_significant"]),
                        "different_facts": bool(pair["different_facts"]),
                        "different_numbers": bool(pair["different_numbers"]),
                        "different_anatomy": bool(pair["different_anatomy"]),
                        "different_severity": bool(pair["different_severity"]),
                        "different_uncertainty": bool(pair["different_uncertainty"]),
                        "omits_information": bool(pair["omits_information"]),
                        "explanation": pair["explanation"],
                        "excerpt_low": pair["excerpt_low"],
                        "excerpt_high": pair["excerpt_high"],
                    }
                )
            if st.button("Export this judge run"):
                out = ROOT / "reports" / "generated"
                written = export_run(conn, run_id, out)
                st.success(f"Wrote {written['json']}")

with tab_charts:
    chart_runs = conn.execute("SELECT id, experiment_id, status FROM judge_runs ORDER BY id DESC LIMIT 30").fetchall()
    if not chart_runs:
        st.info("Charts appear after a judge run stores scores.")
    else:
        chart_label = st.selectbox("Chart run", [f"{row['id']}: experiment {row['experiment_id']} ({row['status']})" for row in chart_runs], key="chart-run")
        chart_id = int(chart_label.split(":", 1)[0])
        overview = run_overview(conn, chart_id)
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
        st.caption("Confidence intervals resample questions. Semantic similarity and ground-truth accuracy are separate. Neither one is a clinical reliability score.")
        if overview["rows"]:
            heat_question = st.selectbox(
                "Heatmap question",
                [f"{row['question_row_id']}: {row['question_id']}" for row in overview["rows"]],
                key="heat-question",
            )
            heat_id = int(heat_question.split(":", 1)[0])
            heat_row = next(row for row in overview["rows"] if row["question_row_id"] == heat_id)
            if heat_row["matrix"]:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(6, 5))
                values = [[-1 if cell is None else cell for cell in line] for line in heat_row["matrix"]]
                image = ax.imshow(values, vmin=0, vmax=100, cmap="viridis")
                ax.set_xticks(range(len(values)))
                ax.set_yticks(range(len(values)))
                ax.set_xticklabels([f"R{i + 1}" for i in range(len(values))])
                ax.set_yticklabels([f"R{i + 1}" for i in range(len(values))])
                ax.set_title("Semantic similarity")
                fig.colorbar(image, ax=ax)
                st.pyplot(fig)
                plt.close(fig)
            chart_frame = pd.DataFrame(overview["rows"])
            st.subheader("Ground-truth accuracy and semantic consistency")
            st.scatter_chart(chart_frame, x="semantic_consistency", y="ground_truth_accuracy")
            st.subheader("Contradiction rate by specialty")
            if overview["by_specialty_contradiction"]:
                st.bar_chart(pd.DataFrame(overview["by_specialty_contradiction"]).set_index("group")["mean"])
            st.subheader("Semantic similarity by task")
            if overview["by_task_similarity"]:
                st.bar_chart(pd.DataFrame(overview["by_task_similarity"]).set_index("group")["mean"])
            both = [
                row["question_id"]
                for row in overview["rows"]
                if row["ground_truth_accuracy"] == 1
                and (row["semantic_consistency"] or 0) >= 0.8
                and not row["contradiction_rate"]
            ]
            st.write({"high_ground_truth_and_high_semantic_consistency": both})
            st.caption("A question can be semantically consistent and still be wrong. This list is not clinical acceptance. Groups with fewer than 30 questions are not findings.")

with tab_valid:
    st.warning("These cases are authored reference pairs. They are not human-rater annotations and they are not patient records. Human agreement stays blank until human labels exist.")
    cases = conn.execute("SELECT * FROM judge_reference_cases ORDER BY case_id").fetchall()
    st.dataframe(pd.DataFrame([dict(row) for row in cases]), use_container_width=True)
    vconfig = freeze_config(load_settings(), prices)
    vjobs = validation_jobs(
        [row["case_id"] for row in cases],
        vconfig,
        {"primary": set(), "reversed": set(), "repeat": set()},
        include_followups=True,
    )
    vsummary = estimate_jobs(conn, vjobs, None, vconfig, prices)
    st.write({"calls": vsummary["calls"], "estimate_usd": vsummary["estimate_usd"]})
    vapprove = st.checkbox(
        "I approve sending these authored reference statements to OpenAI for judge validation.",
        key="approve-validation",
    )
    vblocked = not vconfig.get("enabled") or not vconfig.get("model") or not key_is_stored() or vsummary["estimate_usd"] is None or not vapprove
    if st.button("Queue judge validation", disabled=vblocked):
        validation_id = create_validation_run(
            conn,
            vconfig["model"],
            vconfig,
            vsummary["estimate_usd"],
            "Planning estimate for the authored reference cases.",
            True,
        )
        st.session_state["judge_progress_run"] = validation_id
        st.session_state["judge_progress_validation"] = True
        start_worker()
        st.success(f"Queued validation run {validation_id}.")
    vruns = conn.execute("SELECT id, status, model FROM judge_validation_runs ORDER BY id DESC LIMIT 10").fetchall()
    if vruns:
        vlabel = st.selectbox("Validation run", [f"{row['id']}: {row['status']} {row['model']}" for row in vruns])
        vid = int(vlabel.split(":", 1)[0])
        joined = conn.execute(
            """
            SELECT c.gold_relation, r.equivalence, r.contradiction, r.similarity, c.expected_similarity_min, c.expected_similarity_max
            FROM judge_validation_results r
            JOIN judge_reference_cases c ON c.case_id = r.case_id
            WHERE r.validation_run_id=? AND r.pass_kind='primary'
            """,
            (vid,),
        ).fetchall()
        metrics = classification_counts([dict(row) for row in joined])
        in_band = []
        for row in joined:
            if row["expected_similarity_min"] is None:
                continue
            in_band.append(row["expected_similarity_min"] <= row["similarity"] <= row["expected_similarity_max"])
        metrics["score_in_expected_band"] = (sum(in_band) / len(in_band)) if in_band else None
        st.write(metrics)
        if not joined:
            st.caption("No validation results are stored for this run, so no precision or agreement number is shown.")

with tab_usage:
    usage = usage_summary(conn)
    spent = spent_usd(conn)
    st.write(usage)
    st.write({"spent_usd": spent, "configured_limit_usd": settings.get("max_spend_usd"), "remaining_usd": float(settings.get("max_spend_usd") or 0) - spent})
    st.caption("Cost is estimated from returned token counts and the stored price table. Calls that did not return token counts do not contribute a fabricated cost.")
    calls = conn.execute(
        "SELECT id, run_id, validation_run_id, kind, status, model, input_tokens, output_tokens, estimated_cost_usd, latency_ms, error, created_at FROM judge_api_calls ORDER BY id DESC LIMIT 50"
    ).fetchall()
    if calls:
        st.dataframe(pd.DataFrame([dict(row) for row in calls]), use_container_width=True)
