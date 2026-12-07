import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, read_json, require_login
from datasets.explore import (
    count_matching,
    experiment_config,
    fetch_page,
    find_by_correct_answer,
    matching_ids,
    overview,
    parse_options,
    playground_prompt,
    rows_for_ids,
)
from datasets.io import read_records
from datasets.medmcqa import load_validation
from storage.db import create_experiment, upsert_questions

st.set_page_config(page_title="Datasets", layout="wide")
require_login()
st.title("Medical Dataset Explorer")
st.caption("Browse stored questions. The correct answer is shown here for review and is not sent to MedGemma.")

conn = db()
names = [row["dataset_name"] for row in conn.execute("SELECT DISTINCT dataset_name FROM questions ORDER BY 1")]


def _open_found_question(question_id: str) -> None:
    st.session_state.explorer_query = question_id
    st.session_state.explorer_specialty = "(any)"
    st.session_state.explorer_task = "(any)"
    st.session_state.explorer_split = "(any)"
    st.session_state.explorer_index = 1


def _reset_filters() -> None:
    st.session_state.explorer_reset = st.session_state.get("explorer_reset", 0) + 1
    st.session_state.explorer_specialty = "(any)"
    st.session_state.explorer_task = "(any)"
    st.session_state.explorer_split = "(any)"
    st.session_state.explorer_query = ""
    st.session_state.explorer_index = 1


def _previous() -> None:
    st.session_state.explorer_index = max(1, int(st.session_state.get("explorer_index", 1)) - 1)


def _next() -> None:
    cap = int(st.session_state.get("explorer_matched") or 1)
    st.session_state.explorer_index = min(cap, int(st.session_state.get("explorer_index", 1)) + 1)


def _clicked_specialty(state) -> str | None:
    if not state:
        return None
    selection = state.get("selection") if isinstance(state, dict) else getattr(state, "selection", None)
    if not selection:
        return None
    payload = selection.get("specialty_pick") if hasattr(selection, "get") else None
    if not payload:
        return None
    if isinstance(payload, dict):
        values = payload.get("specialty")
        if isinstance(values, list) and values:
            return str(values[0])
        points = payload.get("points") or payload.get("point") or []
        if points and isinstance(points[0], dict) and points[0].get("specialty"):
            return str(points[0]["specialty"])
    return None


def _import_controls() -> None:
    with st.expander("Import a dataset"):
        parquet = ROOT / "datasets" / "medmcqa" / "validation.parquet"
        if st.button("Import MedMCQA validation split"):
            if not parquet.exists():
                st.error(f"Missing {parquet}")
            else:
                questions, registry = load_validation(parquet)
                st.success(upsert_questions(conn, questions, registry))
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


def _question_card(row: dict, number: int, total: int, source: str | None) -> None:
    options = parse_options(row["answer_options"])
    specialty = row["medical_specialty"] or "(blank)"
    with st.container(border=True):
        st.markdown(f"**Question {number} of {total}**")
        st.caption(f"{specialty} · {row['dataset_name']} · {row['dataset_split'] or '(blank)'}")
        if source:
            st.caption(f"Source: {source}")
        st.markdown(row["prompt"] or "")
        truth = (row["ground_truth"] or "").strip().upper()
        letters = [letter for letter in "ABCD" if letter in options] or list("ABCD")
        for letter in letters:
            text = options.get(letter)
            label = f"{letter}. {text if text else '(not in this record)'}"
            if letter == truth:
                st.success(label)
            else:
                st.write(label)
        st.caption("The green choice is the stored correct answer. It is not included in the model prompt.")
        with st.expander("Technical details"):
            st.write(
                {
                    "question_id": row["question_id"],
                    "row_id": row["id"],
                    "dataset_name": row["dataset_name"],
                    "dataset_split": row["dataset_split"],
                    "task_category": row["task_category"],
                    "language": row["language"],
                    "evaluation_method": row["evaluation_method"],
                    "reference_source": row["reference_source"],
                    "content_hash": row["content_hash"],
                }
            )
        selected = set(st.session_state.get("explorer_selected") or [])
        included = int(row["id"]) in selected
        a, b, c, d = st.columns(4)
        if a.button("Open in Playground", key=f"play-{row['id']}"):
            st.session_state["playground-prompt"] = playground_prompt(row)
            st.session_state["playground-reference"] = ""
            st.switch_page("pages/2_Playground.py")
        if b.button("Create experiment", key=f"one-{row['id']}"):
            st.session_state.explorer_selected = [int(row["id"])]
            st.session_state.explorer_show_experiment = True
            st.rerun()
        if c.button("Remove from selection" if included else "Add to selection", key=f"sel-{row['id']}"):
            if included:
                selected.remove(int(row["id"]))
            else:
                selected.add(int(row["id"]))
            st.session_state.explorer_selected = sorted(selected)
            st.rerun()
        with d.popover("Copy question"):
            st.caption("This text has the choices and does not mark the correct answer.")
            st.code(playground_prompt(row), language=None)


def _queue_experiment(filters: dict) -> None:
    ids = list(st.session_state.get("explorer_selected") or [])
    st.subheader("Experiment from selected questions")
    st.caption(f"{len(ids)} question(s) selected. Repetitions are asked again here before anything is queued.")
    if not ids:
        st.info("Add a question, or add the current specialty, before queuing an experiment.")
        return
    cfg = read_json("inference.json")
    seeds = read_json("seeds.json")["seeds"]
    name = st.text_input("Experiment name", "dataset-explorer")
    repetitions = st.number_input("Repeated runs", 1, len(seeds), min(10, len(seeds)), 1)
    temperature = st.selectbox("Temperature", [0.0, 0.3, 0.7, 1.0], index=2)
    template = st.selectbox("Prompt template", ["medmcqa_mcq_v1", "yes_no_maybe_v1", "free_text_v1"])
    st.caption("Queueing stores the question ids. The worker sends the question and choices, then scores the reply locally.")
    if st.button("Queue experiment"):
        chosen = rows_for_ids(conn, ids)
        if not chosen:
            st.error("None of the selected questions are still stored.")
            return
        config = experiment_config(chosen, filters, int(repetitions), float(temperature), seeds, cfg, template)
        exp_id = create_experiment(conn, name.strip() or "dataset-explorer", config)
        st.success(f"Queued experiment {exp_id} with {len(chosen)} questions and {int(repetitions)} repetitions. Open Experiments to watch it.")


if not names:
    st.info("No dataset has been imported.")
    _import_controls()
    st.stop()

dataset = st.selectbox("Dataset", names, key="explorer-dataset")
stats = overview(conn, dataset)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Dataset", stats["dataset_name"])
m2.metric("Stored questions", stats["total"])
m3.metric("Medical specialties", stats["specialty_count"])
m4.metric("Splits", ", ".join(stats["splits"]) or "none")
st.write({"question_types": stats["tasks"], "version": stats["version"], "license": stats["license"]})

st.subheader("Find a question by its correct answer")
st.caption("Type a drug name or another answer text. This searches the stored correct choice of every question. It does not create a question.")
answer_term = st.text_input("Correct answer contains", key="answer-lookup", placeholder="Froben")
if answer_term.strip():
    answer_total, answer_rows = find_by_correct_answer(conn, dataset, answer_term)
    st.write({"matching_correct_answers": answer_total})
    if answer_total == 0:
        st.info("No stored question has this text as its correct answer.")
    for item in answer_rows:
        options = parse_options(item["answer_options"])
        letter = (item["ground_truth"] or "").strip().upper()
        with st.container(border=True):
            st.caption(f"{item['medical_specialty'] or '(blank)'} · {item['question_id']}")
            st.markdown(item["prompt"] or "")
            st.success(f"{letter}. {options.get(letter, '')}")
            st.button(
                "Show in explorer",
                key=f"open-answer-{item['id']}",
                on_click=_open_found_question,
                args=(item["question_id"],),
            )
    if answer_total > len(answer_rows):
        st.caption(f"Showing {len(answer_rows)} of {answer_total} matches.")

if stats["by_specialty"]:
    st.subheader("Questions by medical specialty")
    st.caption("Click a bar to filter the explorer to that specialty.")
    frame = pd.DataFrame(stats["by_specialty"], columns=["specialty", "questions"])
    pick = alt.selection_point(name="specialty_pick", fields=["specialty"])
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("questions:Q", title="Questions"),
            y=alt.Y("specialty:N", sort="-x", title="Specialty"),
            tooltip=["specialty", "questions"],
        )
        .add_params(pick)
        .properties(height=max(180, 26 * len(frame)))
    )
    chart_state = st.altair_chart(chart, on_select="rerun", key=f"specialty-bars-{st.session_state.get('explorer_reset', 0)}")
    clicked = _clicked_specialty(chart_state)
    if clicked and clicked != st.session_state.get("explorer_specialty"):
        st.session_state.explorer_specialty = clicked
        st.session_state.explorer_index = 1
        st.rerun()

specialties = ["(any)"] + [name for name, _count in stats["by_specialty"]]
tasks = ["(any)"] + stats["tasks"]
splits = ["(any)"] + stats["splits"]
if st.session_state.get("explorer_specialty") not in specialties:
    st.session_state.explorer_specialty = "(any)"
if st.session_state.get("explorer_task") not in tasks:
    st.session_state.explorer_task = "(any)"
if st.session_state.get("explorer_split") not in splits:
    st.session_state.explorer_split = "(any)"
f1, f2, f3 = st.columns(3)
specialty = f1.selectbox("Medical specialty", specialties, key="explorer_specialty")
task = f2.selectbox("Task category", tasks, key="explorer_task")
split = f3.selectbox("Dataset split", splits, key="explorer_split")
query = st.text_input("Search questions, choices, and question ids", key="explorer_query")
st.caption("Search covers every stored question in this dataset, not a 200-row preview.")
st.button("Reset filters", on_click=_reset_filters)

filters = {"dataset": dataset, "specialty": specialty, "task": task, "split": split, "query": query}
matched = count_matching(conn, filters)
st.write({"matching_questions": matched, "stored_questions": stats["total"]})

if matched == 0:
    st.info("No questions match these filters.")
else:
    st.session_state.explorer_matched = matched
    if int(st.session_state.get("explorer_index", 1)) > matched:
        st.session_state.explorer_index = matched
    n1, n2, n3 = st.columns([1, 2, 1])
    n1.button("Previous", disabled=int(st.session_state.get("explorer_index", 1)) <= 1, on_click=_previous)
    number = n2.number_input("Question number", 1, matched, key="explorer_index")
    n3.button("Next", disabled=int(number) >= matched, on_click=_next)
    row = fetch_page(conn, filters, int(number) - 1, 1)
    if row:
        _question_card(row[0], int(number), matched, stats["source"])

spec_label = specialty if specialty != "(any)" else "the current filters"
if st.button(f"Add every question in {spec_label}"):
    st.session_state.explorer_selected = matching_ids(conn, filters)
    st.session_state.explorer_show_experiment = True
    st.rerun()
if st.button("Clear selection"):
    st.session_state.explorer_selected = []
    st.rerun()

_queue_experiment(filters)

with st.expander("Advanced table"):
    st.caption("Optional view of the first 200 rows that match the filters above. The explorer itself is not limited to these rows.")
    preview = fetch_page(conn, filters, 0, 200)
    table = []
    for item in preview:
        table.append(
            {
                "question_id": item["question_id"],
                "dataset_split": item["dataset_split"],
                "medical_specialty": item["medical_specialty"],
                "task_category": item["task_category"],
                "prompt": item["prompt"],
                "ground_truth": item["ground_truth"],
            }
        )
    st.dataframe(pd.DataFrame(table), width="stretch")
    st.markdown(
        """
- **question_id** — the id in the source dataset.
- **dataset_split** — the part of the dataset, such as validation.
- **medical_specialty** — the subject name. Blank in the source stays blank here.
- **task_category** — the kind of question, such as multiple-choice question answering.
- **prompt** — the question text. The choices are stored separately and are not the correct answer.
- **ground_truth** — the stored correct letter. It is not sent to MedGemma.
"""
    )

_import_controls()
