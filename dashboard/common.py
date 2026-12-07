"""Shared dashboard helpers. No shell commands are built from user text."""

from __future__ import annotations

import hmac
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.db import connect, init_db  # noqa: E402


def require_login() -> None:
    secret_path = ROOT / "configs" / "dashboard.secret"
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if st.session_state.authenticated:
        return
    st.title("MedGemma Edge Research Lab")
    st.caption("Local research prototype. Not a medical device.")
    if not secret_path.exists():
        st.error("The dashboard password file is missing. Run scripts/start_platform.sh once to create it.")
        st.stop()
    with st.form("login"):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        expected = secret_path.read_text(encoding="utf-8").strip()
        if password and hmac.compare_digest(password, expected):
            st.session_state.authenticated = True
            st.rerun()
        st.error("The password does not match.")
    st.stop()


def db():
    conn = connect()
    init_db(conn)
    return conn


def read_json(name: str):
    path = ROOT / "configs" / name
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_filter(conn):
    import streamlit as st

    rows = conn.execute(
        "SELECT id, name, status, model_id, quantization FROM experiments ORDER BY id DESC"
    ).fetchall()
    models = ["all", "unknown"] + sorted({row["model_id"] for row in rows if row["model_id"]})
    quants = ["all", "unknown"] + sorted({row["quantization"] for row in rows if row["quantization"]})
    model = st.selectbox("Evaluated model", models)
    quant = st.selectbox("Quantization", quants)
    chosen = []
    for row in rows:
        model_name = row["model_id"] or "unknown"
        quant_name = row["quantization"] or "unknown"
        if model != "all" and model_name != model:
            continue
        if quant != "all" and quant_name != quant:
            continue
        chosen.append(row)
    return chosen


def partial_banner(status: str | None) -> None:
    if status is None:
        return
    if status == "completed":
        st.success("Final results. Every planned request in this experiment has a stored row.")
    else:
        st.warning(f"Partial results. Experiment status is `{status}`. Figures include only stored inferences.")
