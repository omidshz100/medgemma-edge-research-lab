import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, read_json, require_login
from evaluation.similarity import jaccard, rouge_l, tfidf_cosine, token_f1
from inference.client import InferenceError, LlamaClient
from judge.client import JudgeAPIError, OpenAIJudge, parse_json
from judge.playground import (
    SYSTEM,
    answer_id,
    claim_judge,
    list_tests,
    load_test,
    preview_tokens,
    release_judge,
    response_schema,
    save_test,
    store_judge,
    user_message,
    validate_playground,
)
from judge.pricing import cost_usd, lookup_price
from judge.schema import InvalidJudgeOutput
from judge.settings import key_is_stored, load_api_key, load_prices, load_settings
from judge.store import record_call, spent_usd

def _ms(value) -> str:
    if value is None:
        return "—"
    return str(round(float(value)))


def _count(value) -> str:
    if value is None:
        return "—"
    return str(int(value))


def _speed(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


st.set_page_config(page_title="Playground", layout="wide")
require_login()
st.title("Model playground")
st.info("Custom prompts are not a scored experiment. A reference answer typed here is not a dataset ground truth. Each finished run is saved on this Jetson.")

saved_rows = list_tests(db())
if saved_rows:
    saved_labels = []
    saved_ids = {}
    for row in saved_rows:
        mark = "judged" if row["judge_status"] == "ok" else "not judged"
        label = f"{row['id']}: {row['created_at']} · {mark} · {row['prompt'][:70].replace(chr(10), ' ')}"
        saved_labels.append(label)
        saved_ids[label] = row["id"]
    picked = st.selectbox("Saved tests", saved_labels, key="playground-saved-pick")
    if st.button("Open saved test"):
        loaded = load_test(db(), saved_ids[picked])
        if loaded:
            st.session_state.playground_apply = loaded
            st.session_state.playground_token = st.session_state.get("playground_token", 0) + 1
            st.session_state.playground_run = {
                "test_id": loaded["id"],
                "prompt": loaded["prompt"],
                "reference": loaded["reference"],
                "answers": loaded["answers"],
                "judge_status": loaded["judge_status"],
            }
            st.session_state.playground_judge = loaded["judge"]
            st.rerun()

if st.session_state.get("playground_apply"):
    applied = st.session_state.playground_apply
    st.session_state["playground-prompt"] = applied["prompt"]
    st.session_state["playground-reference"] = applied["reference"]
    st.session_state.playground_apply = None

cfg = read_json("inference.json")
seeds = read_json("seeds.json")["seeds"]
prompt = st.text_area("Prompt", height=180, key="playground-prompt")
st.caption("The question sent to MedGemma. This page does not score it.")
reference = st.text_area("Optional reference answer", height=80, key="playground-reference")
st.caption("A comparison text you type. It is used for word-overlap numbers and, if you judge, as the text GPT compares against. It is not a stored ground truth.")
c1, c2, c3, c4 = st.columns(4)
temperature = c1.number_input("Temperature", 0.0, 2.0, 0.7, 0.1)
c1.caption("0 stays with the most likely wording. 0.7, the usual value, lets answers differ. Higher values vary more.")
seed = c2.number_input("First seed", 0, 2_000_000_000, int(seeds[0]), 1)
c2.caption("The starting random seed. The next repetition uses the next number. The same seed and prompt tend to give the same answer.")
max_tokens = c3.number_input("Max output tokens", 16, 2048, int(cfg["max_output_tokens"]), 16)
c3.caption("The longest reply. The answer stops at this many tokens. 256 is the usual cap.")
repeats = c4.number_input("Repetitions", 1, 20, 1, 1)
c4.caption("How many answers to generate. Each one keeps the previous answer on screen and uses the next seed.")
top_p = st.slider("Top-p", 0.0, 1.0, float(cfg["top_p"]), 0.05)
st.caption("Keeps the most likely next words until their combined chance reaches this value. 0.95 is the usual setting. Lower is more cautious.")
top_k = st.number_input("Top-k", 0, 200, int(cfg["top_k"]), 1)
st.caption("Only this many of the most likely next words are considered. 64 is the usual setting. Lower makes the wording narrower.")

if st.button("Run locally", disabled=not prompt.strip()):
    client = LlamaClient(f"http://{cfg['host']}:{cfg['port']}", timeout=int(cfg["request_timeout_seconds"]))
    outputs = []
    total = int(repeats)
    progress = st.empty()
    for index in range(total):
        this_seed = int(seed) + index
        number = index + 1
        progress.markdown(f"**Generating {number} of {total}**")
        st.markdown(f"**{number} of {total} · seed {this_seed}**")
        box = st.empty()
        chunks = []

        def on_delta(text, box=box, chunks=chunks):
            chunks.append(text)
            box.markdown("".join(chunks))

        try:
            result = client.complete(
                prompt,
                temperature=float(temperature),
                seed=this_seed,
                max_tokens=int(max_tokens),
                top_p=float(top_p),
                top_k=int(top_k),
                repeat_penalty=float(cfg["repeat_penalty"]),
                on_delta=on_delta,
            )
        except InferenceError as exc:
            progress.markdown(f"**Stopped at {number} of {total}**")
            st.error(str(exc))
            break
        outputs.append(
            {
                "seed": this_seed,
                "text": result.get("text") or "",
                "latency_ms": result.get("latency_ms"),
                "ttft_ms": result.get("ttft_ms"),
                "output_tokens": result.get("output_tokens"),
                "tokens_per_second": result.get("gen_tps"),
            }
        )
        st.caption(
            f"Latency: {_ms(result.get('latency_ms'))} ms · "
            f"First token: {_ms(result.get('ttft_ms'))} ms · "
            f"Output tokens: {_count(result.get('output_tokens'))} · "
            f"Speed: {_speed(result.get('gen_tps'))} tokens/s"
        )
    if outputs:
        if len(outputs) == total:
            progress.markdown(f"**Finished {len(outputs)} of {total}**")
        test_id = save_test(db(), prompt, reference, outputs)
        st.session_state.playground_token = st.session_state.get("playground_token", 0) + 1
        st.session_state.playground_run = {
            "test_id": test_id,
            "prompt": prompt,
            "reference": reference,
            "answers": outputs,
            "judge_status": None,
        }
        st.session_state.playground_judge = None
        st.success(f"Saved as test {test_id}.")

run = st.session_state.get("playground_run")
if run and not run.get("test_id"):
    run["test_id"] = save_test(db(), run.get("prompt") or "", run.get("reference") or "", run["answers"])
    run["judge_status"] = None
if run:
    answers = run["answers"]
    if run.get("test_id"):
        st.caption(f"Saved test {run['test_id']}")
    st.subheader("Side by side" if len(answers) > 1 else "Answer")
    for start in range(0, len(answers), 5):
        group = answers[start : start + 5]
        cols = st.columns(len(group))
        for col, item in zip(cols, group):
            col.markdown(f"**seed {item['seed']}**")
            col.write(item["text"])
            col.caption(f"Latency: {_ms(item.get('latency_ms'))} ms")
            col.caption(f"First token: {_ms(item.get('ttft_ms'))} ms")
            col.caption(f"Output tokens: {_count(item.get('output_tokens'))}")
            col.caption(f"Speed: {_speed(item.get('tokens_per_second'))} tokens/s")
    typed_reference = (run.get("reference") or "").strip()
    if typed_reference:
        st.subheader("Similarity with the typed reference")
        st.caption("Text overlap is not medical correctness.")
        for item in run["answers"]:
            text = item["text"]
            st.write(
                {
                    "seed": item["seed"],
                    "normalized_exact": text.strip() == typed_reference,
                    "token_f1": token_f1(typed_reference, text),
                    "rouge_l": rouge_l(typed_reference, text),
                    "jaccard": jaccard(typed_reference, text),
                    "tfidf_cosine": tfidf_cosine(typed_reference, text),
                }
            )

    st.subheader("Judge with GPT")
    st.caption(
        "This step is separate from Run locally. It sends only the prompt and the answers you select. "
        "It does not change the MedGemma text."
    )
    labels = [f"seed {item['seed']}" for item in run["answers"]]
    chosen = st.multiselect(
        "Answers to judge",
        labels,
        default=labels,
        key=f"playground-judge-{st.session_state.get('playground_token', 0)}",
    )
    selected = [item for item in run["answers"] if f"seed {item['seed']}" in set(chosen)]
    settings = load_settings()
    model = settings.get("model") or ""
    prices = load_prices()
    rate = lookup_price(model, prices, settings.get("price_overrides"))
    if key_is_stored():
        st.success("API key is saved.")
    else:
        st.warning("No API key is saved yet. Add one on the GPT Judge page.")
    if key_is_stored() and not model:
        st.warning("Choose a GPT model on the GPT Judge page, then press Save judge settings.")
    elif key_is_stored() and rate is None:
        st.warning("This model has no stored price. Set a price on the GPT Judge page before judging.")
    elif key_is_stored():
        if not selected:
            estimate = 0.0
        else:
            incoming, outgoing = preview_tokens(run["prompt"], run.get("reference") or "", selected)
            estimate = cost_usd(incoming, outgoing, rate)
        spent = spent_usd(db())
        remaining = float(settings.get("max_spend_usd") or 0) - spent
        if selected and estimate is not None:
            st.write(
                {
                    "model": model,
                    "answers": len(selected),
                    "estimated_cost_usd": round(estimate, 4),
                    "remaining_budget_usd": round(remaining, 4),
                }
            )
        if typed_reference:
            st.caption("MATCHES means the answer states the same conclusion as the reference you typed.")
        else:
            st.caption("No reference was typed. MATCHES means the answer states one clear conclusion for the question.")
        approve = st.checkbox(
            "I approve sending this playground prompt and the selected answers to OpenAI. This send does not include patient records.",
            key=f"playground-approve-{st.session_state.get('playground_token', 0)}",
        )
        over_budget = estimate is None or (selected and estimate > remaining)
        if over_budget and selected:
            st.error("The estimate is above the remaining spend limit, so this judge call will not be sent.")
        already_judged = run.get("judge_status") in {"ok", "pending"} or bool(st.session_state.get("playground_judge"))
        if run.get("judge_status") == "pending" and not st.session_state.get("playground_judge"):
            st.warning("A send was started and did not finish. Judge selected stays off.")
            if st.button("Allow one retry"):
                release_judge(db(), run["test_id"])
                run["judge_status"] = None
                st.rerun()
        elif already_judged:
            st.info("This test was already sent to GPT and saved. Judge selected will not send it again.")
        if st.button("Judge selected", disabled=not selected or not approve or over_budget or already_judged):
            secret = load_api_key()
            ids = [answer_id(item["seed"]) for item in selected]
            conn = db()
            test_id = run.get("test_id")
            if not test_id or not claim_judge(conn, test_id):
                st.warning("This test was already sent. No new request was made.")
            else:
                run["judge_status"] = "pending"
                try:
                    completion = OpenAIJudge(
                        api_key=secret,
                        timeout=float(settings.get("request_timeout_seconds") or 120),
                    ).complete(
                        model=model,
                        system=SYSTEM,
                        user=user_message(run["prompt"], run.get("reference") or "", selected),
                        schema_name="playground_judge",
                        schema=response_schema(ids),
                        temperature=float(settings.get("temperature") or 0),
                        max_output_tokens=int(settings.get("max_output_tokens") or 4096),
                    )
                    parsed = validate_playground(parse_json(completion.text), ids)
                except (JudgeAPIError, InvalidJudgeOutput) as exc:
                    record_call(
                        conn,
                        kind="playground",
                        status="failed",
                        model=model,
                        job_key="playground",
                        retry_epoch=0,
                        error=str(exc),
                        secret=secret,
                    )
                    conn.commit()
                    release_judge(conn, test_id)
                    run["judge_status"] = None
                    st.error(str(exc))
                else:
                    actual = cost_usd(completion.input_tokens, completion.output_tokens, rate)
                    record_call(
                        conn,
                        kind="playground",
                        status="ok",
                        model=model,
                        job_key="playground",
                        retry_epoch=0,
                        input_tokens=completion.input_tokens,
                        output_tokens=completion.output_tokens,
                        estimated_cost_usd=actual,
                        latency_ms=completion.latency_ms,
                        raw_json=completion.text,
                        secret=secret,
                    )
                    conn.commit()
                    store_judge(conn, test_id, parsed, model, actual)
                    run["judge_status"] = "ok"
                    st.session_state.playground_judge = {
                        "ids": ids,
                        "result": parsed,
                        "cost": actual,
                        "model": model,
                    }

    judged = st.session_state.get("playground_judge")
    if judged and judged.get("result"):
        result = judged["result"]
        if result["same_conclusion"]:
            st.success(result["summary"])
        else:
            st.warning(result["summary"])
        readings = ["MATCHES", "PARTIAL", "DIFFERS", "UNCLEAR"]
        counts = {label: 0 for label in readings}
        for row in result["answers"]:
            if row["reading"] in counts:
                counts[row["reading"]] += 1
        if sum(counts.values()) > 1:
            st.subheader("GPT readings")
            st.caption("This chart counts the selected answers. It is not a scored experiment.")
            st.bar_chart(pd.Series(counts, name="answers"), height=240)
        by_id = {row["answer_id"]: row for row in result["answers"]}
        saved_ids = set(judged.get("ids") or [])
        shown = [item for item in run["answers"] if answer_id(item["seed"]) in saved_ids] or selected
        st.subheader("GPT reading, side by side")
        for start in range(0, len(shown), 5):
            group = shown[start : start + 5]
            cols = st.columns(len(group))
            for col, item in zip(cols, group):
                row = by_id.get(answer_id(item["seed"]))
                if row is None:
                    continue
                col.markdown(f"**seed {item['seed']} — {row['reading']}**")
                col.write(item["text"])
                col.caption(row["explanation"])
        if judged.get("cost") is not None:
            st.caption(f"This call used {judged['model']} and cost about ${judged['cost']:.4f}.")
        else:
            st.caption(f"This call used {judged['model']}. The API did not return token counts, so no cost is shown.")
