import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import db, read_json, require_login
from evaluation.similarity import jaccard, rouge_l, tfidf_cosine, token_f1
from inference.client import InferenceError, LlamaClient
from inference.probe import brand_prompts, contains_target
from judge.client import JudgeAPIError, OpenAIJudge
from judge.playground import (
    answer_id,
    claim_judge,
    clear_saved_judge,
    evaluate_answers,
    list_tests,
    load_test,
    planned_pair_ids,
    preview_tokens,
    release_judge,
    save_test,
    store_judge,
)
from lab_mcp.config import PID_PATH, issuer_url, load_config
from lab_mcp.service import export_test, import_judgment
from lab_mcp.store import list_judgments, prepare_test, revoke_preparation
from lab_mcp.validate import JudgmentRejected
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


def _run_saved_judge(run, selected, model, settings, rate, reopen: bool) -> None:
    """Send stored playground answers to the pairwise judge. MedGemma is not called."""
    secret = load_api_key()
    conn = db()
    test_id = run.get("test_id")
    if reopen:
        if not test_id or not clear_saved_judge(conn, test_id):
            st.warning("The saved reading could not be cleared, so no new request was made.")
            return
        run["judge_status"] = None
        st.session_state.playground_judge = None
    if not test_id or not claim_judge(conn, test_id):
        st.warning("This test was already sent. No new request was made.")
        return
    run["judge_status"] = "pending"
    costs = []

    def transport(system, user, schema_name, schema):
        completion = OpenAIJudge(
            api_key=secret,
            timeout=float(settings.get("request_timeout_seconds") or 120),
        ).complete(
            model=model,
            system=system,
            user=user,
            schema_name=schema_name,
            schema=schema,
            temperature=float(settings.get("temperature") or 0),
            max_output_tokens=int(settings.get("max_output_tokens") or 4096),
        )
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
        costs.append(actual)
        return completion

    try:
        parsed = evaluate_answers(
            run["prompt"],
            run.get("reference") or "",
            selected,
            batch_size=int(settings.get("pair_batch_size") or 5),
            correctness_batch_size=int(settings.get("correctness_batch_size") or settings.get("pair_batch_size") or 5),
            seed=int(settings.get("seed") or 20251206),
            transport=transport,
        )
    except (JudgeAPIError, InvalidJudgeOutput, ValueError) as exc:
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
        return
    total = sum(costs) if costs and all(item is not None for item in costs) else None
    store_judge(conn, test_id, parsed, model, total)
    run["judge_status"] = "ok"
    st.session_state.playground_judge = {
        "ids": [answer_id(item) for item in parsed["matrix_ids"]],
        "result": parsed,
        "cost": total,
        "model": model,
    }


def _show_playground_judge(judged, run, selected) -> None:
    result = judged["result"]
    if result.get("method") != "pairwise_v1":
        st.warning(
            "This saved reading scored each answer on its own. It is not a semantic agreement rate. "
            "Re-evaluate saved answers compares the stored answers with each other. MedGemma is not run again."
        )
    else:
        rate = result.get("agreement_rate")
        contradictory = bool(result.get("contradictory"))
        if contradictory and rate is not None and rate >= 1:
            rate = None
        st.write(
            {
                "unique_pairs": result.get("pair_count"),
                "semantic_agreement": None if rate is None else round(float(rate), 4),
                "contradiction_rate": result.get("contradiction_rate"),
            }
        )
        if contradictory:
            st.warning(result.get("summary") or "Contradictory medical conclusions are present, so semantic agreement is not 100%.")
        elif rate is not None:
            st.success(result.get("summary") or "")
        else:
            st.info(result.get("summary") or "No semantic agreement rate is available.")
        ids = result.get("matrix_ids") or []
        matrix = result.get("matrix") or []
        if ids and matrix:
            st.subheader("Semantic similarity")
            st.caption("Each cell compares the medical meaning of two stored answers. The diagonal is empty.")
            frame = pd.DataFrame(matrix, index=[f"seed {item}" for item in ids], columns=[f"seed {item}" for item in ids])
            st.dataframe(frame)
        shared = [group for group in result.get("groups") or [] if len(group) > 1]
        if shared:
            st.subheader("Equivalent groups")
            st.caption("Answers in one group were judged equivalent in medical meaning and not contradictory.")
            for index, group in enumerate(shared, 1):
                st.write("Group " + str(index) + ": " + ", ".join(f"seed {seed}" for seed in group))
        elif result.get("pair_count"):
            st.caption("No two answers were judged semantically equivalent.")
        conflicts = [
            row
            for row in result.get("pairs") or []
            if row.get("contradiction") or row.get("equivalence") == "CONTRADICTORY"
        ]
        if conflicts:
            st.subheader("Contradictory conclusions")
            for row in conflicts:
                st.write(f"{row['pair_id']}: {row.get('explanation')}")
    by_id = {row["answer_id"]: row for row in result.get("correctness") or []}
    saved_ids = set(judged.get("ids") or [])
    shown = [item for item in run["answers"] if answer_id(item["seed"]) in saved_ids] or selected
    if shown and by_id:
        st.subheader("Stored answers")
        for start in range(0, len(shown), 5):
            group = shown[start : start + 5]
            cols = st.columns(len(group))
            for col, item in zip(cols, group):
                row = by_id.get(answer_id(item["seed"]))
                if row is None:
                    continue
                col.markdown(f"**seed {item['seed']} — {row['form']} — {row['verdict']}**")
                col.write(item["text"])
                col.caption(row["explanation"])
    if judged.get("cost") is not None:
        st.caption(f"This reading used {judged['model']} and cost about ${judged['cost']:.4f}.")
    elif judged.get("model"):
        st.caption(f"This reading used {judged['model']}. The API did not return token counts, so no cost is shown.")


def _show_mcp_panel(run, selected) -> None:
    import json
    import os
    import urllib.request

    cfg = load_config()
    endpoint = issuer_url(cfg) + "/mcp"
    running = False
    if PID_PATH.exists():
        try:
            os.kill(int(PID_PATH.read_text().strip()), 0)
            running = True
        except (OSError, ValueError):
            running = False
    health = False
    if running:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cfg['port']}/health", timeout=1) as resp:
                health = resp.status == 200
        except OSError:
            health = False
    response_ids = [f"seed-{int(item['seed'])}" for item in selected]
    st.write(
        {
            "mcp_server": "running" if running and health else "stopped",
            "connection_endpoint": endpoint,
            "playground_test_id": run.get("test_id"),
            "selected_responses": response_ids,
        }
    )
    st.caption("Prepare does not send anything to ChatGPT. Prepare only a research prompt with no patient identifiers.")
    if st.button("Prepare selected test for ChatGPT", disabled=not run.get("test_id") or not selected):
        try:
            prepared = prepare_test(db(), int(run["test_id"]), response_ids)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.success(f"Prepared test {prepared['playground_test_id']} with {len(prepared['response_ids'])} responses.")
    if st.button("Revoke ChatGPT access to this test", disabled=not run.get("test_id")):
        revoke_preparation(db(), int(run["test_id"]))
        st.info("ChatGPT can no longer read this test until you prepare it again.")
    history = []
    if run.get("test_id"):
        history = list_judgments(db(), playground_test_id=int(run["test_id"]), experiment_id=None, limit=20, offset=0)["judgments"]
    chatgpt = [row for row in history if row["source"] == "CHATGPT_MCP"]
    st.write({"external_judgment_status": "submitted" if chatgpt else "not submitted", "stored_judgments": len(history)})
    if history:
        st.subheader("Evaluation history")
        for row in history:
            rate = row["agreement_rate"]
            st.write(
                {
                    "id": row["judgment_id"],
                    "source": row["source"],
                    "created_at": row["created_at"],
                    "judge_model": row["judge_model"],
                    "pairs": row["pair_count"],
                    "semantic_agreement": None if rate is None else round(float(rate), 4),
                    "contradiction_rate": row["contradiction_rate"],
                    "rubric_version": row["rubric_version"],
                    "schema_version": row["schema_version"],
                }
            )
            if row.get("summary"):
                st.caption(row["summary"])
    if run.get("test_id"):
        packet = export_test(db(), int(run["test_id"]))
        st.download_button(
            "Download JSON packet",
            data=json.dumps(packet, ensure_ascii=False, indent=2),
            file_name=f"playground-test-{run['test_id']}.json",
            mime="application/json",
        )
    uploaded = st.file_uploader("Import a judgment JSON file", type=["json"])
    approve_import = st.checkbox("I approve storing this imported judgment. It does not call an API and does not change the MedGemma answers.")
    if st.button("Import judgment", disabled=uploaded is None or not approve_import):
        try:
            packet = json.loads(uploaded.getvalue().decode("utf-8"))
            source = packet.get("source") if packet.get("source") in {"MANUAL_IMPORT", "HUMAN_REVIEW"} else "MANUAL_IMPORT"
            body = packet.get("judgment") if isinstance(packet.get("judgment"), dict) else packet
            if "playground_test_id" not in body:
                body["playground_test_id"] = int(run["test_id"])
            result = import_judgment(db(), body, source)
        except (JudgmentRejected, ValueError, json.JSONDecodeError) as exc:
            st.error(str(exc))
        else:
            if result.get("accepted") is False:
                st.error(result.get("error") or "The judgment was rejected.")
            else:
                st.success(f"Stored judgment {result['judgment_id']} from {result['source']}.")
    st.caption("The server listens on this Jetson only. Connect ChatGPT with an HTTPS tunnel. The access phrase stays in configs/mcp.secret and is not shown here.")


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

from inference.catalog import catalog, loaded_entry, preflight, running_profile, snapshot
from storage.db import utcnow

cfg = read_json("inference.json")
seeds = read_json("seeds.json")["seeds"]
model_entries = catalog()
model_labels = [f"{entry['display_name']} · {entry['quantization']}" for entry in model_entries]
loaded = loaded_entry()
model_index = next((index for index, entry in enumerate(model_entries) if loaded and entry["key"] == loaded["key"]), 0)
selected_label = st.selectbox("Model", model_labels, index=model_index)
selected_model = model_entries[model_labels.index(selected_label)]
model_check = preflight(selected_model)
if model_check["already_running"]:
    st.caption(f"Loaded now: {selected_model['display_name']} {selected_model['quantization']}. One model is loaded at a time.")
else:
    st.warning(" ".join(model_check["reasons"]) or "Load this model on the Models page before generating. This page does not switch the server.")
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

with st.expander("Find a prompt that makes the model say a word"):
    st.caption("These prompts ask for a brand name and do not contain the target word. Each one is sent once to the local model. A hit means the reply contains the word.")
    p1, p2 = st.columns(2)
    target_word = p1.text_input("Target word", "Froben")
    generic_name = p2.text_input("Generic name to ask about", "flurbiprofen")
    if st.button("Run prompt probe", disabled=not target_word.strip() or not generic_name.strip() or not model_check["already_running"]):
        probe_client = LlamaClient(f"http://{cfg['host']}:{cfg['port']}", timeout=int(cfg["request_timeout_seconds"]))
        probe_rows = []
        for probe_prompt in brand_prompts(generic_name):
            try:
                probe_result = probe_client.complete(
                    probe_prompt,
                    temperature=0.0,
                    seed=1009,
                    max_tokens=80,
                    top_p=float(cfg["top_p"]),
                    top_k=int(cfg["top_k"]),
                    repeat_penalty=float(cfg["repeat_penalty"]),
                )
            except InferenceError as exc:
                st.error(str(exc))
                break
            probe_text = probe_result.get("text") or ""
            probe_rows.append({"prompt": probe_prompt, "text": probe_text, "hit": contains_target(probe_text, target_word)})
        st.session_state.prompt_probe = {"target": target_word.strip(), "rows": probe_rows}
    probe = st.session_state.get("prompt_probe")
    if probe:
        hits = [row for row in probe["rows"] if row["hit"]]
        if hits:
            st.success(f"{len(hits)} of {len(probe['rows'])} replies contain {probe['target']}.")
        else:
            st.warning(f"None of the {len(probe['rows'])} replies contain {probe['target']}.")
        for row in probe["rows"]:
            st.markdown("**Hit**" if row["hit"] else "**Miss**")
            st.code(row["prompt"], language=None)
            st.write(row["text"])

if st.button("Run locally", disabled=not prompt.strip() or not model_check["already_running"]):
    client = LlamaClient(f"http://{cfg['host']}:{cfg['port']}", timeout=int(cfg["request_timeout_seconds"]))
    outputs = []
    initial_profile = running_profile()
    if initial_profile is None or loaded_entry() != selected_model:
        st.error("The selected model is not confirmed as running.")
        st.stop()
    identity = snapshot(selected_model, initial_profile["context_size"])
    total = int(repeats)
    progress = st.empty()
    for index in range(total):
        if running_profile() != initial_profile or loaded_entry() != selected_model:
            st.error("The running server changed. Stopping this test before further generation.")
            break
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
        if running_profile() != initial_profile or loaded_entry() != selected_model:
            st.error("The running server changed during generation; this response cannot be attributed and was not saved.")
            break
        outputs.append(
            {
                "seed": this_seed,
                "text": result.get("text") or "",
                "latency_ms": result.get("latency_ms"),
                "ttft_ms": result.get("ttft_ms"),
                "output_tokens": result.get("output_tokens"),
                "tokens_per_second": result.get("gen_tps"),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_output_tokens": int(max_tokens),
                "repeat_penalty": float(cfg["repeat_penalty"]),
                "evaluated_model": identity.copy(),
                "created_at": utcnow(),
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
            identity = item.get("evaluated_model") or {}
            col.markdown(f"**seed {item['seed']}**")
            col.caption(
                f"{identity.get('display_name') or 'unknown'} · {identity.get('quantization') or 'unknown'} · "
                f"temperature {item.get('temperature')} · top-p {item.get('top_p')} · top-k {item.get('top_k')} · "
                f"max tokens {item.get('max_output_tokens')}"
            )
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
        "Two methods are separate. GPT API Judge uses the saved OpenAI key. "
        "ChatGPT MCP Judge lets a ChatGPT conversation read a test you prepare and send a judgment back. "
        "Neither method changes the MedGemma text."
    )
    labels = [f"seed {item['seed']}" for item in run["answers"]]
    chosen = st.multiselect(
        "Answers to judge",
        labels,
        default=labels,
        key=f"playground-judge-{st.session_state.get('playground_token', 0)}",
    )
    selected = [item for item in run["answers"] if f"seed {item['seed']}" in set(chosen)]
    method = st.radio("Evaluation method", ["GPT API Judge", "ChatGPT MCP Judge"], key=f"playground-judge-method-{st.session_state.get('playground_token', 0)}")
    if method == "ChatGPT MCP Judge":
        _show_mcp_panel(run, selected)
    settings = load_settings()
    model = settings.get("model") or ""
    prices = load_prices()
    rate = lookup_price(model, prices, settings.get("price_overrides"))
    show_api = method == "GPT API Judge"
    if show_api and key_is_stored():
        st.success("API key is saved.")
    elif show_api:
        st.warning("No API key is saved yet. Add one on the GPT Judge page.")
    if show_api and key_is_stored() and not model:
        st.warning("Choose a GPT model on the GPT Judge page, then press Save judge settings.")
    elif show_api and key_is_stored() and rate is None:
        st.warning("This model has no stored price. Set a price on the GPT Judge page before judging.")
    elif show_api and key_is_stored():
        if not selected:
            estimate = 0.0
        else:
            incoming, outgoing = preview_tokens(
                run["prompt"],
                run.get("reference") or "",
                selected,
                batch_size=int(settings.get("pair_batch_size") or 5),
                correctness_batch_size=int(settings.get("correctness_batch_size") or settings.get("pair_batch_size") or 5),
                seed=int(settings.get("seed") or 20251206),
            )
            estimate = cost_usd(incoming, outgoing, rate)
        spent = spent_usd(db())
        remaining = float(settings.get("max_spend_usd") or 0) - spent
        if selected and estimate is not None:
            st.write(
                {
                    "model": model,
                    "answers": len(selected),
                    "unique_pairs": len(planned_pair_ids(selected)),
                    "estimated_cost_usd": round(estimate, 4),
                    "remaining_budget_usd": round(remaining, 4),
                }
            )
        if typed_reference:
            st.caption("Correctness is judged against the reference you typed. The answers are also compared with each other.")
        else:
            st.caption("No reference was typed. Medical correctness stays UNVERIFIED. GPT compares the answers with each other.")
        over_budget = estimate is None or (selected and estimate > remaining)
        if over_budget and selected:
            st.error("The estimate is above the remaining spend limit, so this judge call will not be sent.")
        already_judged = run.get("judge_status") in {"ok", "pending"} or bool(st.session_state.get("playground_judge"))
        unfinished = run.get("judge_status") == "pending" and not st.session_state.get("playground_judge")
        if unfinished:
            st.warning("A send was started and did not finish.")
            if st.button("Allow one retry"):
                release_judge(db(), run["test_id"])
                run["judge_status"] = None
                st.rerun()
        elif already_judged:
            st.info("These stored answers already have a GPT reading. One approval below sends that comparison again. MedGemma will not run again.")
            reapprove = st.checkbox(
                "I approve another paid comparison of these stored answers.",
                key=f"playground-rejudge-{st.session_state.get('playground_token', 0)}",
            )
            if st.button("Re-evaluate saved answers", disabled=not reapprove or over_budget or not selected):
                _run_saved_judge(run, selected, model, settings, rate, reopen=True)
        else:
            approve = st.checkbox(
                "I approve sending this playground prompt and the selected answers to OpenAI. This send does not include patient records.",
                key=f"playground-approve-{st.session_state.get('playground_token', 0)}",
            )
            if st.button("Judge selected", disabled=not selected or not approve or over_budget):
                _run_saved_judge(run, selected, model, settings, rate, reopen=False)

    judged = st.session_state.get("playground_judge")
    if judged and judged.get("result"):
        _show_playground_judge(judged, run, selected)
