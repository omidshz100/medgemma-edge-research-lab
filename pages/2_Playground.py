import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.common import read_json, require_login
from evaluation.similarity import jaccard, rouge_l, tfidf_cosine, token_f1
from inference.client import InferenceError, LlamaClient

st.set_page_config(page_title="Playground", layout="wide")
require_login()
st.title("Model playground")
st.info("Custom prompts are not a scored experiment. A reference answer typed here is not a dataset ground truth.")

cfg = read_json("inference.json")
seeds = read_json("seeds.json")["seeds"]
prompt = st.text_area("Prompt", height=180)
reference = st.text_area("Optional reference answer", height=80)
c1, c2, c3, c4 = st.columns(4)
temperature = c1.number_input("Temperature", 0.0, 2.0, 0.7, 0.1)
seed = c2.number_input("First seed", 0, 2_000_000_000, int(seeds[0]), 1)
max_tokens = c3.number_input("Max output tokens", 16, 2048, int(cfg["max_output_tokens"]), 16)
repeats = c4.number_input("Repetitions", 1, 20, 1, 1)
top_p = st.slider("Top-p", 0.0, 1.0, float(cfg["top_p"]), 0.05)
top_k = st.number_input("Top-k", 0, 200, int(cfg["top_k"]), 1)

if st.button("Run locally", disabled=not prompt.strip()):
    client = LlamaClient(f"http://{cfg['host']}:{cfg['port']}", timeout=int(cfg["request_timeout_seconds"]))
    outputs = []
    for index in range(int(repeats)):
        this_seed = int(seed) + index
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
            st.error(str(exc))
            break
        outputs.append((this_seed, result))
        st.write(
            {
                "seed": this_seed,
                "latency_ms": result.get("latency_ms"),
                "ttft_ms": result.get("ttft_ms"),
                "output_tokens": result.get("output_tokens"),
                "tokens_per_second": result.get("gen_tps"),
            }
        )
    if reference.strip() and outputs:
        st.subheader("Similarity with the typed reference")
        st.caption("Text overlap is not medical correctness.")
        for this_seed, result in outputs:
            text = result.get("text") or ""
            st.write(
                {
                    "seed": this_seed,
                    "normalized_exact": text.strip() == reference.strip(),
                    "token_f1": token_f1(reference, text),
                    "rouge_l": rouge_l(reference, text),
                    "jaccard": jaccard(reference, text),
                    "tfidf_cosine": tfidf_cosine(reference, text),
                }
            )
    if len(outputs) > 1:
        st.subheader("Side by side")
        cols = st.columns(len(outputs))
        for col, (this_seed, result) in zip(cols, outputs):
            col.markdown(f"**seed {this_seed}**")
            col.write(result.get("text") or "")
