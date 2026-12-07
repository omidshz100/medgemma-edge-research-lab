# MedGemma Edge Research Lab

Local research prototype for evaluating Google MedGemma 1.5 4B IT on an NVIDIA Jetson Orin Nano Super. The only model used for inference is MedGemma, through llama.cpp on this machine. The system is not a medical device and it does not make clinical claims.

## What it measures

The same medical question is sent to MedGemma as independent requests. Accuracy and consistency are stored and reported separately. A model that repeats one wrong answer is consistent and incorrect.

## Layout

- `app.py` and `pages/` — Streamlit dashboard
- `experiments/worker.py` — background worker, independent of the browser
- `inference/` — client for the local llama.cpp server
- `evaluation/` — scoring and statistics, with no second model
- `storage/db.py` — SQLite
- `results/raw/` — append-only JSONL written after each committed inference
- `models/` — GGUF weights, not for Git
- `third_party/llama.cpp` — CUDA build, not for Git

## Commands

Run these from the project directory.

```bash
bash scripts/build_llama.sh
bash scripts/download_model.sh
bash scripts/start_platform.sh
bash scripts/status.sh
bash scripts/stop_platform.sh
.venv/bin/python -m pytest tests
.venv/bin/python scripts/create_initial_experiment.py
```

`start_platform.sh` prints the dashboard URL. The password is created once in `configs/dashboard.secret`. The inference API listens on `127.0.0.1:8080` only.

The initial experiment is the MedMCQA validation split, questions ordered by id, first 10, 10 repetitions, temperature 0.7, and the first 10 documented seeds in `configs/seeds.json`. Queue it only after the server health check passes. The worker runs it sequentially. The completed run is recorded in `docs/initial_experiment.md`.

## Configuration

`configs/inference.json` holds the loaded model, context length, batch sizes, GPU layers, and KV cache types. The catalog of supported models is `configs/models.json`. Only one model is loaded at a time. Saving a server setting from the dashboard does not restart llama.cpp until you use the restart button. See `docs/models.md`.

## Reproducibility

Each experiment stores the question ids, seeds, temperature, template name, and quantization. Stored responses can be scored again without calling the model. Bootstrap intervals resample questions, not individual generations.

## GPT judge

The **GPT Judge** page can score responses that are already stored. The judge model is separate from the MedGemma model that wrote the answer. MedGemma still runs locally without an API key. The key stays in `configs/openai.key` and is gitignored. A run also needs a selected model, a known price, a spend limit, and a checkbox approving the send of public benchmark text. The worker then judges one batch at a time and can be paused. Formulas and the rubric are in `docs/gpt_judge.md`.

The first completed MedMCQA experiment can be judged from that page, starting with one question. This repository does not include a fabricated judge result for that run.

## ChatGPT MCP judge

A separate process can expose prepared playground tests to ChatGPT over Streamable HTTP. It does not load a model and does not use an OpenAI API key. Start it with `bash scripts/mcp.sh start`. It listens on `127.0.0.1:8765` only. Connection, OAuth, and plan limits are in `docs/chatgpt_mcp.md`.

## Licenses and limits

MedGemma weights and the Unsloth GGUF conversion are under the Health AI Developer Foundations license. MedMCQA, as declared on the Hugging Face dataset card used here, is Apache-2.0. See `docs/` for hardware numbers, dataset decisions, and limitations.
