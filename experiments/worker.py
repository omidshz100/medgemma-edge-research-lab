"""Sequential experiment worker. Independent of the browser process."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

from evaluation.normalize import extract_prediction
from experiments.prompts import render
from inference.catalog import generation_allowed, loaded_entry, snapshot as model_snapshot
from inference.client import InferenceError, LlamaClient
from monitoring.hardware import fast_snapshot, safety_breach, snapshot
from storage.db import ROOT, connect, init_db, insert_inference, json_loads, set_status, utcnow

LIVE = ROOT / "data" / "live_inference.json"
PID = ROOT / "data" / "worker.pid"
STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True


def load_json(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text())


def inference_base(config: dict) -> str:
    host = config.get("host", "127.0.0.1")
    port = config.get("port", 8080)
    return f"http://{host}:{port}"


def next_item(conn, experiment_id: int, question_ids: list[int], repetitions: int):
    done = {
        (row["question_row_id"], row["repetition"])
        for row in conn.execute(
            "SELECT question_row_id, repetition FROM inferences WHERE experiment_id=?",
            (experiment_id,),
        )
    }
    for qid in question_ids:
        for rep in range(repetitions):
            if (qid, rep) not in done:
                return qid, rep
    return None


def score(raw: str | None, method: str, truth: str | None) -> tuple[str | None, int, int]:
    predicted = extract_prediction(raw, method) if raw else None
    invalid = 0 if predicted else 1
    correct = 1 if predicted is not None and truth is not None and predicted == truth else 0
    return predicted, correct, invalid


def write_live(payload: dict) -> None:
    LIVE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    tmp.replace(LIVE)


def run_once(conn, experiment, question, repetition: int, seed: int, client: LlamaClient) -> None:
    config = json_loads(experiment["config"], {})
    method = question["evaluation_method"]
    prompt = render(dict(question), config.get("template", "medmcqa_mcq_v1"))
    partial = []
    peak_used = None
    min_avail = None

    def on_delta(text: str) -> None:
        partial.append(text)
        write_live(
            {
                "experiment_id": experiment["id"],
                "question_row_id": question["id"],
                "repetition": repetition,
                "partial": "".join(partial),
                "updated_at": utcnow(),
                "final": False,
            }
        )

    before = fast_snapshot()
    peak_used = before.get("ram_used_mb")
    min_avail = before.get("ram_available_mb")
    error = None
    result = {}
    try:
        result = client.complete(
            prompt,
            temperature=float(config["temperature"]),
            seed=seed,
            max_tokens=int(config["max_output_tokens"]),
            top_p=float(config.get("top_p", 0.95)),
            top_k=int(config.get("top_k", 64)),
            repeat_penalty=float(config.get("repeat_penalty", 1.0)),
            on_delta=on_delta,
        )
    except InferenceError as exc:
        error = str(exc)
    after = snapshot()
    for sample in (before, after):
        if sample.get("ram_used_mb") is not None:
            peak_used = sample["ram_used_mb"] if peak_used is None else max(peak_used, sample["ram_used_mb"])
        if sample.get("ram_available_mb") is not None:
            min_avail = sample["ram_available_mb"] if min_avail is None else min(min_avail, sample["ram_available_mb"])
    raw = result.get("text")
    predicted, correct, invalid = score(raw, method, question["ground_truth"])
    if error:
        invalid = 1
        correct = 0
        predicted = None
    identity = config.get("evaluated_model") if isinstance(config.get("evaluated_model"), dict) else {}
    insert_inference(
        conn,
        {
            "experiment_id": experiment["id"],
            "question_row_id": question["id"],
            "repetition": repetition,
            "seed": seed,
            "temperature": config["temperature"],
            "model_id": identity.get("model_id"),
            "model_version": identity.get("model_version"),
            "model_repository": identity.get("model_repository"),
            "model_revision": identity.get("model_revision"),
            "gguf_filename": identity.get("gguf_filename"),
            "model_sha256": identity.get("model_sha256"),
            "quantization": identity.get("quantization"),
            "engine": identity.get("engine"),
            "engine_version": identity.get("engine_version"),
            "context_size": identity.get("context_size"),
            "top_p": config.get("top_p"),
            "top_k": config.get("top_k"),
            "repeat_penalty": config.get("repeat_penalty"),
            "max_output_tokens": config.get("max_output_tokens"),
            "raw_response": raw,
            "predicted": predicted,
            "correct": correct,
            "invalid": invalid,
            "latency_ms": result.get("latency_ms"),
            "ttft_ms": result.get("ttft_ms"),
            "input_tokens": result.get("input_tokens"),
            "output_tokens": result.get("output_tokens"),
            "prompt_tps": result.get("prompt_tps"),
            "gen_tps": result.get("gen_tps"),
            "peak_ram_used_mb": peak_used,
            "min_ram_available_mb": min_avail,
            "hardware": {"before": before, "after": after},
            "error": error,
        },
    )
    write_live(
        {
            "experiment_id": experiment["id"],
            "question_row_id": question["id"],
            "repetition": repetition,
            "partial": raw or "",
            "updated_at": utcnow(),
            "final": True,
            "error": error,
        }
    )


def reevaluate(conn, experiment_id: int) -> int:
    rows = conn.execute(
        """
        SELECT i.id, i.raw_response, q.evaluation_method, q.ground_truth
        FROM inferences i JOIN questions q ON q.id=i.question_row_id
        WHERE i.experiment_id=?
        """,
        (experiment_id,),
    ).fetchall()
    for row in rows:
        predicted, correct, invalid = score(row["raw_response"], row["evaluation_method"], row["ground_truth"])
        conn.execute(
            "UPDATE inferences SET predicted=?, correct=?, invalid=? WHERE id=?",
            (predicted, correct, invalid, row["id"]),
        )
    conn.commit()
    return len(rows)


def _append_raw(experiment_id: int, question_row_id: int, repetition: int) -> None:
    conn = connect()
    row = conn.execute(
        """
        SELECT * FROM inferences
        WHERE experiment_id=? AND question_row_id=? AND repetition=?
        """,
        (experiment_id, question_row_id, repetition),
    ).fetchone()
    if row is None:
        return
    path = ROOT / "results" / "raw" / f"experiment_{experiment_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def loop() -> None:
    global STOP
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    PID.parent.mkdir(parents=True, exist_ok=True)
    PID.write_text(str(os.getpid()))
    conn = connect()
    init_db(conn)
    inference = load_json("inference.json")
    safety = load_json("safety.json")
    seeds = load_json("seeds.json")["seeds"]
    client = LlamaClient(inference_base(inference), timeout=int(inference["request_timeout_seconds"]))
    while not STOP:
        exp = conn.execute(
            "SELECT * FROM experiments WHERE status IN ('queued','running') ORDER BY id LIMIT 1"
        ).fetchone()
        if exp is None:
            time.sleep(1)
            continue
        if exp["status"] == "queued":
            set_status(conn, exp["id"], "running", "worker started this experiment")
            exp = conn.execute("SELECT * FROM experiments WHERE id=?", (exp["id"],)).fetchone()
        config = json_loads(exp["config"], {})
        question_ids = list(config["question_row_ids"])
        repetitions = int(config["repetitions"])
        item = next_item(conn, exp["id"], question_ids, repetitions)
        if item is None:
            set_status(conn, exp["id"], "completed")
            continue
        current = fast_snapshot()
        breach = safety_breach(current, safety)
        if breach:
            set_status(conn, exp["id"], "paused", breach)
            time.sleep(safety.get("poll_seconds", 2))
            continue
        if not client.health():
            set_status(conn, exp["id"], "paused", "inference server health check failed")
            time.sleep(2)
            continue
        current_entry = loaded_entry()
        loaded = model_snapshot(current_entry) if current_entry else None
        allowed, reason = generation_allowed(config.get("evaluated_model"), loaded)
        if not allowed:
            set_status(conn, exp["id"], "paused", reason)
            time.sleep(2)
            continue
        qid, rep = item
        question = conn.execute("SELECT * FROM questions WHERE id=?", (qid,)).fetchone()
        seed_list = list(config.get("seeds") or seeds)
        if rep >= len(seed_list):
            set_status(conn, exp["id"], "failed", f"repetition {rep} exceeds the documented seed list ({len(seed_list)})")
            continue
        run_once(conn, exp, question, rep, int(seed_list[rep]), client)
        _append_raw(exp["id"], question["id"], rep)
    running = conn.execute("SELECT id FROM experiments WHERE status='running'").fetchall()
    for row in running:
        set_status(conn, row["id"], "interrupted", "worker stopped before the experiment finished")
    if PID.exists():
        PID.unlink()


if __name__ == "__main__":
    loop()
