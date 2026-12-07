"""Compare two stored experiments without calling a model or inventing a judgment."""

from __future__ import annotations

import json

from analysis.queries import experiment_summary

MATCH_KEYS = (
    "question_row_ids",
    "repetitions",
    "temperature",
    "top_p",
    "top_k",
    "repeat_penalty",
    "max_output_tokens",
    "context_size",
    "template",
    "seeds",
)


def _config(conn, experiment_id: int) -> dict:
    row = conn.execute("SELECT config FROM experiments WHERE id=?", (int(experiment_id),)).fetchone()
    if row is None:
        return {}
    return json.loads(row["config"])


def matched(left: dict, right: dict) -> bool:
    return bool(left.get("question_row_ids") and right.get("question_row_ids")) and all(
        key in left and key in right and left[key] is not None and left[key] == right[key]
        for key in MATCH_KEYS
    )


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _hardware_means(conn, experiment_id: int) -> dict:
    temps = []
    power = []
    for row in conn.execute("SELECT hardware FROM inferences WHERE experiment_id=?", (int(experiment_id),)):
        try:
            payload = json.loads(row["hardware"] or "{}")
        except json.JSONDecodeError:
            continue
        after = payload.get("after") if isinstance(payload, dict) else None
        if not isinstance(after, dict):
            continue
        if after.get("gpu_temp_c") is not None:
            temps.append(float(after["gpu_temp_c"]))
        tegra = after.get("tegrastats") if isinstance(after.get("tegrastats"), dict) else {}
        if tegra.get("power_vdd_in_mw") is not None:
            power.append(float(tegra["power_vdd_in_mw"]))
    return {
        "gpu_temp_c": _mean(temps),
        "power_mw": _mean(power),
        "gpu_temp_status": "measured" if temps else "not_measured",
        "power_status": "measured" if power else "not_measured",
    }


def _side(conn, experiment_id: int) -> dict:
    summary = experiment_summary(conn, experiment_id)
    row = conn.execute(
        """
        SELECT model_id, model_version, quantization, gguf_filename, model_sha256, engine, engine_version
        FROM experiments WHERE id=?
        """,
        (int(experiment_id),),
    ).fetchone()
    speeds = conn.execute(
        "SELECT AVG(gen_tps) s, AVG(latency_ms) l, AVG(peak_ram_used_mb) m FROM inferences WHERE experiment_id=?",
        (int(experiment_id),),
    ).fetchone()
    judgment = conn.execute(
        """
        SELECT judge_model, agreement_rate, contradiction_rate
        FROM external_judgments WHERE experiment_id=? ORDER BY id DESC LIMIT 1
        """,
        (int(experiment_id),),
    ).fetchone()
    identity = "recorded" if row and row["model_id"] else "unknown"
    hardware = _hardware_means(conn, experiment_id)
    return {
        "experiment_id": int(experiment_id),
        "name": summary.get("name"),
        "status": summary.get("status"),
        "identity_status": identity,
        "evaluated_model_id": None if row is None else row["model_id"],
        "model_version": None if row is None else row["model_version"],
        "quantization": None if row is None else row["quantization"],
        "gguf_filename": None if row is None else row["gguf_filename"],
        "model_sha256": None if row is None else row["model_sha256"],
        "engine": None if row is None else row["engine"],
        "engine_version": None if row is None else row["engine_version"],
        "judge_model": None if judgment is None else judgment["judge_model"],
        "medical_accuracy": summary.get("accuracy"),
        "semantic_agreement": None if judgment is None else judgment["agreement_rate"],
        "contradiction_rate": None if judgment is None else judgment["contradiction_rate"],
        "semantic_status": "stored_judgment" if judgment else "not_judged",
        "incomplete_response_rate": None,
        "invalid_response_rate": summary.get("invalid_rate"),
        "by_specialty": summary.get("by_specialty") or [],
        "latency_ms": speeds["l"] if speeds else None,
        "tokens_per_second": speeds["s"] if speeds else None,
        "peak_ram_used_mb": speeds["m"] if speeds else None,
        "temperature": (summary.get("config") or {}).get("temperature"),
        **hardware,
    }


def compare(conn, left_id: int, right_id: int) -> dict:
    left_config = _config(conn, left_id)
    right_config = _config(conn, right_id)
    same = matched(left_config, right_config)
    return {
        "comparison": "matched questions and configuration" if same else "different questions or configuration",
        "matched": same,
        "left": _side(conn, left_id),
        "right": _side(conn, right_id),
        "note": "Semantic agreement is shown only from a stored judgment. Medical accuracy is the stored exact-match score. The judge model is not the evaluated model. Missing configuration is not a matched comparison. Invalid predictions are not necessarily incomplete generations; the incomplete rate remains unavailable until explicitly measured.",
    }
