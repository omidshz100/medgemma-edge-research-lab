"""Export stored judge rows. The API key is not one of the columns."""

from __future__ import annotations

import json
from pathlib import Path

from datasets.io import write_csv, write_jsonl


def export_run(conn, run_id: int, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    run = conn.execute("SELECT * FROM judge_runs WHERE id=?", (run_id,)).fetchone()
    if run is None:
        raise ValueError(f"Judge run {run_id} is not stored.")
    scores = [dict(row) for row in conn.execute("SELECT * FROM judge_response_scores WHERE run_id=? ORDER BY id", (run_id,))]
    pairs = [dict(row) for row in conn.execute("SELECT * FROM judge_pairs WHERE run_id=? ORDER BY id", (run_id,))]
    calls = [dict(row) for row in conn.execute("SELECT * FROM judge_api_calls WHERE run_id=? ORDER BY id", (run_id,))]
    payload = {"run": dict(run), "response_scores": scores, "pairs": pairs, "api_calls": calls}
    json_path = directory / f"judge_run_{run_id}.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    write_jsonl(directory / f"judge_run_{run_id}_pairs.jsonl", pairs)
    write_csv(directory / f"judge_run_{run_id}_pairs.csv", pairs)
    write_csv(directory / f"judge_run_{run_id}_scores.csv", scores)
    return {"json": str(json_path), "pairs": len(pairs), "scores": len(scores)}
