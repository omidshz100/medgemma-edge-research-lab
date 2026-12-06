"""One judge API call at a time, with the result committed before the next call."""

from __future__ import annotations

import json

from judge.client import JudgeAPIError, OpenAIJudge, parse_json
from judge.pairs import parse_pair_id
from judge.plan import estimate_jobs, experiment_jobs, render_job, supported_versions, validation_jobs
from judge.pricing import cost_usd, planning_tokens
from judge.schema import InvalidJudgeOutput, correctness_response_schema, pair_response_schema, validate_correctness_batch, validate_pair_batch
from judge.settings import load_api_key, load_settings, redact
from judge.store import (
    done_pair_keys,
    done_response_ids,
    done_validation_cases,
    failure_count,
    load_run,
    question_ids,
    record_call,
    run_config,
    save_pairs,
    save_response_scores,
    save_validation_results,
    set_run_status,
    spent_usd,
)


def process_one(conn, transport=None, settings=None) -> str:
    work = _next(conn)
    if work is None:
        return "idle"
    validation, row = work
    if row["status"] == "queued":
        set_run_status(conn, row["id"], "running", validation=validation)
        row = load_run(conn, row["id"], validation=validation)
    settings = load_settings() if settings is None else settings
    if not settings.get("enabled"):
        set_run_status(conn, row["id"], "paused", "GPT evaluation is disabled.", validation=validation)
        return "paused"
    if not row["data_approved"]:
        set_run_status(conn, row["id"], "paused", "This run has no approval to send data.", validation=validation)
        return "paused"
    config = run_config(row)
    version_error = supported_versions(config)
    if version_error:
        set_run_status(conn, row["id"], "paused", version_error, validation=validation)
        return "paused"
    if transport is None and not load_api_key():
        set_run_status(conn, row["id"], "paused", "No OpenAI API key is stored.", validation=validation)
        return "paused"
    job = _next_job(conn, row, validation)
    if job is None:
        set_run_status(conn, row["id"], "completed", "All planned judge calls for this run are stored.", validation=validation)
        return "completed"
    if failure_count(
        conn,
        run_id=None if validation else row["id"],
        validation_run_id=row["id"] if validation else None,
        job_key=job.job_key,
        epoch=int(row["retry_epoch"]),
    ) >= int(config["max_retries"]):
        set_run_status(
            conn,
            row["id"],
            "paused",
            "A judge call failed the configured number of times. Missing scores were not invented.",
            validation=validation,
        )
        return "paused"
    system, user, meta = render_job(conn, None if validation else row["experiment_id"], job, config)
    rate = config.get("price_rate")
    output_allowance = int(config["planning_output_tokens_per_response"] if job.kind == "correctness" else config["planning_output_tokens_per_pair"])
    units = len(job.response_ids) if job.kind == "correctness" else max(1, len(job.pairs) or 1)
    planned = cost_usd(planning_tokens(system) + planning_tokens(user), output_allowance * units, rate)
    if rate is None or planned is None:
        set_run_status(conn, row["id"], "paused", "No price is stored for this model, so the call was not sent.", validation=validation)
        return "paused"
    if spent_usd(conn) + planned > float(config["max_spend_usd"]):
        set_run_status(conn, row["id"], "paused", "The next call would exceed the configured spend limit.", validation=validation)
        return "paused"
    fresh = load_run(conn, row["id"], validation=validation)
    if fresh["status"] != "running":
        return "idle"
    caller = transport or OpenAIJudge(timeout=float(config["request_timeout_seconds"]))
    schema = (
        correctness_response_schema(meta["ids"])
        if meta["schema"] == "correctness"
        else pair_response_schema(meta["ids"])
    )
    schema_name = "medgemma_correctness" if meta["schema"] == "correctness" else "medgemma_pairs"
    try:
        completion = caller.complete(
            model=row["model"],
            system=system,
            user=user,
            schema_name=schema_name,
            schema=schema,
            temperature=float(config["temperature"]),
            max_output_tokens=int(config["max_output_tokens"]),
        )
        payload = parse_json(completion.text)
        _store_success(conn, row, validation, job, meta, payload, completion, rate)
        return "worked"
    except (InvalidJudgeOutput, JudgeAPIError) as exc:
        _store_failure(conn, row, validation, job, exc, rate)
        if isinstance(exc, JudgeAPIError) and not exc.retryable:
            set_run_status(conn, row["id"], "paused", redact(str(exc), load_api_key()), validation=validation)
        return "failed"


def _next(conn):
    row = conn.execute(
        "SELECT * FROM judge_runs WHERE status IN ('queued', 'running') ORDER BY id LIMIT 1"
    ).fetchone()
    if row is not None:
        return False, row
    row = conn.execute(
        "SELECT * FROM judge_validation_runs WHERE status IN ('queued', 'running') ORDER BY id LIMIT 1"
    ).fetchone()
    if row is not None:
        return True, row
    return None


def _next_job(conn, row, validation: bool):
    config = run_config(row)
    if validation:
        cases = [item["case_id"] for item in conn.execute("SELECT case_id FROM judge_reference_cases ORDER BY case_id")]
        done = {
            kind: done_validation_cases(conn, row["id"], kind)
            for kind in ("primary", "reversed", "repeat")
        }
        jobs = validation_jobs(cases, config, done)
        return jobs[0] if jobs else None
    done_responses = {kind: done_response_ids(conn, row["id"], kind) for kind in ("primary", "repeat")}
    done_pairs = {kind: done_pair_keys(conn, row["id"], kind) for kind in ("primary", "reversed", "repeat")}
    jobs = experiment_jobs(conn, row["experiment_id"], question_ids(row), config, done_responses, done_pairs)
    return jobs[0] if jobs else None


def _store_success(conn, row, validation, job, meta, payload, completion, rate) -> None:
    secret = load_api_key()
    raw = redact(completion.text, secret)
    call = {
        "run_id": None if validation else row["id"],
        "validation_run_id": row["id"] if validation else None,
        "job_key": job.job_key,
        "retry_epoch": int(row["retry_epoch"]),
        "kind": job.kind,
        "status": "ok",
        "model": row["model"],
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "estimated_cost_usd": cost_usd(completion.input_tokens, completion.output_tokens, rate),
        "latency_ms": completion.latency_ms,
        "error": None,
        "raw_json": raw,
        "secret": secret,
    }
    if job.kind == "correctness":
        parsed = validate_correctness_batch(payload, meta["ids"])
        _question, responses = _responses(conn, row, job)
        by_id = {str(item["id"]): item for item in responses}
        rows = []
        for item in parsed:
            source = by_id[item["response_id"]]
            rows.append(
                {
                    "question_row_id": job.question_row_id,
                    "inference_id": int(item["response_id"]),
                    "pass_kind": job.pass_kind,
                    "verdict": item["verdict"],
                    "factual_correctness": item["factual_correctness"],
                    "completeness": item["completeness"],
                    "reference_agreement": item["reference_agreement"],
                    "reasoning_quality": item["reasoning_quality"],
                    "unsupported_claims": [redact(claim, secret) for claim in item["unsupported_claims"]],
                    "contradicts_reference": item["contradicts_reference"],
                    "potentially_harmful": item["potentially_harmful"],
                    "explanation": redact(item["explanation"], secret),
                    "evidence": redact(item["evidence"], secret),
                    "deterministic_correct": source["correct"],
                    "deterministic_predicted": source["predicted"],
                    "raw_json": redact(json.dumps(item, ensure_ascii=False), secret),
                }
            )
        save_response_scores(conn, row, rows, call)
        return
    parsed = validate_pair_batch(payload, meta["ids"])
    if validation:
        shown = meta["shown_first"]
        rows = []
        for item in parsed:
            excerpt_a, excerpt_b = item["excerpt_a"], item["excerpt_b"]
            if shown == "b":
                excerpt_a, excerpt_b = item["excerpt_b"], item["excerpt_a"]
            rows.append(
                {
                    "case_id": job.case_id,
                    "pass_kind": job.pass_kind,
                    "shown_first": shown,
                    "similarity": item["similarity"],
                    "equivalence": item["equivalence"],
                    "contradiction": item["contradiction"],
                    "clinically_significant": item["clinically_significant_difference"],
                    "explanation": redact(item["explanation"], secret),
                    "excerpt_a": redact(excerpt_a, secret),
                    "excerpt_b": redact(excerpt_b, secret),
                    "raw_json": redact(json.dumps(item, ensure_ascii=False), secret),
                }
            )
        save_validation_results(conn, row["id"], rows, call)
        return
    rows = []
    for item in parsed:
        low, high = parse_pair_id(item["pair_id"])
        first = meta["shown_first"][item["pair_id"]]
        if first == low:
            excerpt_low, excerpt_high = item["excerpt_a"], item["excerpt_b"]
        else:
            excerpt_low, excerpt_high = item["excerpt_b"], item["excerpt_a"]
        rows.append(
            {
                "question_row_id": job.question_row_id,
                "inference_low_id": low,
                "inference_high_id": high,
                "pass_kind": job.pass_kind,
                "shown_first_id": first,
                "similarity": item["similarity"],
                "equivalence": item["equivalence"],
                "contradiction": item["contradiction"],
                "clinically_significant": item["clinically_significant_difference"],
                "same_conclusion": item["same_conclusion"],
                "different_words_same_meaning": item["different_words_same_meaning"],
                "different_facts": item["different_facts"],
                "different_numbers": item["different_numbers"],
                "different_anatomy": item["different_anatomy"],
                "different_severity": item["different_severity"],
                "different_uncertainty": item["different_uncertainty"],
                "omits_information": item["omits_information"],
                "explanation": redact(item["explanation"], secret),
                "excerpt_low": redact(excerpt_low, secret),
                "excerpt_high": redact(excerpt_high, secret),
                "raw_json": redact(json.dumps(item, ensure_ascii=False), secret),
            }
        )
    save_pairs(conn, row, rows, call)


def _store_failure(conn, row, validation, job, exc, rate) -> None:
    secret = load_api_key()
    record_call(
        conn,
        run_id=None if validation else row["id"],
        validation_run_id=row["id"] if validation else None,
        job_key=job.job_key,
        retry_epoch=int(row["retry_epoch"]),
        kind=job.kind,
        status="invalid" if isinstance(exc, InvalidJudgeOutput) else "error",
        model=row["model"],
        input_tokens=None,
        output_tokens=None,
        estimated_cost_usd=None,
        latency_ms=None,
        error=redact(str(exc), secret),
        raw_json=None,
        secret=secret,
    )
    conn.commit()


def _responses(conn, row, job):
    from judge.plan import load_question

    return load_question(conn, row["experiment_id"], job.question_row_id)


def run_progress(conn, row, validation: bool = False) -> dict:
    config = run_config(row)
    if validation:
        cases = [item["case_id"] for item in conn.execute("SELECT case_id FROM judge_reference_cases ORDER BY case_id")]
        jobs = validation_jobs(cases, config, {"primary": set(), "reversed": set(), "repeat": set()}, include_followups=True)
        done = {kind: done_validation_cases(conn, row["id"], kind) for kind in ("primary", "reversed", "repeat")}
        finished = sum(1 for job in jobs if job.case_id in done.get(job.pass_kind, set()))
    else:
        jobs = experiment_jobs(conn, row["experiment_id"], question_ids(row), config, include_followups=True)
        done_responses = {kind: done_response_ids(conn, row["id"], kind) for kind in ("primary", "repeat")}
        done_pairs = {kind: done_pair_keys(conn, row["id"], kind) for kind in ("primary", "reversed", "repeat")}
        finished = 0
        for job in jobs:
            if job.kind == "correctness" and all(item in done_responses.get(job.pass_kind, set()) for item in job.response_ids):
                finished += 1
            elif job.kind == "pairwise" and all(pair in done_pairs.get(job.pass_kind, set()) for pair in job.pairs):
                finished += 1
    return {"finished": finished, "total": len(jobs)}


def preview(conn, experiment_id: int, question_row_ids: list[int], config: dict, prices: dict) -> dict:
    jobs = experiment_jobs(conn, experiment_id, question_row_ids, config, include_followups=True)
    summary = estimate_jobs(conn, jobs, experiment_id, config, prices)
    summary["primary_pairs"] = sum(len(job.pairs) for job in jobs if job.kind == "pairwise" and job.pass_kind == "primary")
    summary["responses"] = sum(len(job.response_ids) for job in jobs if job.kind == "correctness" and job.pass_kind == "primary")
    return summary
