"""Work items for a judge run. Counts follow the stored responses, not a fixed 10."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from judge.pairs import choose_subset, chunked, presentation, repeat_count, unordered_pairs, validation_side
from judge.pricing import cost_usd, lookup_price, planning_tokens
from judge.prompts import PROMPT_VERSION, RUBRIC_VERSION, correctness_prompt, pairwise_prompt, validation_prompt
from storage.db import json_loads


@dataclass
class Job:
    kind: str
    pass_kind: str
    question_row_id: int | None = None
    case_id: str | None = None
    response_ids: list[int] = field(default_factory=list)
    pairs: list[tuple[int, int]] = field(default_factory=list)
    job_key: str = ""


def load_question(conn, experiment_id: int, question_row_id: int) -> tuple[dict, list[dict]]:
    question = conn.execute("SELECT * FROM questions WHERE id=?", (question_row_id,)).fetchone()
    if question is None:
        raise ValueError(f"question {question_row_id} is not stored")
    inferences = conn.execute(
        """
        SELECT * FROM inferences
        WHERE experiment_id=? AND question_row_id=? AND error IS NULL
          AND raw_response IS NOT NULL AND raw_response != ''
        ORDER BY repetition, id
        """,
        (experiment_id, question_row_id),
    ).fetchall()
    payload = dict(question)
    meta = json_loads(payload.get("metadata"), {})
    payload["reference_rationale"] = meta.get("explanation") or ""
    return payload, [dict(row) for row in inferences]


def question_jobs(response_ids: list[int], config: dict, question_row_id: int, done_responses: dict[str, set[int]], done_pairs: dict[str, set[tuple[int, int]]], include_followups: bool = False) -> list[Job]:
    seed = int(config["seed"])
    jobs: list[Job] = []
    missing_responses = [item for item in response_ids if item not in done_responses.get("primary", set())]
    for batch in chunked(missing_responses, int(config["correctness_batch_size"])):
        jobs.append(
            Job(
                kind="correctness",
                pass_kind="primary",
                question_row_id=question_row_id,
                response_ids=batch,
                job_key=f"correctness:primary:{question_row_id}:" + ",".join(map(str, batch)),
            )
        )
    pairs = unordered_pairs(response_ids)
    missing_pairs = [pair for pair in pairs if pair not in done_pairs.get("primary", set())]
    for batch in chunked(missing_pairs, int(config["pair_batch_size"])):
        jobs.append(
            Job(
                kind="pairwise",
                pass_kind="primary",
                question_row_id=question_row_id,
                pairs=batch,
                job_key=f"pairwise:primary:{question_row_id}:" + ",".join(f"{a}-{b}" for a, b in batch),
            )
        )
    # Follow-up passes are part of the cost preview immediately.
    # The worker sends them only after the primary pairs are stored.
    if include_followups or not missing_pairs:
        bias = choose_subset(pairs, int(config.get("position_bias_pairs") or 0), seed, f"bias:{question_row_id}")
        missing_bias = [pair for pair in bias if pair not in done_pairs.get("reversed", set())]
        for batch in chunked(missing_bias, int(config["pair_batch_size"])):
            jobs.append(
                Job(
                    kind="pairwise",
                    pass_kind="reversed",
                    question_row_id=question_row_id,
                    pairs=batch,
                    job_key=f"pairwise:reversed:{question_row_id}:" + ",".join(f"{a}-{b}" for a, b in batch),
                )
            )
        repeated = choose_subset(pairs, repeat_count(len(pairs), float(config.get("judge_repeat_fraction") or 0)), seed, f"repeat-pair:{question_row_id}")
        missing_repeats = [pair for pair in repeated if pair not in done_pairs.get("repeat", set())]
        for batch in chunked(missing_repeats, int(config["pair_batch_size"])):
            jobs.append(
                Job(
                    kind="pairwise",
                    pass_kind="repeat",
                    question_row_id=question_row_id,
                    pairs=batch,
                    job_key=f"pairwise:repeat:{question_row_id}:" + ",".join(f"{a}-{b}" for a, b in batch),
                )
            )
    if include_followups or not missing_responses:
        repeated_ids = choose_subset([(item, item) for item in response_ids], repeat_count(len(response_ids), float(config.get("judge_repeat_fraction") or 0)), seed, f"repeat-response:{question_row_id}")
        # choose_subset returns tuples. For responses the tuple is (id, id).
        wanted = [pair[0] for pair in repeated_ids]
        missing = [item for item in wanted if item not in done_responses.get("repeat", set())]
        for batch in chunked(missing, int(config["correctness_batch_size"])):
            jobs.append(
                Job(
                    kind="correctness",
                    pass_kind="repeat",
                    question_row_id=question_row_id,
                    response_ids=batch,
                    job_key=f"correctness:repeat:{question_row_id}:" + ",".join(map(str, batch)),
                )
            )
    return jobs


def validation_jobs(case_ids: list[str], config: dict, done: dict[str, set[str]], include_followups: bool = False) -> list[Job]:
    jobs = []
    missing = [case_id for case_id in case_ids if case_id not in done.get("primary", set())]
    for case_id in missing:
        jobs.append(Job(kind="validation", pass_kind="primary", case_id=case_id, job_key=f"validation:primary:{case_id}"))
    if (include_followups or not missing) and config.get("validation_include_reversed", True):
        for case_id in case_ids:
            if case_id not in done.get("reversed", set()):
                jobs.append(Job(kind="validation", pass_kind="reversed", case_id=case_id, job_key=f"validation:reversed:{case_id}"))
    if (include_followups or not missing) and config.get("validation_include_repeat"):
        for case_id in case_ids:
            if case_id not in done.get("repeat", set()):
                jobs.append(Job(kind="validation", pass_kind="repeat", case_id=case_id, job_key=f"validation:repeat:{case_id}"))
    return jobs


def render_job(conn, experiment_id: int | None, job: Job, config: dict) -> tuple[str, str, dict]:
    seed = int(config["seed"])
    if job.kind == "validation":
        case = conn.execute("SELECT * FROM judge_reference_cases WHERE case_id=?", (job.case_id,)).fetchone()
        side = validation_side(job.case_id, seed, job.pass_kind)
        system, user = validation_prompt(dict(case), side)
        return system, user, {"schema": "pair", "ids": [job.case_id], "shown_first": side}
    question, responses = load_question(conn, experiment_id, job.question_row_id)
    by_id = {int(row["id"]): row for row in responses}
    if job.kind == "correctness":
        chosen = [by_id[item] for item in job.response_ids]
        system, user = correctness_prompt(question, chosen)
        return system, user, {"schema": "correctness", "ids": [str(item) for item in job.response_ids]}
    rendered = []
    shown = {}
    for low, high in job.pairs:
        first = presentation(low, high, seed, job.question_row_id, job.pass_kind)
        second = high if first == low else low
        shown[f"{low}-{high}"] = first
        rendered.append(
            {
                "pair_id": f"{low}-{high}",
                "response_a_id": first,
                "response_a": by_id[first]["raw_response"],
                "response_b_id": second,
                "response_b": by_id[second]["raw_response"],
            }
        )
    system, user = pairwise_prompt(question, rendered)
    return system, user, {"schema": "pair", "ids": [row["pair_id"] for row in rendered], "shown_first": shown}


def supported_versions(config: dict) -> str | None:
    if config.get("prompt_version") != PROMPT_VERSION or config.get("rubric_version") != RUBRIC_VERSION:
        return "The stored judge prompt or rubric version is not the version implemented in this build."
    return None


def estimate_jobs(conn, jobs: list[Job], experiment_id: int | None, config: dict, prices: dict) -> dict:
    rate = config.get("price_rate") or lookup_price(config.get("model") or "", prices, config.get("price_overrides"))
    input_tokens = 0
    output_tokens = 0
    per_response = int(config["planning_output_tokens_per_response"])
    per_pair = int(config["planning_output_tokens_per_pair"])
    for job in jobs:
        system, user, _meta = render_job(conn, experiment_id, job, config)
        input_tokens += planning_tokens(system) + planning_tokens(user)
        if job.kind == "correctness":
            output_tokens += per_response * max(1, len(job.response_ids))
        else:
            output_tokens += per_pair * max(1, len(job.pairs) or 1)
    cost = cost_usd(input_tokens, output_tokens, rate)
    return {
        "calls": len(jobs),
        "planning_input_tokens": input_tokens,
        "planning_output_tokens": output_tokens,
        "estimate_usd": cost,
        "price": rate,
        "prompt_version": PROMPT_VERSION,
        "rubric_version": RUBRIC_VERSION,
    }


def experiment_jobs(conn, experiment_id: int, question_row_ids: list[int], config: dict, done_responses=None, done_pairs=None, include_followups: bool = False) -> list[Job]:
    done_responses = done_responses or {"primary": set(), "repeat": set()}
    done_pairs = done_pairs or {"primary": set(), "reversed": set(), "repeat": set()}
    jobs = []
    for question_row_id in question_row_ids:
        _question, responses = load_question(conn, experiment_id, question_row_id)
        ids = [int(row["id"]) for row in responses]
        jobs.extend(question_jobs(ids, config, question_row_id, done_responses, done_pairs, include_followups=include_followups))
    return jobs


def freeze_config(settings: dict, prices: dict) -> dict:
    config = dict(settings)
    config["prompt_version"] = PROMPT_VERSION
    config["rubric_version"] = RUBRIC_VERSION
    config["price_rate"] = lookup_price(settings.get("model") or "", prices, settings.get("price_overrides"))
    config.pop("api_key", None)
    return config


def dumps_question_ids(question_row_ids: list[int]) -> str:
    return json.dumps([int(item) for item in question_row_ids])
