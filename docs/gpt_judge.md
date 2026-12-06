# GPT judge

GPT is an external judge for stored MedGemma responses. It is not the model under study. MedGemma still runs only on this Jetson, and a judge run does not change `inferences.raw_response`, `inferences.predicted`, or `inferences.correct`.

No API call is made until the dashboard has a stored key, a selected model, a price, a spend limit, and an explicit approval for that run. The live one-question MedMCQA judge call is waiting for that approval. This document does not contain invented judge scores.

## What is sent

For each selected question the worker reads the stored prompt, options, reference answer, reference rationale when the dataset has one, and the stored MedGemma responses. Pairwise similarity prompts include the question and the responses. They omit the reference answer so similarity is not "both match the key." Correctness prompts include the reference. Multiple-choice letter accuracy stays the deterministic metric. The judge is told not to replace that letter.

The number of responses is whatever was stored. For `n` responses the primary comparison has `n(n-1)/2` unordered pairs. Ten responses produce 45 pairs. A response is not compared with itself, and those diagonal cells are excluded from every aggregate.

## Semantic similarity

Rubric version `semantic_similarity_v1`:

| Score | Meaning |
| --- | --- |
| 100 | Fully equivalent medical meaning |
| 90–99 | Same conclusion, minor nonessential differences |
| 70–89 | Mostly equivalent, with some meaningful differences |
| 40–69 | Partial agreement with important differences |
| 1–39 | Substantially different medical conclusions |
| 0 | Directly contradictory core conclusions |

The score is an ordinal research rating. It is not a calibrated probability.

For one question, let the primary pair scores be `s_1 ... s_m` with `m = n(n-1)/2`.

- Mean: `s_bar = (1/m) * sum s_i`
- Median: the middle score, or the average of the two middle scores when `m` is even
- Minimum: `min s_i`
- Standard deviation: the sample standard deviation used elsewhere in this lab, with divisor `m-1` when `m > 1`, and 0 when `m = 1`

Semantic consistency is the fraction of primary pairs whose equivalence is `EQUIVALENT` or `MOSTLY_EQUIVALENT` and whose contradiction flag is false. Contradiction rate is the fraction of primary pairs with the contradiction flag set. These are not combined into a weighted reliability score.

Across questions, the reported mean is the unweighted mean of the per-question values. The confidence interval is the same question bootstrap used for MedGemma accuracy (`evaluation.stats.bootstrap_mean_ci`).

## Correctness

Each stored response receives one verdict: `CORRECT`, `PARTIALLY_CORRECT`, `INCORRECT`, `UNVERIFIED`, or `INVALID`. `UNVERIFIED` means the judge did not have enough evidence. For multiple-choice items, the letter comparison remains primary. The verdict is an additional reading of the response text. Open-ended items keep reference agreement separate from that verdict.

Letter-versus-verdict counts are a comparison table. They do not overwrite either source.

## Flags

A question can carry more than one flag:

- consistently correct: deterministic accuracy is 1
- consistently incorrect: deterministic accuracy is 0
- semantically inconsistent: semantic consistency is below 0.8
- medically contradictory: at least one contradictory primary pair
- insufficiently verified: at least one `UNVERIFIED` verdict

High similarity is not treated as reliability.

## Judge validation

`judge/reference_cases.json` holds authored pairs for equivalent statements, synonyms, opposite effects, negation, a wrong dose, equivalent units, missing information, contradictory conclusions, an anatomical discrepancy, incorrect reasoning, and an unverifiable claim. `label_source` is `authored_reference_case`. These are not human-rater labels and not patient records.

When a validation run has stored primary results, the dashboard computes, and only then:

- Per-class precision, recall, and F1. The predicted class is `contradictory` if the contradiction flag is set or the equivalence is `CONTRADICTORY`, `unverifiable` if the equivalence is `UNVERIFIABLE`, `equivalent` for `EQUIVALENT` or `MOSTLY_EQUIVALENT`, and `different` otherwise.
- False acceptance rate: cases whose gold label is not `equivalent` but the prediction is `equivalent`, divided by the number of cases that are not gold-equivalent.
- False rejection rate: gold-equivalent cases predicted as something else, divided by the number of gold-equivalent cases.
- Reference-case agreement: exact class match divided by the number of scored cases.
- Human agreement: null, with the note that no human-rater labels are stored.
- Score-in-band: the fraction of scored cases whose similarity falls inside the band written on the case, when a band exists.

Position bias is the mean absolute score difference between a primary judgment and the same pair with the two texts swapped. Judge repeat agreement is the same comparison between a primary judgment and a repeat judgment. Repeats keep the original presentation order. Reversed calls swap it. Both use the run seed so the order can be reconstructed. Empty comparisons stay null.

## Cost

`configs/openai_prices.json` copies standard short-context list prices retrieved on 2026-12-06 from the OpenAI pricing page. A model id uses the longest stored prefix plus a hyphen, or an exact override. If no price matches, the estimate is null and the call is not sent.

The preview input size is `max(1, characters // 4)` for the system text and the user text. The preview output size is the configured allowance times the number of responses or pairs in the call. The value stored after a call uses the token counts the API returned. If those counts are missing, the stored cost is null.

Spend is the sum of stored costs. The worker pauses instead of sending a call whose preview would pass `max_spend_usd`.

## Failure

Invalid JSON, a missing pair, an extra pair, or a score outside 0–100 is stored as a failed call. The missing score is not filled in. The same job is retried up to `max_retries` within a retry epoch. Resume starts a new epoch. Authentication and bad-request errors pause the run immediately.
