# Methodology

## Question

Which medical tasks, request types, and specialties does MedGemma 1.5 4B answer accurately, consistently, and within the memory and thermal limits of this Jetson?

## Model

- Official model: `google/medgemma-1.5-4b-it`
- GGUF conversion: `unsloth/medgemma-1.5-4b-it-GGUF`
- Card license name: health-ai-developer-foundations
- Base model declared by the GGUF repository: `google/medgemma-1.5-4b-it`
- The GGUF file is a community quantization, not a file published by Google
- First runtime file: `medgemma-1.5-4b-it-Q4_K_M.gguf` (2,489,894,976 bytes)
- Other published files, not loaded together with Q4: Q5_K_M (2,829,699,136 bytes), Q6_K (3,190,741,056 bytes), Q8_0 (4,130,403,136 bytes)
- A separate `mmproj` file exists for images. It is not loaded. Image tasks stay out of scope until a local image run is actually verified.
- The SHA-256 of the downloaded Q4 file is written to `configs/model_sha256.txt` by `scripts/download_model.sh` after the bytes are on disk.

## Inference

llama.cpp `llama-server` with CUDA for compute capability 8.7. One model is loaded. Requests are sequential. Each request is a single user message with no prior answers. Decoding settings stay fixed inside one experiment. Temperature 0 is a deterministic baseline and is not the only consistency condition. The planned temperatures are 0.0, 0.3, 0.7, and 1.0, in separate experiments.

Seeds are the first primes at or above 1009, listed in `configs/seeds.json`. Repetition i uses seed i from that list.

## Scoring

Option items are correct only when the parsed letter equals the stored ground truth. A missing or conflicting parse is invalid and not correct. Consistency is majority-answer agreement across the runs of that question. Pairwise agreement is the fraction of run pairs that share a label. All-runs-correct requires every run to be correct. Majority-vote accuracy asks whether the unique majority label equals the ground truth. Ties have no majority.

Text overlap (token F1, ROUGE-L, Jaccard, term-frequency cosine) is reported as surface similarity. It is not medical correctness. Tasks without an automatic key use the human-review table.

## Statistics

Means are unweighted across questions. A bootstrap percentile interval resamples questions. Repeated generations are aggregated first, so they are not treated as extra patients. Paired configuration comparisons use a Wilcoxon signed-rank test on per-question scores when at least five questions overlap. Validation data can be used to choose a prompt or a runtime setting. A later held-out split has not been scored. Categories with a small sample, below the research screen of 30 questions, are shown with their sample size and are not treated as stable findings.

## GPT judge

An optional OpenAI judge can score stored responses after a separate approval step. It does not replace letter accuracy, it does not rewrite MedGemma output, and its similarity score is not a probability. The pair counts, rubric, and aggregation formulas are in `docs/gpt_judge.md`. No judge scores are reported until a real API call has been stored.

## Screening

`configs/thresholds.json` holds research filters for sample size, accuracy, consistency, all-runs-correct rate, invalid rate, and latency. Passing a filter is not clinical acceptance.

## Hardware

Each request records latency, time to first token when the stream provides it, token counts and speeds when llama-server returns them, and RAM from `/proc/meminfo`. GPU utilization, power, and tegrastats temperatures are recorded when tegrastats prints them. Missing fields stay null. The worker pauses if available RAM falls below 500 MB, swap use exceeds 2 GB, or a CPU or GPU temperature reading reaches 85 C.
