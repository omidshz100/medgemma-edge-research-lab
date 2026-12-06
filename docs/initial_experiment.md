# Initial experiment

Completed run `initial-medmcqa-10x10-t0.7`, experiment id 1, status `completed`. This is a research measurement on 10 validation questions. It is not a clinical evaluation, and no specialty clears the research screen of 30 questions.

## Setup

- Model: Google MedGemma 1.5 4B IT, Unsloth GGUF `medgemma-1.5-4b-it-Q4_K_M.gguf`.
- SHA-256: `b31becdf4f39561800505514cce67681604fe449d04dd35c8c92fd7848c6d7bd`. This matches the Git LFS oid. The Hugging Face HTTP etag is the Xet hash, not this SHA-256.
- llama.cpp: version 1.1.1-dev, commit `7258196bf3df9cd7d78e8a00111f5412cf8c55da`, CUDA for compute capability 8.7, `GGML_CUDA_NO_VMM=ON`.
- Server: `127.0.0.1:8080`, 99 GPU layers, context 4096, batch 512, micro-batch 256, 4 threads, flash attention on, K and V cache `q8_0`.
- Dataset: MedMCQA validation, Apache-2.0. Selection was the first 10 question ids in lexicographic order, fixed before inference.
- Decoding: temperature 0.7, top-p 0.95, top-k 64, repetition penalty 1.0, maximum 256 output tokens.
- Seeds, in repetition order: 1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061.
- Template: `medmcqa_mcq_v1`. Ground truth was not placed in the prompt.
- Execution: 100 sequential requests. 0 request errors. 0 unparsed answers.

Question ids:

- `0009b2fd-7e72-4ed0-b486-92ccb24e43f3`
- `004aab8b-a6e3-408f-a255-6824b132d97c`
- `00667233-3ef5-4759-bac2-850f41c6cdfc`
- `006fea5f-8d1c-489b-9ea6-1028a64484ab`
- `007d53f1-6364-4482-b62e-5b51134a222c`
- `00a9d0ce-1638-4a3d-98a6-59e99938c5db`
- `00aa1776-c20f-40c5-9412-11932a24f9bf`
- `00b083b3-b213-4b45-bbc4-301c4156576c`
- `00b68a41-476c-4506-9961-35e03dd44243`
- `00eaa1c4-c041-4172-ab04-51205c84410f`

## Scores

Scores are the unweighted mean across the 10 questions. Each question is one case. The 10 generations are not 10 patients. The 95% intervals are percentile bootstrap intervals of that question mean, 2000 resamples, NumPy seed 20251205.

| Measure | Value |
| --- | --- |
| Accuracy | 0.33 (33 of 100 responses matched the option letter) |
| Accuracy 95% interval | 0.10 to 0.59 |
| Incorrect response rate | 0.67 |
| Invalid response rate | 0.00 |
| Consistency (majority-answer agreement) | 0.90 |
| Consistency 95% interval | 0.82 to 0.98 |
| Pairwise agreement | 0.84 |
| Majority-vote accuracy | 0.30 (3 of 10 questions) |
| All-runs-correct rate | 0.20 (2 of 10 questions) |

High consistency is not reliability. Five questions were consistently incorrect: the same wrong letter on every run, or a wrong majority with no correct runs. Two questions were consistently correct (`Biochemistry` and `Medicine`, one question each). Three questions were inconsistent. The stored MedMCQA subject names were Forensic Medicine, Dental, Social & Preventive Medicine, Biochemistry, Microbiology, Pharmacology, Medicine, and Gynaecology & Obstetrics. Several of those names appear on only one question. Those rows are sample-size notes, not specialty findings.

## Speed and hardware

Inference-level latency mean was 5612 ms (minimum 993 ms, maximum 13474 ms). Mean generation speed was 19.42 tokens per second (18.92 to 19.62). Mean prompt speed was 71.57 tokens per second.

Token counts were stored for 92 of 100 requests, after `stream_options.include_usage` was enabled. On those 92, mean input length was 109.6 tokens and mean output length was 105.8 tokens (17 to 256). The first 8 requests have generation speed but null token counts.

The recorded RAM peak was 6211 MB used. The lowest available RAM on a stored sample was 1210 MB. Swap on the post-request samples was 51.8 to 70 MB. Post-request GPU temperature averaged 62.9 °C (maximum 64.8 °C) and CPU temperature averaged 60.4 °C (maximum 62.2 °C). Post-request input power averaged 6715 mW (5882 to 6994 mW).

Every stored GPU-utilization sample is 0%. Those samples are taken after the request has returned, so they do not measure utilization during generation. A separate completion, sampled with tegrastats while tokens were being produced, showed `GR3D_FREQ` 99% and input power 13303 mW. The experiment binary is the CUDA build. Thermal throttling was stored as null on every row: this board's tegrastats line did not include a throttle flag.

The server reports this GGUF as text input and text output. No image projector was loaded.
