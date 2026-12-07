# Models

The lab can record MedGemma 1.5 4B IT and MedGemma 2 E4B IT. Only one GGUF is loaded. The catalog is `configs/models.json`.

MedGemma 1.5 stays `google/medgemma-1.5-4b-it`, file `models/medgemma-1.5-4b-it-Q4_K_M.gguf`, quantization Q4_K_M. That file is not deleted when another model is considered.

MedGemma 2 is `google/medgemma-2-E4B-it`. The GGUF build is `ggml-org/medgemma-2-E4B-it-GGUF`, revision `4f44cb925ca052cb7152d759c0edfcfea68a6116`, file `medgemma-2-E4B-it-Q4_K_M.gguf`. The file size checked on 2026-12-07 is 5648984352 bytes. llama.cpp commit 7258196 contains the gemma4 architecture and is linked with CUDA.

That Q4_K_M file does not fit this Jetson. Shared memory total is 7599228 kB. With MedGemma 1.5 loaded, llama-server anonymous RSS was about 3639192 kB and MemAvailable was about 1326644 kB. Unloading the current server would leave less memory than the 5648984352 byte weight file plus a 1.5 GiB runtime and KV margin. The download is refused, and the model cannot be loaded. This is a hardware limit, not a successful MedGemma 2 run.

New playground answers and new experiments store the selected model id, version, repository, revision, GGUF filename, SHA-256 when it has been verified, quantization, llama.cpp version, context size, and the generation settings. Rows created before this change keep those fields empty. The dashboard shows them as unknown. The current server is not used to fill them in.

An experiment copies that identity into its config when it is queued. The worker pauses instead of generating if the loaded model is different. Results, Capability, and Reports can filter by the stored model id and quantization. Model comparison says whether two experiments used the same questions, seeds, and generation settings. Semantic agreement is shown only when a judgment was stored. The judge model remains separate.

The Models page can load MedGemma 1.5 and can unload it when no experiment is queued or running. It does not restart the MCP tunnel.

## Provenance review and deployment checks

Before queueing an experiment, load the selected model and apply the actual context size. The dashboard checks the running llama-server process arguments against the configuration and the catalog. Editing an unapplied model or context setting is not sufficient. The Playground stops saving new responses if the observed process changes during the run. The worker checks known locked identity fields, including context, file and engine version. The engine version is read from the binary when available rather than assumed.

The dashboard configuration page blocks its model changes and restart controls while an experiment is queued or running; use the Models page for model selection. These checks do not constitute an operating-system-wide process lock: do not run manual restart scripts or edit model files concurrently with generation.

An invalid multiple-choice prediction is not necessarily an incomplete response. The comparison page shows invalid predictions separately and leaves incomplete response rates unknown until measured. A matched comparison requires all listed configuration fields to be present and equal, including repeat penalty.

The existing Q4_K_M memory refusal is a conservative preflight estimate, not a measured failed inference. A smaller quantization is a separate model build requiring verified artifact metadata, compatibility and a fresh memory and inference test. Do not silently substitute it for Q4_K_M.

Acceptance on the Jetson: run the full regression suite; back up the SQLite database using its backup API before applying the migration; compare old experiment, response and judgment counts before and after; verify the currently loaded 1.5 model and its stored metadata; only then test a compatible second artifact. Do not restart the MCP tunnel or inference during an active run. Re-expose updated read-only MCP metadata tools after a separately approved MCP service restart.
