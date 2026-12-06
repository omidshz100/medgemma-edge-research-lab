# Limitations

- This is a research prototype. It is not a clinically validated device, and no task is marked clinically safe.
- MemTotal is 7.25 GiB. A 4-bit 4B model plus KV cache, Cursor, and the dashboard share that pool. Q8 and long contexts may not fit. The lab does not load two quantizations at once.
- The GGUF file is a third-party conversion of the official MedGemma weights. Behavior can differ from the Google checkpoint.
- Image understanding is not enabled. The multimodal projector is not loaded.
- MedMCQA subjects are exam subjects. Many clinical specialties are absent. Missing subject values were not filled in.
- Public exam questions may have been in pretraining data. That contamination risk is not measured here.
- Automatic scores cover option letters only. Free-text similarity is not a medical judgment.
- The bootstrap interval is wide when a category has few questions. The default screen asks for 30 questions before a category is highlighted.
- Thermal throttling is not reported by tegrastats on this board, so the dashboard does not invent a throttle flag.
- Ollama and Docker were still installed from earlier work. They use some RAM. They are not part of this experiment.
- For this GGUF file the Hugging Face HTTP etag is the Xet hash, not the SHA-256. The recorded checksum is the Git LFS oid, which matched the local SHA-256.
- GPT can judge stored responses only after an API key, a selected model, a price, and an explicit approval. It is not a medical authority. The similarity rubric is not calibrated. The reference cases are authored examples, not a human-rater study, so human agreement is empty. No live judge scores have been produced until that approved call is stored.
- OpenAI list prices in `configs/openai_prices.json` are a dated planning table for standard short context. They are not an invoice. A model without a price is not sent.
