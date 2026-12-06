#!/usr/bin/env bash
# Download MedGemma 1.5 4B IT Q4_K_M GGUF from the public Unsloth conversion.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/models" "$ROOT/logs"
URL="https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF/resolve/main/medgemma-1.5-4b-it-Q4_K_M.gguf"
OUT="$ROOT/models/medgemma-1.5-4b-it-Q4_K_M.gguf"
LOG="$ROOT/logs/model-download.log"
exec > >(tee -a "$LOG") 2>&1
echo "DOWNLOAD_START $(date -Is)"
curl --http1.1 -L --fail --retry 20 --retry-all-errors --retry-delay 5 -C - -o "$OUT" "$URL"
# Git LFS oid from the model tree API on 2026-12-05. This is the file SHA-256.
# The HTTP etag is the Xet hash 6396a4808d2ad12dcfffb863f1593f3416796f2afaa098bdeed49d8742e29355, not the SHA-256.
EXPECTED_SHA256="b31becdf4f39561800505514cce67681604fe449d04dd35c8c92fd7848c6d7bd"
EXPECTED_BYTES="2489894976"
python3 - << PY
import hashlib, pathlib, sys
p = pathlib.Path("$OUT")
h = hashlib.sha256()
with p.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
digest = h.hexdigest()
size = p.stat().st_size
print("sha256", digest)
print("bytes", size)
expected = "$EXPECTED_SHA256"
if digest != expected or str(size) != "$EXPECTED_BYTES":
    print("INTEGRITY_FAIL")
    print("expected_sha256", expected)
    print("expected_bytes", "$EXPECTED_BYTES")
    sys.exit(1)
pathlib.Path("$ROOT/configs/model_sha256.txt").write_text(digest + "\n")
PY
echo "DOWNLOAD_DONE $(date -Is)"
