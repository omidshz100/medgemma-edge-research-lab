#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ -f data/inference.pid ]; then
  pid="$(cat data/inference.pid)"
  kill "$pid" 2>/dev/null || true
  sleep 1
  kill -9 "$pid" 2>/dev/null || true
  rm -f data/inference.pid
fi
"$ROOT/.venv/bin/python" scripts/launch_inference.py
rm -f data/restart_required
echo "inference restart requested"
