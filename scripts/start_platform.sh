#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data logs
if [ ! -f configs/dashboard.secret ]; then
  "$ROOT/.venv/bin/python" - << 'PY'
import secrets
from pathlib import Path
path = Path("configs/dashboard.secret")
path.write_text(secrets.token_urlsafe(18) + "\n")
path.chmod(0o600)
print(path.read_text().strip())
PY
fi
if [ ! -f data/inference.pid ] || ! kill -0 "$(cat data/inference.pid)" 2>/dev/null; then
  "$ROOT/.venv/bin/python" scripts/launch_inference.py
fi
for _ in $(seq 1 180); do
  if curl -fsS -m 2 "http://127.0.0.1:8080/health" >/dev/null; then
    break
  fi
  sleep 2
done
curl -fsS -m 5 "http://127.0.0.1:8080/health" >/dev/null
if [ ! -f data/worker.pid ] || ! kill -0 "$(cat data/worker.pid)" 2>/dev/null; then
  nohup "$ROOT/.venv/bin/python" -m experiments.worker >>logs/worker.log 2>&1 &
  echo $! > data/worker.pid
fi
if [ ! -f data/judge.pid ] || ! kill -0 "$(cat data/judge.pid)" 2>/dev/null; then
  nohup "$ROOT/.venv/bin/python" -m judge.worker >>logs/judge.log 2>&1 &
  echo $! > data/judge.pid
fi
if [ ! -f data/dashboard.pid ] || ! kill -0 "$(cat data/dashboard.pid)" 2>/dev/null; then
  nohup "$ROOT/.venv/bin/streamlit" run app.py --server.address 0.0.0.0 --server.port 8501 >>logs/dashboard.log 2>&1 &
  echo $! > data/dashboard.pid
fi
IP="$(hostname -I | awk '{print $1}')"
echo "Dashboard: http://${IP}:8501"
echo "Password file: configs/dashboard.secret"
echo "Inference API is only on 127.0.0.1:8080"
