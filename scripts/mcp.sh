#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data logs
PIDFILE="data/mcp.pid"
PORT="$(.venv/bin/python -c 'import json; print(json.load(open("configs/mcp.json")).get("port", 8765))')"

stop_mcp() {
  if [ -f "$PIDFILE" ]; then
    pid="$(cat "$PIDFILE")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
  fi
}

start_mcp() {
  if [ ! -f configs/mcp.secret ]; then
    .venv/bin/python - << 'PY'
import secrets
from pathlib import Path
path = Path("configs/mcp.secret")
path.write_text(secrets.token_urlsafe(24) + "\n")
path.chmod(0o600)
PY
    echo "Created configs/mcp.secret. Read it on this Jetson. It is not printed here."
  fi
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "mcp already running pid $(cat "$PIDFILE")"
    return
  fi
  nohup .venv/bin/python -m lab_mcp >>logs/mcp.log 2>&1 &
  echo $! > "$PIDFILE"
  for _ in 1 2 3 4 5; do
    if curl -fsS -m 1 "http://127.0.0.1:${PORT}/health" >/dev/null; then
      break
    fi
    sleep 0.5
  done
  echo "mcp started pid $(cat "$PIDFILE") on 127.0.0.1:${PORT}"
}

status_mcp() {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "mcp running pid $(cat "$PIDFILE")"
  else
    echo "mcp stopped"
  fi
  curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" && echo " health-ok" || echo "health-failed"
}

case "${1:-status}" in
  start) start_mcp ;;
  stop) stop_mcp; echo "mcp stopped" ;;
  restart) stop_mcp; start_mcp ;;
  status) status_mcp ;;
  *) echo "Use start, stop, restart, or status"; exit 1 ;;
esac
