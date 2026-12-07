#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
for name in inference worker judge dashboard mcp; do
  pidfile="data/${name}.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name running pid $(cat "$pidfile")"
  else
    echo "$name stopped"
  fi
done
curl -fsS -m 3 http://127.0.0.1:8080/health && echo " health-ok" || echo "health-failed"
