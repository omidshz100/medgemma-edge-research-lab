"""Background GPT judge. It never calls MedGemma."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from judge.runner import process_one
from judge.store import set_run_status
from storage.db import ROOT, connect, init_db

PID = ROOT / "data" / "judge.pid"
STOP = False


def _stop(signum, frame):
    global STOP
    STOP = True


def _pause_active(conn) -> None:
    for table, validation in (("judge_runs", False), ("judge_validation_runs", True)):
        row = conn.execute(f"SELECT id FROM {table} WHERE status='running' ORDER BY id LIMIT 1").fetchone()
        if row is not None:
            set_run_status(conn, row["id"], "paused", "Judge worker stopped. Stored judgments were kept.", validation=validation)


def worker_alive() -> bool:
    if not PID.exists():
        return False
    pid = PID.read_text().strip()
    return pid.isdigit() and Path(f"/proc/{pid}").exists()


_LOG_HANDLE = None


def start_worker() -> None:
    global _LOG_HANDLE
    import subprocess
    import sys

    if worker_alive():
        return
    log = ROOT / "logs" / "judge.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    _LOG_HANDLE = open(log, "a", encoding="utf-8")
    subprocess.Popen(
        [sys.executable, "-m", "judge.worker"],
        cwd=str(ROOT),
        stdout=_LOG_HANDLE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    PID.parent.mkdir(parents=True, exist_ok=True)
    PID.write_text(str(os.getpid()))
    conn = connect()
    init_db(conn)
    try:
        while not STOP:
            try:
                result = process_one(conn)
            except Exception as exc:
                print(f"judge worker error: {type(exc).__name__}", flush=True)
                time.sleep(2)
                continue
            if result == "idle":
                time.sleep(2)
            elif result == "failed":
                time.sleep(2)
            elif result == "paused":
                time.sleep(2)
    finally:
        _pause_active(conn)
        if PID.exists() and PID.read_text().strip() == str(os.getpid()):
            PID.unlink()


if __name__ == "__main__":
    main()
