"""Run the ChatGPT MCP connector on 127.0.0.1. It does not load MedGemma."""

from __future__ import annotations

import uvicorn

from lab_mcp.config import load_config
from lab_mcp.server import build_app, configure
from storage.db import DB_PATH


def main() -> None:
    config = load_config()
    print(f"mcp auth mode {config['auth_mode']}", flush=True)
    configure(DB_PATH, config)
    app = build_app()
    uvicorn.run(app, host=config["host"], port=config["port"], log_level="info", access_log=False)


if __name__ == "__main__":
    main()
