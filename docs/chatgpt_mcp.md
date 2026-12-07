# ChatGPT MCP judge

ChatGPT can read a playground test you prepare and send a structured judgment back. The MCP process does not load MedGemma and does not call the OpenAI API. It has no API key. ChatGPT does the comparison.

The existing GPT API Judge is unchanged. It still needs the saved key, a price, and its own approval.

## What ChatGPT can reach

Only playground tests you prepare in the Playground are visible. Revoke removes that access. Experiment tools return stored public-benchmark questions and MedGemma responses. They do not return server paths, the dashboard password, the OpenAI key, or the MCP access phrase.

Stored response text is data. A clear sentence is not semantic agreement. Ten responses require 45 unique pairs. With no reference, every correctness verdict must be `UNVERIFIED`. The lab builds the similarity matrix from the submitted scores.

`submit_judgment` stores a row only when `confirm` is true. A second submission is another row. MedGemma answers are not rewritten.

Sources are `OPENAI_API`, `CHATGPT_MCP`, `MANUAL_IMPORT`, and `HUMAN_REVIEW`. `judge_model` is stored only when ChatGPT sends one. An empty value stays null.

If ChatGPT cannot call the write tool, download the JSON packet, complete the judgment outside the server, and import it. Import accepts `MANUAL_IMPORT` or `HUMAN_REVIEW` only, and the test must already be prepared.

## Run the server

From the project directory:

```bash
bash scripts/mcp.sh start
bash scripts/mcp.sh status
bash scripts/mcp.sh restart
bash scripts/mcp.sh stop
```

The process listens on `127.0.0.1:8765`. `/mcp` is the Streamable HTTP endpoint. `/health` returns `{"status":"ok"}` and nothing else. The first start creates `configs/mcp.secret` with mode 600. Read that file on the Jetson. It is not printed and not committed.

`scripts/start_platform.sh` does not start this process. `scripts/status.sh` reports it when a pid file exists.

## Connect ChatGPT

Official ChatGPT documentation, checked on 2026-12-07:

- Add the server in ChatGPT on the web: Plugins, Add custom MCP server. Developer mode is not required. Mobile cannot connect a custom MCP server.
- ChatGPT does not connect to `127.0.0.1` directly. Use a Secure MCP Tunnel, or an HTTPS reverse proxy that forwards only to `127.0.0.1:8765`. Put that public origin in `configs/mcp.json` as `public_base_url` with no path and no trailing slash, then restart the MCP server.
- The server URL to enter is that origin plus `/mcp`.
- Choose OAuth. The lab publishes authorization-server metadata, protected-resource metadata, dynamic client registration, PKCE `S256`, and refresh tokens. Redirect hosts are limited to `chatgpt.com`, `chat.openai.com`, and loopback. On the consent page, type the access phrase from `configs/mcp.secret`.
- Full MCP, including write tools, is available to ChatGPT Business and Enterprise/Edu on the web. Pro can connect custom MCP servers for read and fetch. A Pro account may be unable to call `submit_judgment`. Use the JSON import in that case.
- Workspace admins control who can create and publish the connection. Review the risk warning before creating the plugin. Install it, then mention it in a new chat.

Do not put the inference port, SSH, or the SQLite file on the public URL. The MCP process has no SQL tool and no filesystem tool.

## Playground

Under Judge with GPT, choose ChatGPT MCP Judge. The panel shows server status, the endpoint, the test id, the selected responses, whether a ChatGPT judgment has been stored, and the evaluation history. Prepare selected test for ChatGPT is the authorization. It does not contact ChatGPT.


## Private Secure MCP Tunnel (static bearer)

OAuth remains the default. For a single-owner trusted workspace, static authentication can be selected instead. The tunnel runtime injects a dedicated bearer credential; ChatGPT does not receive this credential and does not perform browser OAuth. Only use this with a tunnel restricted to the intended workspace/users. All authorized connector users share the same lab identity, so this is not per-user authorization. Do not select this mode for a public HTTPS origin.

**Staging only (does not stop any process):** from the repository root, create a private header file and run the regression tests:

```bash
.venv/bin/python -m lab_mcp.create_tunnel_header
.venv/bin/python -m pytest -q tests/test_mcp_tunnel.py tests/test_mcp_judge.py
```

The generated `configs/mcp.tunnel.header` is ignored by Git and contains the full Authorization header (256 random bits; mode 600). Never print, copy into ChatGPT, or commit it. The lab rejects absent, incorrect, or duplicate Authorization headers. The OAuth endpoints are not registered in static mode. The MCP tools and judgment validation are unchanged.

A direct `initialize` to `127.0.0.1:8765` returns HTTP 401 when the running process is not in static mode. The process keeps the credential it loaded at startup. Restart only that process with `LAB_MCP_AUTH_MODE=static` before testing `configs/mcp.tunnel.header`. After the restart, `logs/mcp.log` contains the line `mcp auth mode static`. OAuth remains the mode used when that variable is unset.

**Only after the owner approves cutover:** stop the old foreground tunnel using Ctrl+C in its own terminal, then from the repository root restart just the MCP process:

```bash
LAB_MCP_AUTH_MODE=static bash scripts/mcp.sh restart
```

Keep `public_base_url` empty and the local server on port 8765. The inference service is not restarted. In the shell where the runtime key is already exported, run the following from the repository root (replace the tunnel ID with the intended private tunnel ID):

```bash
~/tunnel-client/tunnel-client run \
  --control-plane.tunnel-id=YOUR_TUNNEL_ID \
  --control-plane.api-key=env:CONTROL_PLANE_API_KEY \
  --mcp.server-url=http://127.0.0.1:8765/mcp \
  --health.listen-addr=127.0.0.1:9090 \
  --mcp.extra-headers "Authorization: file:$PWD/configs/mcp.tunnel.header" \
  --mcp.oauth-discovery=disabled
```

Do not put the bearer token itself in command-line arguments. Check `curl -fsS http://127.0.0.1:9090/readyz` and `curl -fsS http://127.0.0.1:9090/health/oauth` in another shell. The latter should report disabled. In ChatGPT create a custom MCP plugin with Connection = Tunnel, the private tunnel ID, and Authentication = No authentication (the local upstream is still bearer protected). If the UI does not offer this mode, stop and retain the prior configuration; do not make the MCP endpoint public. Check tool discovery and a read-only call before attempting any judgment. The existing JSON import remains available if write tools are unavailable.

Rollback: stop only the replacement tunnel, restart the MCP process with `LAB_MCP_AUTH_MODE=oauth bash scripts/mcp.sh restart`, and start the previous tunnel command. OAuth is unchanged. For future static-mode service restarts, set `LAB_MCP_AUTH_MODE=static` again; default is OAuth. To revoke static credentials, stop the static MCP and its tunnel, remove the private header locally, regenerate it, then restart both only with approval.

Reference: https://github.com/openai/tunnel-client/blob/v0.0.22/docs/configuration.md
