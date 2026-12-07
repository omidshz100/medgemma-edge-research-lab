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
