import asyncio
import secrets

import httpx2 as httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from lab_mcp.tunnel_auth import StaticBearerMiddleware, read_tunnel_header


def test_private_file(tmp_path):
    path = tmp_path / "header"
    value = ("Bearer " + secrets.token_urlsafe(32)).encode()
    path.write_bytes(value)
    path.chmod(0o600)
    assert read_tunnel_header(path) == value
    path.chmod(0o644)
    with pytest.raises(ValueError):
        read_tunnel_header(path)
    path.chmod(0o600)
    path.write_bytes(b"Bearer weak")
    with pytest.raises(ValueError):
        read_tunnel_header(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_tunnel_header(path)


def test_header_gate():
    token = ("Bearer " + secrets.token_urlsafe(32)).encode()

    async def endpoint(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[Route("/mcp", endpoint, methods=["GET", "POST", "DELETE"]), Route("/health", endpoint)])
    app.add_middleware(StaticBearerMiddleware, authorization=token)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            assert (await client.get("/health")).status_code == 200
            for method in ("GET", "POST", "DELETE"):
                assert (await client.request(method, "/mcp")).status_code == 401
                assert (await client.request(method, "/mcp", headers={"Authorization": "Bearer wrong"})).status_code == 401
                assert (await client.request(method, "/mcp", headers={"Authorization": token.decode()})).status_code == 200
            assert (await client.post("/mcp", headers=[("Authorization", token.decode()), ("Authorization", token.decode())])).status_code == 401
            assert (await client.get("/.well-known/oauth-authorization-server", headers={"Authorization": token.decode()})).status_code == 404

    asyncio.run(run())


def test_static_lab_mcp(tmp_path, monkeypatch):
    from lab_mcp import server
    path = tmp_path / "header"
    token = "Bearer " + secrets.token_urlsafe(32)
    path.write_text(token)
    path.chmod(0o600)
    monkeypatch.setattr(server, "TUNNEL_HEADER_PATH", path)
    cfg = {"host": "127.0.0.1", "port": 8765, "public_base_url": "", "auth_mode": "static"}
    server.configure(tmp_path / "test.sqlite", cfg)
    app = server.build_app()

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}
                headers = {"Accept": "application/json, text/event-stream", "Authorization": token}
                assert (await client.post("/mcp", json=request)).status_code == 401
                assert (await client.post("/mcp", json=request, headers=headers)).status_code == 200
                listed = await client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                assert listed.status_code == 200
                tools = listed.json()["result"]["tools"]
                assert any(t["name"] == "submit_judgment" and not t["annotations"]["readOnlyHint"] for t in tools)
                for endpoint in ("/.well-known/oauth-authorization-server", "/register", "/consent"):
                    assert (await client.get(endpoint, headers=headers)).status_code == 404

    asyncio.run(run())
    with pytest.raises(ValueError):
        server.configure(tmp_path / "test.sqlite", dict(cfg, public_base_url="https://example.com"))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        server.configure(tmp_path / "test.sqlite", cfg)
