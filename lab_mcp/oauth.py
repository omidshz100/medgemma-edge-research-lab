"""Single-user OAuth for ChatGPT. The access phrase never leaves this machine except when typed into the consent page."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlparse

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from storage.db import connect, init_db, utcnow

from lab_mcp.config import read_secret

CODE_TTL = 600
ACCESS_TTL = 3600
REFRESH_TTL = 60 * 60 * 24 * 30
ALLOWED_HOSTS = {"chatgpt.com", "chat.openai.com", "127.0.0.1", "localhost"}


def redirect_allowed(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        return False
    if host in {"127.0.0.1", "localhost"}:
        return parsed.scheme in {"http", "https"}
    return parsed.scheme == "https"


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class LabOAuthProvider(OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]):
    def __init__(self, db_path, issuer: str, resource: str):
        self.db_path = db_path
        self.issuer = issuer.rstrip("/")
        self.resource = resource.rstrip("/")

    def _conn(self):
        conn = connect(self.db_path)
        init_db(conn)
        return conn

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT client_json FROM mcp_oauth_clients WHERE client_id=?", (client_id,)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return OAuthClientInformationFull.model_validate_json(row["client_json"])

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        uris = [str(item) for item in (client_info.redirect_uris or [])]
        if not uris or not all(redirect_allowed(item) for item in uris):
            raise RegistrationError("invalid_redirect_uri", "Redirect URI host is not allowed.")
        conn = self._conn()
        try:
            conn.execute(
                "INSERT INTO mcp_oauth_clients (client_id, client_json, created_at) VALUES (?,?,?)",
                (client_info.client_id, client_info.model_dump_json(), utcnow()),
            )
            conn.commit()
        finally:
            conn.close()

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        resource = (params.resource or self.resource).rstrip("/")
        if resource != self.resource:
            raise AuthorizeError("invalid_target", "The requested resource does not match this laboratory.")
        txn = secrets.token_urlsafe(24)
        payload = {
            "client_id": client.client_id,
            "state": params.state,
            "scopes": params.scopes or ["lab"],
            "code_challenge": params.code_challenge,
            "redirect_uri": str(params.redirect_uri),
            "redirect_uri_provided_explicitly": params.redirect_uri_provided_explicitly,
            "resource": self.resource,
        }
        conn = self._conn()
        try:
            conn.execute(
                "INSERT INTO mcp_oauth_transactions (txn, payload_json, created_at, expires_at) VALUES (?,?,?,?)",
                (txn, json.dumps(payload), utcnow(), time.time() + CODE_TTL),
            )
            conn.commit()
        finally:
            conn.close()
        return f"{self.issuer}/consent?txn={txn}"

    def consent(self, txn: str, phrase: str) -> str:
        try:
            secret = read_secret()
        except FileNotFoundError as exc:
            raise AuthorizeError("server_error", "The MCP access phrase is not configured.") from exc
        if not phrase or not hmac.compare_digest(phrase.strip(), secret):
            raise AuthorizeError("access_denied", "The access phrase was not accepted.")
        conn = self._conn()
        try:
            row = conn.execute("SELECT payload_json, expires_at FROM mcp_oauth_transactions WHERE txn=?", (txn,)).fetchone()
            if row is None or row["expires_at"] < time.time():
                raise AuthorizeError("invalid_request", "This authorization request has expired.")
            payload = json.loads(row["payload_json"])
            code = secrets.token_urlsafe(32)
            record = AuthorizationCode(
                code=code,
                scopes=payload["scopes"],
                expires_at=time.time() + CODE_TTL,
                client_id=payload["client_id"],
                code_challenge=payload["code_challenge"],
                redirect_uri=payload["redirect_uri"],
                redirect_uri_provided_explicitly=payload["redirect_uri_provided_explicitly"],
                resource=payload["resource"],
                subject="lab",
            )
            conn.execute("DELETE FROM mcp_oauth_transactions WHERE txn=?", (txn,))
            conn.execute(
                "INSERT INTO mcp_oauth_codes (code_hash, payload_json, expires_at, used) VALUES (?,?,?,0)",
                (_hash(code), record.model_dump_json(), record.expires_at),
            )
            conn.commit()
        finally:
            conn.close()
        return construct_redirect_uri(payload["redirect_uri"], code=code, state=payload["state"], iss=self.issuer)

    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> AuthorizationCode | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT payload_json, expires_at, used FROM mcp_oauth_codes WHERE code_hash=?",
                (_hash(authorization_code),),
            ).fetchone()
        finally:
            conn.close()
        if row is None or row["used"] or row["expires_at"] < time.time():
            return None
        code = AuthorizationCode.model_validate_json(row["payload_json"])
        if code.client_id != client.client_id:
            return None
        return code

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode) -> OAuthToken:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT used FROM mcp_oauth_codes WHERE code_hash=?",
                (_hash(authorization_code.code),),
            ).fetchone()
            if row is None or row["used"]:
                raise TokenError("invalid_grant", "The authorization code was already used.")
            conn.execute("UPDATE mcp_oauth_codes SET used=1 WHERE code_hash=?", (_hash(authorization_code.code),))
            token = self._issue(conn, client.client_id, authorization_code.scopes, authorization_code.resource)
            conn.commit()
        finally:
            conn.close()
        return token

    def _issue(self, conn, client_id: str, scopes: list[str], resource: str | None) -> OAuthToken:
        access = secrets.token_urlsafe(32)
        refresh = secrets.token_urlsafe(32)
        access_expires = int(time.time()) + ACCESS_TTL
        refresh_expires = int(time.time()) + REFRESH_TTL
        access_row = AccessToken(
            token=access,
            client_id=client_id,
            scopes=list(scopes),
            expires_at=access_expires,
            resource=resource,
            subject="lab",
        )
        refresh_row = RefreshToken(
            token=refresh,
            client_id=client_id,
            scopes=list(scopes),
            expires_at=refresh_expires,
            resource=resource,
            subject="lab",
        )
        conn.execute(
            "INSERT INTO mcp_oauth_tokens (token_hash, kind, payload_json, expires_at, revoked) VALUES (?,?,?,?,0)",
            (_hash(access), "access", access_row.model_dump_json(), access_expires),
        )
        conn.execute(
            "INSERT INTO mcp_oauth_tokens (token_hash, kind, payload_json, expires_at, revoked) VALUES (?,?,?,?,0)",
            (_hash(refresh), "refresh", refresh_row.model_dump_json(), refresh_expires),
        )
        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=ACCESS_TTL,
            scope=" ".join(scopes),
            refresh_token=refresh,
        )

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT payload_json, expires_at, revoked, kind FROM mcp_oauth_tokens WHERE token_hash=?",
                (_hash(refresh_token),),
            ).fetchone()
        finally:
            conn.close()
        if row is None or row["revoked"] or row["kind"] != "refresh" or row["expires_at"] < time.time():
            return None
        token = RefreshToken.model_validate_json(row["payload_json"])
        if token.client_id != client.client_id:
            return None
        return token

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]) -> OAuthToken:
        granted = scopes or refresh_token.scopes
        if any(item not in refresh_token.scopes for item in granted):
            raise TokenError("invalid_scope", "The refresh request asked for a scope that was not granted.")
        conn = self._conn()
        try:
            conn.execute("UPDATE mcp_oauth_tokens SET revoked=1 WHERE token_hash=?", (_hash(refresh_token.token),))
            token = self._issue(conn, client.client_id, granted, refresh_token.resource)
            conn.commit()
        finally:
            conn.close()
        return token

    async def load_access_token(self, token: str) -> AccessToken | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT payload_json, expires_at, revoked, kind FROM mcp_oauth_tokens WHERE token_hash=?",
                (_hash(token),),
            ).fetchone()
        finally:
            conn.close()
        if row is None or row["revoked"] or row["kind"] != "access" or row["expires_at"] < time.time():
            return None
        return AccessToken.model_validate_json(row["payload_json"])

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        conn = self._conn()
        try:
            conn.execute("UPDATE mcp_oauth_tokens SET revoked=1 WHERE token_hash=?", (_hash(token.token),))
            conn.commit()
        finally:
            conn.close()
