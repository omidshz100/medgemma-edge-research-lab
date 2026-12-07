"""OpenAI Responses API client. The key stays in this process."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from judge.settings import load_api_key, redact


class JudgeAPIError(Exception):
    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class JudgeCompletion:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    status: str


def _usage(response) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    if isinstance(usage, dict):
        return usage.get("input_tokens", usage.get("prompt_tokens")), usage.get(
            "output_tokens", usage.get("completion_tokens")
        )
    incoming = getattr(usage, "input_tokens", None)
    if incoming is None:
        incoming = getattr(usage, "prompt_tokens", None)
    outgoing = getattr(usage, "output_tokens", None)
    if outgoing is None:
        outgoing = getattr(usage, "completion_tokens", None)
    return incoming, outgoing


def _token_or_none(value) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class OpenAIJudge:
    def __init__(self, api_key: str | None = None, timeout: float = 120):
        self.api_key = api_key if api_key is not None else load_api_key()
        self.timeout = timeout

    def _client(self):
        if not self.api_key:
            raise JudgeAPIError("No OpenAI API key is stored.", retryable=False)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise JudgeAPIError("The openai package is not installed.", retryable=False) from exc
        return OpenAI(api_key=self.api_key, timeout=self.timeout, max_retries=0)

    def list_models(self) -> list[str]:
        try:
            page = self._client().models.list()
        except Exception as exc:
            raise _classify(exc, self.api_key) from exc
        names = []
        for item in page:
            name = getattr(item, "id", None) or (item.get("id") if isinstance(item, dict) else None)
            if not name:
                continue
            lowered = name.lower()
            if lowered.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")) and not any(
                token in lowered for token in ("embedding", "whisper", "tts", "dall-e", "moderation", "transcribe", "image")
            ):
                names.append(name)
        return sorted(set(names))

    def complete(self, *, model: str, system: str, user: str, schema_name: str, schema: dict, temperature: float, max_output_tokens: int) -> JudgeCompletion:
        started = time.perf_counter()
        payload = {
            "model": model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        try:
            response = responses_create(self._client(), payload)
        except Exception as exc:
            raise _classify(exc, self.api_key) from exc
        text = getattr(response, "output_text", None) or ""
        status = str(getattr(response, "status", "") or "")
        if not text.strip():
            raise JudgeAPIError(redact(f"The model returned no JSON. Status: {status}", self.api_key), retryable=True)
        incoming, outgoing = _usage(response)
        return JudgeCompletion(
            text=text,
            input_tokens=_token_or_none(incoming),
            output_tokens=_token_or_none(outgoing),
            latency_ms=(time.perf_counter() - started) * 1000,
            status=status or "completed",
        )


def _temperature_rejected(exc: Exception) -> bool:
    message = str(exc).lower()
    return "unsupported parameter" in message and "temperature" in message


def responses_create(client, payload: dict):
    """Send one Responses request. Some models reject temperature, so that call is repeated without it."""
    try:
        return client.responses.create(**payload)
    except Exception as exc:
        if "temperature" not in payload or not _temperature_rejected(exc):
            raise
        reduced = dict(payload)
        reduced.pop("temperature", None)
        return client.responses.create(**reduced)


def _classify(exc: Exception, secret: str | None) -> JudgeAPIError:
    name = exc.__class__.__name__
    retryable = name in {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError", "APIError"}
    if name in {"AuthenticationError", "PermissionDeniedError"}:
        retryable = False
    if name == "BadRequestError":
        retryable = False
    return JudgeAPIError(redact(str(exc), secret), retryable=retryable)


def parse_json(text: str) -> dict:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeAPIError("The model returned JSON that could not be parsed.", retryable=True) from exc
    if not isinstance(payload, dict):
        raise JudgeAPIError("The model JSON was not an object.", retryable=True)
    return payload
