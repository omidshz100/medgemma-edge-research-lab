"""Local llama.cpp server client. The server is expected on 127.0.0.1."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable


class InferenceError(RuntimeError):
    pass


class LlamaClient:
    def __init__(self, base_url: str, timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: int | None = None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as response:
                body = response.read()
                return response.status, body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise InferenceError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise InferenceError(f"inference server unreachable: {exc.reason}") from exc

    def health(self) -> bool:
        try:
            status, _ = self._request("GET", "/health", timeout=5)
            return status == 200
        except InferenceError:
            return False

    def models(self) -> dict:
        _, body = self._request("GET", "/v1/models", timeout=10)
        return json.loads(body.decode())

    def props(self) -> dict | None:
        try:
            _, body = self._request("GET", "/props", timeout=10)
            return json.loads(body.decode())
        except InferenceError:
            return None

    def complete(
        self,
        prompt: str,
        *,
        temperature: float,
        seed: int,
        max_tokens: int,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        on_delta: Callable[[str], None] | None = None,
    ) -> dict:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "stream": on_delta is not None,
        }
        if on_delta is not None:
            payload["stream_options"] = {"include_usage": True}
        started = time.perf_counter()
        if on_delta is None:
            _, body = self._request("POST", "/v1/chat/completions", payload)
            elapsed = (time.perf_counter() - started) * 1000
            data = json.loads(body.decode())
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            return {
                "text": text,
                "latency_ms": elapsed,
                "ttft_ms": None,
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "prompt_tps": timings.get("prompt_per_second"),
                "gen_tps": timings.get("predicted_per_second"),
                "raw": data,
            }
        return self._stream(payload, started, on_delta)

    def _stream(self, payload: dict, started: float, on_delta: Callable[[str], None]) -> dict:
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        parts: list[str] = []
        ttft = None
        usage = {}
        timings = {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    blob = line[5:].strip()
                    if blob == "[DONE]":
                        break
                    try:
                        event = json.loads(blob)
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    if event.get("timings"):
                        timings = event["timings"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - started) * 1000
                        parts.append(delta)
                        on_delta(delta)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise InferenceError(f"HTTP {exc.code}: {detail}") from exc
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "text": "".join(parts),
            "latency_ms": elapsed,
            "ttft_ms": ttft,
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "prompt_tps": timings.get("prompt_per_second"),
            "gen_tps": timings.get("predicted_per_second"),
            "raw": {"usage": usage, "timings": timings},
        }
