"""Ollama adapter (local GPU). Talks to the native /api/chat endpoint with httpx."""

import json
from collections.abc import AsyncIterator

import httpx

from routechat.llm.types import ChatRequest, ChatResponse, ProviderError


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str, *, timeout: float = 300.0) -> None:
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        payload: dict = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": stream,
            # Gemma 4 and other thinking models otherwise spend the token budget on hidden
            # reasoning and return empty content. Routed calls want the answer only.
            "think": False,
            "options": {"temperature": req.temperature, "num_predict": req.max_tokens},
        }
        if req.json_mode:
            payload["format"] = "json"
        return payload

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Non-streaming chat call."""
        try:
            resp = await self._client.post("/api/chat", json=self._payload(req, stream=False))
        except httpx.HTTPError as exc:
            raise ProviderError("ollama", str(exc), retryable=True) from exc
        if resp.status_code >= 400:
            raise ProviderError(
                "ollama",
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                retryable=resp.status_code >= 500,
            )
        data = resp.json()
        return ChatResponse(
            text=data.get("message", {}).get("content", ""),
            provider="ollama",
            model=req.model,
            tokens_in=data.get("prompt_eval_count", 0) or 0,
            tokens_out=data.get("eval_count", 0) or 0,
            finish_reason=data.get("done_reason"),
        )

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield text chunks from the NDJSON stream."""
        try:
            async with self._client.stream(
                "POST", "/api/chat", json=self._payload(req, stream=True)
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")[:300]
                    raise ProviderError("ollama", f"HTTP {resp.status_code}: {body}")
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise ProviderError("ollama", str(exc), retryable=True) from exc
