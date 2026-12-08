"""Anthropic Claude adapter (anthropic SDK). System messages go in the `system` parameter."""

from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic

from routechat.llm._util import split_system
from routechat.llm.types import ChatRequest, ChatResponse, ProviderError


def _wrap(exc: Exception) -> ProviderError:
    retryable = isinstance(
        exc,
        anthropic.RateLimitError | anthropic.APITimeoutError | anthropic.APIConnectionError,
    ) or (isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500)
    return ProviderError("anthropic", str(exc)[:300], retryable=retryable)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, *, timeout: float = 120.0) -> None:
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout)

    def _kwargs(self, req: ChatRequest) -> dict:
        # The installed SDK's messages API takes no temperature; models use their default.
        system, rest = split_system(req.messages)
        if req.json_mode:
            note = "Reply with a single JSON object and nothing else."
            system = f"{system}\n\n{note}" if system else note
        kwargs: dict = {
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": [m.model_dump() for m in rest],
        }
        if system:
            kwargs["system"] = system
        return kwargs

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Non-streaming chat call."""
        try:
            resp = await self._client.messages.create(**self._kwargs(req))
        except anthropic.AnthropicError as exc:
            raise _wrap(exc) from exc
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return ChatResponse(
            text=text,
            provider="anthropic",
            model=req.model,
            tokens_in=resp.usage.input_tokens,
            tokens_out=resp.usage.output_tokens,
            finish_reason=resp.stop_reason,
        )

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield text deltas."""
        try:
            async with self._client.messages.stream(**self._kwargs(req)) as s:
                async for text in s.text_stream:
                    yield text
        except anthropic.AnthropicError as exc:
            raise _wrap(exc) from exc
