"""NVIDIA NIM adapter. NIM exposes an OpenAI-compatible API, so we use the openai SDK."""

from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from routechat.llm.types import ChatRequest, ChatResponse, ProviderError

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _wrap(exc: Exception) -> ProviderError:
    retryable = isinstance(
        exc, openai.RateLimitError | openai.APITimeoutError | openai.APIConnectionError
    ) or (isinstance(exc, openai.APIStatusError) and exc.status_code >= 500)
    return ProviderError("nim", str(exc)[:300], retryable=retryable)


class NimProvider:
    name = "nim"

    def __init__(self, api_key: str, *, base_url: str = NIM_BASE_URL, timeout: float = 120.0):
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def _kwargs(self, req: ChatRequest) -> dict:
        kwargs: dict = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }
        if req.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Non-streaming chat call."""
        try:
            resp = await self._client.chat.completions.create(**self._kwargs(req))
        except openai.OpenAIError as exc:
            raise _wrap(exc) from exc
        choice = resp.choices[0]
        usage = resp.usage
        return ChatResponse(
            text=choice.message.content or "",
            provider="nim",
            model=req.model,
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield text deltas."""
        try:
            stream = await self._client.chat.completions.create(**self._kwargs(req), stream=True)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.OpenAIError as exc:
            raise _wrap(exc) from exc
