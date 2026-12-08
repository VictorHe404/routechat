"""Google Gemini adapter (google-genai SDK). Assistant turns use role "model"."""

from collections.abc import AsyncIterator

from google import genai
from google.genai import errors, types

from routechat.llm._util import split_system
from routechat.llm.types import ChatRequest, ChatResponse, ProviderError


def _wrap(exc: Exception) -> ProviderError:
    code = getattr(exc, "code", 0) or 0
    return ProviderError("gemini", str(exc)[:300], retryable=code == 429 or code >= 500)


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str) -> None:
        # v1beta: some current model ids are listed there but not on v1.
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(api_version="v1beta")
        )

    def _args(self, req: ChatRequest) -> tuple[list[types.Content], types.GenerateContentConfig]:
        system, rest = split_system(req.messages)
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in rest
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
            response_mime_type="application/json" if req.json_mode else None,
        )
        return contents, config

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Non-streaming chat call."""
        contents, config = self._args(req)
        try:
            resp = await self._client.aio.models.generate_content(
                model=req.model, contents=contents, config=config
            )
        except errors.APIError as exc:
            raise _wrap(exc) from exc
        usage = resp.usage_metadata
        finish = None
        if resp.candidates and resp.candidates[0].finish_reason:
            finish = str(resp.candidates[0].finish_reason)
        return ChatResponse(
            text=resp.text or "",
            provider="gemini",
            model=req.model,
            tokens_in=(usage.prompt_token_count or 0) if usage else 0,
            tokens_out=(usage.candidates_token_count or 0) if usage else 0,
            finish_reason=finish,
        )

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield text chunks."""
        contents, config = self._args(req)
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=req.model, contents=contents, config=config
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except errors.APIError as exc:
            raise _wrap(exc) from exc
