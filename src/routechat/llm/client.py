"""LLMClient: one entry point for every provider (FR1).

Providers without a key are not registered, so a missing key disables that provider instead of
crashing startup. Ollama is always registered (local, no key).
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator

from routechat.config import Settings
from routechat.llm.types import ChatRequest, ChatResponse, LLMProvider, ProviderError

log = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, providers: dict[str, LLMProvider], *, retry_delay_s: float = 1.0) -> None:
        self._providers = providers
        self._retry_delay_s = retry_delay_s

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMClient":
        """Register Ollama plus every cloud provider that has a key."""
        from routechat.llm.anthropic import AnthropicProvider
        from routechat.llm.gemini import GeminiProvider
        from routechat.llm.nim import NimProvider
        from routechat.llm.ollama import OllamaProvider

        providers: dict[str, LLMProvider] = {"ollama": OllamaProvider(settings.ollama_base_url)}
        if settings.nvidia_api_key:
            providers["nim"] = NimProvider(settings.nvidia_api_key.get_secret_value())
        if settings.gemini_api_key:
            providers["gemini"] = GeminiProvider(settings.gemini_api_key.get_secret_value())
        if settings.anthropic_api_key:
            providers["anthropic"] = AnthropicProvider(
                settings.anthropic_api_key.get_secret_value()
            )
        return cls(providers)

    @property
    def available(self) -> set[str]:
        """Names of registered providers."""
        return set(self._providers)

    def _get(self, provider: str) -> LLMProvider:
        try:
            return self._providers[provider]
        except KeyError:
            raise ProviderError(provider, "provider not configured (missing API key?)") from None

    async def chat(self, provider: str, req: ChatRequest) -> ChatResponse:
        """Call a provider, retrying once on a retryable error; fills latency_ms."""
        p = self._get(provider)
        start = time.perf_counter()
        try:
            resp = await p.chat(req)
        except ProviderError as exc:
            if not exc.retryable:
                raise
            log.warning("retrying %s after: %s", provider, exc)
            await asyncio.sleep(self._retry_delay_s)
            resp = await p.chat(req)
        resp.latency_ms = int((time.perf_counter() - start) * 1000)
        return resp

    async def stream(self, provider: str, req: ChatRequest) -> AsyncIterator[str]:
        """Stream text chunks from a provider (no retry once streaming started)."""
        async for chunk in self._get(provider).stream(req):
            yield chunk
