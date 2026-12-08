import asyncio

import pytest

from routechat.config import Settings
from routechat.llm.client import LLMClient
from routechat.llm.types import ChatRequest, ChatResponse, Message, ProviderError

REQ = ChatRequest(model="m", messages=[Message(role="user", content="hi")])


class Flaky:
    name = "ollama"

    def __init__(self, failures: int, retryable: bool = True) -> None:
        self.failures, self.retryable, self.calls = failures, retryable, 0

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("ollama", "boom", retryable=self.retryable)
        return ChatResponse(text="ok", provider="ollama", model=req.model)

    async def stream(self, req: ChatRequest):
        yield "x"


def test_retries_once_on_retryable_error() -> None:
    p = Flaky(failures=1)
    r = asyncio.run(LLMClient({"ollama": p}, retry_delay_s=0).chat("ollama", REQ))

    assert r.text == "ok" and p.calls == 2


def test_no_retry_on_non_retryable_error() -> None:
    p = Flaky(failures=1, retryable=False)
    with pytest.raises(ProviderError):
        asyncio.run(LLMClient({"ollama": p}, retry_delay_s=0).chat("ollama", REQ))
    assert p.calls == 1


def test_unknown_provider_raises() -> None:
    with pytest.raises(ProviderError, match="not configured"):
        asyncio.run(LLMClient({}).chat("anthropic", REQ))


def test_from_settings_skips_providers_without_key() -> None:
    s = Settings(
        database_url="sqlite+pysqlite:///:memory:",  # type: ignore[arg-type]
        gemini_api_key="g",  # type: ignore[arg-type]
        _env_file=None,  # type: ignore[call-arg]
    )

    assert LLMClient.from_settings(s).available == {"ollama", "gemini"}
