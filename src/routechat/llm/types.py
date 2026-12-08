"""Canonical LLM message format shared by every provider adapter (FR1).

Adapters translate these types to and from each SDK. Nothing outside src/routechat/llm/
should know provider-specific message shapes.
"""

from collections.abc import AsyncIterator
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

ProviderName = Literal["ollama", "nim", "gemini", "anthropic"]
LOCAL_PROVIDERS: frozenset[str] = frozenset({"ollama"})


class Message(BaseModel):
    """One chat turn. System prompts are a Message with role="system"."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """A provider-agnostic chat call. `model` is the provider's own model id."""

    messages: list[Message]
    model: str
    max_tokens: int = 1024
    temperature: float = 0.2
    json_mode: bool = False  # ask for a JSON object reply where the provider supports it


class ChatResponse(BaseModel):
    """Result of one chat call, including what the cost ledger needs."""

    text: str
    provider: ProviderName
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    finish_reason: str | None = None


class ProviderError(Exception):
    """Any failure inside a provider adapter, normalized."""

    def __init__(self, provider: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable


@runtime_checkable
class LLMProvider(Protocol):
    """What every adapter implements."""

    name: ProviderName

    async def chat(self, req: ChatRequest) -> ChatResponse:
        """Send the request and return the full reply."""
        ...

    def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield reply text chunks as they arrive."""
        ...


class Usage(BaseModel):
    """Token counts, used by the ledger when a stream finishes."""

    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
