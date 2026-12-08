"""MeteredLLMClient: LLMClient that writes a usage_ledger row for every call, success or error."""

import time
from collections.abc import AsyncIterator

from sqlalchemy.orm import Session, sessionmaker

from routechat.cost.ledger import record_usage
from routechat.llm.client import LLMClient
from routechat.llm.types import ChatRequest, ChatResponse, ProviderError


class MeteredLLMClient:
    def __init__(self, client: LLMClient, session_factory: sessionmaker[Session]) -> None:
        self._client = client
        self._sf = session_factory

    @property
    def available(self) -> set[str]:
        """Registered provider names."""
        return self._client.available

    def _record(self, **kw) -> None:
        with self._sf.begin() as s:
            record_usage(s, **kw)

    async def chat(
        self,
        provider: str,
        req: ChatRequest,
        *,
        project_id: int | None = None,
        message_id: int | None = None,
    ) -> ChatResponse:
        """Call the provider and record usage."""
        start = time.perf_counter()
        try:
            resp = await self._client.chat(provider, req)
        except ProviderError:
            self._record(
                project_id=project_id,
                message_id=message_id,
                provider=provider,
                model=req.model,
                latency_ms=int((time.perf_counter() - start) * 1000),
                status="error",
            )
            raise
        self._record(
            project_id=project_id,
            message_id=message_id,
            provider=provider,
            model=req.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            latency_ms=resp.latency_ms,
        )
        return resp

    async def stream(
        self, provider: str, req: ChatRequest, *, project_id: int | None = None
    ) -> AsyncIterator[str]:
        """Stream and record usage at the end. Streams carry no usage, so tokens are
        estimated at 4 characters per token."""
        start = time.perf_counter()
        out: list[str] = []
        status = "ok"
        try:
            async for chunk in self._client.stream(provider, req):
                out.append(chunk)
                yield chunk
        except ProviderError:
            status = "error"
            raise
        finally:
            prompt_chars = sum(len(m.content) for m in req.messages)
            self._record(
                project_id=project_id,
                provider=provider,
                model=req.model,
                tokens_in=prompt_chars // 4,
                tokens_out=len("".join(out)) // 4,
                latency_ms=int((time.perf_counter() - start) * 1000),
                status=status,
            )
