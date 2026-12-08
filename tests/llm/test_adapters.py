import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
import respx

from routechat.llm.anthropic import AnthropicProvider
from routechat.llm.gemini import GeminiProvider
from routechat.llm.nim import NimProvider
from routechat.llm.ollama import OllamaProvider
from routechat.llm.types import ChatRequest, Message, ProviderError

REQ = ChatRequest(
    model="m",
    messages=[
        Message(role="system", content="be brief"),
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello"),
        Message(role="user", content="again"),
    ],
)


async def _collect(agen) -> list[str]:
    return [c async for c in agen]


@respx.mock
def test_ollama_chat_maps_usage() -> None:
    route = respx.post("http://ollama:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"content": "ok"},
                "prompt_eval_count": 12,
                "eval_count": 3,
                "done_reason": "stop",
            },
        )
    )
    r = asyncio.run(OllamaProvider("http://ollama:11434").chat(REQ))

    sent = json.loads(route.calls[0].request.content)
    assert sent["messages"][0] == {"role": "system", "content": "be brief"}
    assert sent["stream"] is False
    assert sent["think"] is False
    assert (r.text, r.tokens_in, r.tokens_out, r.provider) == ("ok", 12, 3, "ollama")


@respx.mock
def test_ollama_stream_yields_chunks() -> None:
    lines = "\n".join(
        json.dumps(c)
        for c in [
            {"message": {"content": "a"}},
            {"message": {"content": "b"}},
            {"message": {"content": ""}, "done": True},
        ]
    )
    respx.post("http://o/api/chat").mock(return_value=httpx.Response(200, text=lines))

    assert asyncio.run(_collect(OllamaProvider("http://o").stream(REQ))) == ["a", "b"]


@respx.mock
def test_ollama_server_error_is_retryable() -> None:
    respx.post("http://o/api/chat").mock(return_value=httpx.Response(503, text="busy"))

    with pytest.raises(ProviderError) as exc:
        asyncio.run(OllamaProvider("http://o").chat(REQ))
    assert exc.value.retryable


def test_nim_chat_uses_openai_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    p = NimProvider("key")
    seen: dict = {}

    async def fake_create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hey"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2),
        )

    monkeypatch.setattr(p._client.chat.completions, "create", fake_create)
    r = asyncio.run(p.chat(REQ.model_copy(update={"json_mode": True})))

    assert seen["messages"][0]["role"] == "system"
    assert seen["response_format"] == {"type": "json_object"}
    assert (r.text, r.tokens_in, r.tokens_out) == ("hey", 7, 2)


def test_anthropic_moves_system_to_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    p = AnthropicProvider("key")
    seen: dict = {}

    async def fake_create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="yo")],
            usage=SimpleNamespace(input_tokens=5, output_tokens=1),
            stop_reason="end_turn",
        )

    monkeypatch.setattr(p._client.messages, "create", fake_create)
    r = asyncio.run(p.chat(REQ))

    assert seen["system"] == "be brief"
    assert [m["role"] for m in seen["messages"]] == ["user", "assistant", "user"]
    assert (r.text, r.tokens_in, r.tokens_out, r.provider) == ("yo", 5, 1, "anthropic")


def test_gemini_maps_roles_and_system(monkeypatch: pytest.MonkeyPatch) -> None:
    p = GeminiProvider("key")
    seen: dict = {}

    async def fake_generate(**kw):
        seen.update(kw)
        return SimpleNamespace(
            text="g",
            usage_metadata=SimpleNamespace(prompt_token_count=9, candidates_token_count=4),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    monkeypatch.setattr(p._client.aio.models, "generate_content", fake_generate)
    r = asyncio.run(p.chat(REQ))

    assert [c.role for c in seen["contents"]] == ["user", "model", "user"]
    assert seen["config"].system_instruction == "be brief"
    assert (r.text, r.tokens_in, r.tokens_out) == ("g", 9, 4)
