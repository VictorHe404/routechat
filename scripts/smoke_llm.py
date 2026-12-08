"""Send one short prompt to every configured provider and print usage. Needs real keys in .env.

uv run python scripts/smoke_llm.py
"""

import asyncio
from pathlib import Path

import yaml

from routechat.config import get_settings
from routechat.llm.client import LLMClient
from routechat.llm.types import ChatRequest, Message, ProviderError


async def main() -> None:
    settings = get_settings()
    client = LLMClient.from_settings(settings)
    cfg = yaml.safe_load(Path(settings.models_config_path).read_text())
    models = {m["provider"]: m["model"] for m in reversed(cfg["pickable"])}
    print("provider | model | tokens_in | tokens_out | latency_ms | reply")
    for provider in sorted(client.available):
        req = ChatRequest(
            model=models[provider],
            messages=[Message(role="user", content="Reply with exactly three words.")],
            max_tokens=50,
        )
        try:
            r = await client.chat(provider, req)
            print(
                f"{provider} | {r.model} | {r.tokens_in} | {r.tokens_out} | {r.latency_ms} | "
                f"{r.text.strip()[:60]!r}"
            )
        except ProviderError as exc:
            print(f"{provider} | {req.model} | FAILED: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
