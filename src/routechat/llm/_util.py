"""Helpers shared by the adapters."""

from routechat.llm.types import Message


def split_system(messages: list[Message]) -> tuple[str | None, list[Message]]:
    """Join all system messages into one string and return the rest in order."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    return system, [m for m in messages if m.role != "system"]
