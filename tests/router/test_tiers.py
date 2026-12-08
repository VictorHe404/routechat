"""Table-driven coverage of tier rules and their exact boundaries."""

import pytest

from routechat.llm.types import Message
from routechat.router.tiers import classify_tier
from routechat.router.types import Tier


@pytest.mark.parametrize(
    ("text", "tier", "reason"),
    [
        ("Hello!", "simple", "short_simple"),
        ("  Good morning!  ", "simple", "short_simple"),
        ("Thank you.", "simple", "short_simple"),
        ("Rewrite this sentence.", "simple", "short_simple"),
        ("Please translate this into French.", "simple", "short_simple"),
        ("Summarize these notes.", "simple", "short_simple"),
        ("Format this list.", "simple", "short_simple"),
        ("Fix a typo in this sentence.", "simple", "short_simple"),
        ("Is the sky blue?", "simple", "short_simple"),
        ("Can Python read JSON?", "simple", "short_simple"),
        ("What is the capital of France?", "simple", "short_simple"),
        ("Who wrote Hamlet?", "simple", "short_simple"),
        ("When was Python created?", "simple", "short_simple"),
        ("Where is Paris?", "simple", "short_simple"),
        ("How many days are in a week?", "simple", "short_simple"),
        ("DESIGN a queue.", "advanced", "keyword:design"),
        ("Explain this architecture.", "advanced", "keyword:architecture"),
        ("Prove this identity.", "advanced", "keyword:prove"),
        ("Debug this function.", "advanced", "keyword:debug"),
        ("Refactor this module.", "advanced", "keyword:refactor"),
        ("A multi-step task.", "advanced", "keyword:multi-step"),
        ("Plan a migration.", "advanced", "keyword:plan"),
        ("Explain this trade-off.", "advanced", "keyword:trade-off"),
        ("Optimize this query.", "advanced", "keyword:optimize"),
        ("Do a SECURITY REVIEW.", "advanced", "keyword:security review"),
        ("Summarize the architecture.", "advanced", "keyword:architecture"),
        ("x" * 1501, "advanced", "long_prompt"),
        ("x" * 1500, "common", "default"),
        ("rewrite " + "x" * 191, "simple", "short_simple"),
        ("rewrite " + "x" * 192, "common", "default"),
        ("Explain the difference between lists and tuples.", "common", "default"),
        ("The planet is round.", "common", "default"),
        ("What if we compare several approaches?", "common", "default"),
        ("", "common", "default"),
        ("```python\n" + "x\n" * 20 + "```", "common", "default"),
        ("```python\n" + "x\n" * 21 + "```", "advanced", "long_code"),
        ("~~~python\n" + "x\n" * 21 + "~~~", "advanced", "long_code"),
        ("```\n" + "x\n" * 11 + "```\n```\n" + "x\n" * 11 + "```", "common", "default"),
    ],
)
def test_classifies_tier(text: str, tier: Tier, reason: str) -> None:
    """Apply advanced rules before simple rules and respect strict thresholds."""
    assert classify_tier([Message(role="user", content=text)]) == (tier, reason)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [Message(role="system", content="Design a plan.")],
        [Message(role="assistant", content="x" * 2000)],
    ],
)
def test_no_user_message(messages: list[Message]) -> None:
    """Use a stable common-tier default when no user turn exists."""
    assert classify_tier(messages) == ("common", "no_user_message")


def test_only_last_user_message_matters() -> None:
    """Ignore older requests and system or assistant text for classification."""
    messages = [
        Message(role="system", content="Design the architecture."),
        Message(role="user", content="Debug and optimize this code."),
        Message(role="user", content="Hello!"),
        Message(role="assistant", content="x" * 2000),
    ]
    assert classify_tier(messages) == ("simple", "short_simple")


@pytest.mark.parametrize(
    ("opening", "closing", "newline", "tier"),
    [
        ("```python", "```", "\r\n", "advanced"),
        ("```python", "````", "\n", "advanced"),
        ("````python", "```", "\n", "common"),
        ("```python", "~~~", "\n", "common"),
    ],
)
def test_code_fence_delimiters(opening: str, closing: str, newline: str, tier: Tier) -> None:
    """Recognize CRLF and longer closing fences without accepting mismatched fences."""
    text = opening + newline + ("x" + newline) * 21 + closing + newline
    assert classify_tier([Message(role="user", content=text)])[0] == tier
