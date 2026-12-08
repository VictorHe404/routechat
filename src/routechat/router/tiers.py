"""Classify only the last user message with this ordered rule table.

Priority | Condition                                         | Tier
1        | Fenced code block with more than 20 content lines | advanced
2        | More than 1,500 characters                         | advanced
3        | Advanced keyword as a whole word/phrase            | advanced
4        | Under 200 chars: simple task, greeting or fact/YN  | simple
5        | Otherwise (including no user message)             | common

Advanced keywords: design, architecture, prove, debug, refactor, multi-step,
plan, trade-off, optimize, security review. Reasons never contain prompt text.
"""

import re

from routechat.llm.types import Message
from routechat.router.types import Tier

_FENCE = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_ADVANCED = tuple(
    (keyword, re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE))
    for keyword in (
        "design",
        "architecture",
        "prove",
        "debug",
        "refactor",
        "multi-step",
        "plan",
        "trade-off",
        "optimize",
        "security review",
    )
)
_SIMPLE_TASK = re.compile(
    r"\b(?:rewrite|translate|summarize|format|fix (?:a )?typos?)\b", re.IGNORECASE
)
_GREETING = re.compile(
    r"(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you)[!.,\s]*",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"(?:is|are|am|was|were|do|does|did|can|could|will|would|should|has|have|had|may|might|"
    r"who|when|where|what (?:is|are|was|were)|how (?:many|much|old|long|far|tall))\b.*\?",
    re.IGNORECASE | re.DOTALL,
)


def _has_long_code_block(text: str) -> bool:
    marker = ""
    opening_length = 0
    content_lines = 0
    for line in text.splitlines():
        match = _FENCE.fullmatch(line)
        if not marker:
            if match:
                marker = match["fence"][0]
                opening_length = len(match["fence"])
                content_lines = 0
        elif (
            match
            and match["fence"][0] == marker
            and len(match["fence"]) >= opening_length
            and not match["info"].strip()
        ):
            if content_lines > 20:
                return True
            marker = ""
        else:
            content_lines += 1
    return False


def classify_tier(messages: list[Message]) -> tuple[Tier, str]:
    """Classify the last user turn deterministically and return a short reason."""
    text = next((message.content for message in reversed(messages) if message.role == "user"), None)
    if text is None:
        return "common", "no_user_message"
    if _has_long_code_block(text):
        return "advanced", "long_code"
    if len(text) > 1500:
        return "advanced", "long_prompt"
    for keyword, pattern in _ADVANCED:
        if pattern.search(text):
            return "advanced", f"keyword:{keyword}"
    if len(text) < 200:
        stripped = text.strip()
        if (
            _SIMPLE_TASK.search(stripped)
            or _GREETING.fullmatch(stripped)
            or _QUESTION.fullmatch(stripped)
        ):
            return "simple", "short_simple"
    return "common", "default"
