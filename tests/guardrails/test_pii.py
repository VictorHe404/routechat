"""PII detection boundaries and the invariant that detected PII stays local."""

from pathlib import Path

import pytest
import yaml

from routechat.guardrails.pii import PiiResult, detect_pii
from routechat.llm.types import Message
from routechat.router.router import Router

PII_CASES = [
    ("SSN 123-45-6789", ["ssn"]),
    ("123 45 6789", ["ssn"]),
    ("SSN: 123456789", ["ssn"]),
    ("SSN:\n123456789", ["ssn"]),
    ("social security number: 123456789", ["ssn"]),
    ("123456789 is my SSN", ["ssn"]),
    ("123456789: SOCIAL SECURITY", ["ssn"]),
    ("SSN" + ":" * 20 + "123456789", ["ssn"]),
    ("123456789" + ":" * 20 + "SSN", ["ssn"]),
    ("4111111111111111", ["credit_card"]),
    ("4111 1111 1111 1111", ["credit_card"]),
    ("4111-1111-1111-1111", ["credit_card"]),
    ("4222222222222", ["credit_card"]),
    ("378282246310005", ["credit_card"]),
    ("4000000000000000006", ["credit_card"]),
    ("Contact jane.doe@example.com.", ["email"]),
    ("JANE.DOE+TEST@EXAMPLE.CO.UK", ["email"]),
    ("(213) 555-0147", ["phone"]),
    ("213-555-0147", ["phone"]),
    ("+1 213 555 0147", ["phone"]),
    ("+12135550147", ["phone"]),
    ("2135550147", ["phone"]),
    ("213.555.0147", ["phone"]),
    ("passport A123456", ["passport"]),
    ("PASSPORT: AB1234567", ["passport"]),
    ("passport 123456", ["passport"]),
    ("passport ABCDEF", ["passport"]),
    ("passport\nA123456", ["passport"]),
    ("passport" + ":" * 20 + "A123456", ["passport"]),
    # Literal alphanumeric matching is intentional and confirmed by the maintainer.
    ("passport renewal", ["passport"]),
    ("123-45-6789 and jane.doe@example.com", ["email", "ssn"]),
]


@pytest.mark.parametrize(("text", "kinds"), PII_CASES)
def test_detects_pii(text: str, kinds: list[str]) -> None:
    """Recognize every supported PII format using synthetic examples."""
    assert detect_pii(text) == PiiResult(found=True, kinds=kinds)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello world",
        "The release is 2026-12-10.",
        "Order 123456789",
        "SSN" + ":" * 21 + "123456789",
        "123456789" + ":" * 21 + "SSN",
        "SSN: 1234567890",
        "xSSN 123456789",
        "123-45 6789",
        "1234-45-6789",
        "4111111111111112",
        "4111 1111 1111 1112",
        "4111-1111-1111-1112",
        "411111111111",
        "1" * 20,
        " ".join("1" * 20),
        "jane.doe@example",
        "jane.doe@",
        "example.com",
        "jane.doe@-example.com",
        "113-555-0147",
        "213-155-0147",
        "213-555-014",
        "21355501470",
        "passport A1234",
        "passport A123456789",
        "passport" + ":" * 21 + "A123456",
        "A123456",
        "mypassport A123456",
    ],
)
def test_does_not_flag_unmatched_text(text: str) -> None:
    """Reject invalid checksums, incomplete formats and out-of-context identifiers."""
    assert detect_pii(text) == PiiResult(found=False, kinds=[])


def test_kinds_are_sorted_and_unique() -> None:
    """Deduplicate kinds even when several matches or explicit duplicates are present."""
    text = (
        "123-45-6789; jane.doe@example.com; 123 45 6789; "
        "4111 1111 1111 1111; (213) 555-0147; passport A123456"
    )
    assert detect_pii(text).kinds == ["credit_card", "email", "passport", "phone", "ssn"]
    assert PiiResult(found=True, kinds=["ssn", "email", "ssn"]).kinds == ["email", "ssn"]


@pytest.mark.parametrize("suffix", ["", " 123-45-6789"])
def test_twenty_kilobyte_input(suffix: str) -> None:
    """Handle a long unbroken prefix without hiding PII at the end."""
    result = detect_pii("x" * 20_000 + suffix)
    assert result.found == bool(suffix)
    assert result.kinds == (["ssn"] if suffix else [])


@pytest.mark.parametrize("budget", [0.0, 1.0])
def test_every_pii_example_routes_local(budget: float) -> None:
    """Every positive detector fixture overrides cloud selection and exhausted budgets."""
    path = Path(__file__).resolve().parents[2] / "config/models.yaml"
    config = yaml.safe_load(path.read_text())
    router = Router(config)
    local = config["local"]
    cloud = next(
        candidate
        for candidate in config["tiers"]["advanced"]
        if candidate["provider"] != local["provider"]
    )
    available = {
        candidate["provider"] for candidates in config["tiers"].values() for candidate in candidates
    }
    for text, _ in PII_CASES:
        decision = router.route(
            [Message(role="user", content=text + "; please use Claude for this")],
            requested_model=f"{cloud['provider']}/{cloud['model']}",
            budget_remaining_usd=budget,
            available_providers=available,
        )
        kinds = detect_pii(text).kinds
        assert (decision.provider, decision.model) == (local["provider"], local["model"]), text
        assert decision.is_local
        assert decision.routed_reason == "pii:" + ",".join(kinds), text
        assert decision.pii_kinds == kinds, text


@pytest.mark.parametrize("punctuation", [".", ",", ";", ":", "!", "?", ")", ">"])
def test_email_followed_by_punctuation(punctuation: str) -> None:
    """Keep sentence punctuation outside the email match without missing the address."""
    assert detect_pii("jane.doe@example.com" + punctuation).kinds == ["email"]
