"""Detect labelled and structured PII locally with bounded regular expressions."""

import re

from pydantic import BaseModel, field_validator

_SSN = re.compile(r"(?<!\w)[0-9]{3}(?P<sep>[- ])[0-9]{2}(?P=sep)[0-9]{4}(?!\w)")
_SSN_LABEL = r"\b(?:ssn|social\s+security)\b"
_BARE_SSN = r"(?<!\w)[0-9]{9}(?!\w)"
_CONTEXTUAL_SSN = re.compile(
    rf"{_SSN_LABEL}[\s\S]{{0,20}}?{_BARE_SSN}"
    rf"|{_BARE_SSN}[\s\S]{{0,20}}?{_SSN_LABEL}",
    re.IGNORECASE,
)
_CREDIT_CARD = re.compile(r"(?<!\w)(?<![0-9][ -])[0-9](?:[ -]?[0-9]){12,18}(?!\w|[ -][0-9])")
_EMAIL = re.compile(
    r"(?<![A-Z0-9._%+-])[A-Z0-9._%+-]{1,64}@"
    r"(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,63}(?![A-Z0-9-]|\.[A-Z0-9])",
    re.IGNORECASE,
)
_PHONE = re.compile(
    r"(?<!\w)(?:\+?1[ .-]?)?(?:\([2-9][0-9]{2}\)|[2-9][0-9]{2})"
    r"[ .-]?[2-9][0-9]{2}[ .-]?[0-9]{4}(?!\w)"
)
# Require a digit so ordinary words after the passport label are not identifiers.
_PASSPORT = re.compile(
    r"\bpassport\b[\s\S]{0,20}?\b(?=[A-Z0-9]{0,8}[0-9])[A-Z0-9]{6,9}\b",
    re.IGNORECASE,
)


class PiiResult(BaseModel):
    """Whether PII was found and its sorted, unique kinds."""

    found: bool
    kinds: list[str]

    @field_validator("kinds")
    @classmethod
    def _sort_kinds(cls, value: list[str]) -> list[str]:
        return sorted(set(value))


def _passes_luhn(value: str) -> bool:
    digits = [int(char) for char in value if char.isdecimal()]
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def detect_pii(text: str) -> PiiResult:
    """Return PII kinds found by regex and Luhn checks without external calls."""
    kinds: set[str] = set()
    if _SSN.search(text) or _CONTEXTUAL_SSN.search(text):
        kinds.add("ssn")
    if any(_passes_luhn(match.group()) for match in _CREDIT_CARD.finditer(text)):
        kinds.add("credit_card")
    for kind, pattern in (("email", _EMAIL), ("phone", _PHONE), ("passport", _PASSPORT)):
        if pattern.search(text):
            kinds.add(kind)
    return PiiResult(found=bool(kinds), kinds=sorted(kinds))
