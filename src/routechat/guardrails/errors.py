"""Structured guardrail failures shared by policy checks and future API handlers."""


class GuardrailViolation(Exception):
    """A rejected operation with a guardrail identifier and HTTP status."""

    guardrail_id: str
    reason: str
    http_status: int

    def __init__(self, guardrail_id: str, reason: str, http_status: int) -> None:
        """Retain stable metadata without embedding an untrusted payload."""
        super().__init__(reason)
        self.guardrail_id = guardrail_id
        self.reason = reason
        self.http_status = http_status


class ScopeViolation(GuardrailViolation):
    """An actor attempted a write outside its permitted scope."""

    def __init__(self, reason: str) -> None:
        """Create a G1 forbidden-operation failure."""
        super().__init__("G1", reason, 403)


class InjectionFlagged(GuardrailViolation):
    """An agent result or its data wrapper cannot be safely accepted."""

    def __init__(self, reason: str) -> None:
        """Create a G2 invalid-agent-output failure."""
        super().__init__("G2", reason, 422)


class PromptTooLong(GuardrailViolation):
    """A prompt exceeds the configured character limit."""

    def __init__(self, reason: str) -> None:
        """Create a G4 oversized-prompt failure."""
        super().__init__("G4", reason, 413)


class RateLimited(GuardrailViolation):
    """A request must wait for a token to refill."""

    retry_after_s: float

    def __init__(self, reason: str, retry_after_s: float) -> None:
        """Create a G4 rate-limit failure with the required wait in seconds."""
        super().__init__("G4", reason, 429)
        self.retry_after_s = float(retry_after_s)
