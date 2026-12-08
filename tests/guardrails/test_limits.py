"""G4 prompt boundaries and deterministic token-bucket/concurrency tests."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from routechat.config import Settings
from routechat.guardrails.errors import PromptTooLong, RateLimited
from routechat.guardrails.limits import RateLimiter, check_prompt_length


class _Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize(
    ("text", "maximum", "blocked"),
    [
        ("", 0, False),
        ("x", 0, True),
        ("x" * 199, 200, False),
        ("x" * 200, 200, False),
        ("x" * 201, 200, True),
        ("\U0001f600" * 2, 2, False),
        ("\U0001f600" * 3, 2, True),
    ],
)
def test_prompt_character_boundary(text: str, maximum: int, blocked: bool) -> None:
    """Count characters, permit equality, and raise the correct G4 error above the limit."""
    if blocked:
        with pytest.raises(PromptTooLong) as error:
            check_prompt_length(text, maximum)
        assert (error.value.guardrail_id, error.value.http_status) == ("G4", 413)
    else:
        assert check_prompt_length(text, maximum) is None


@pytest.mark.parametrize("maximum", [-1, True, 1.5, float("inf"), float("nan")])
def test_invalid_prompt_limit(maximum: object) -> None:
    """Reject invalid configuration rather than silently disabling the limit."""
    with pytest.raises(ValueError, match="nonnegative integer"):
        check_prompt_length("", maximum)  # type: ignore[arg-type]


def test_settings_values_are_plain_inputs(settings: Settings) -> None:
    """Accept configured defaults without guardrail modules loading environment variables."""
    check_prompt_length("x" * settings.max_prompt_chars, settings.max_prompt_chars)
    with pytest.raises(PromptTooLong):
        check_prompt_length("x" * (settings.max_prompt_chars + 1), settings.max_prompt_chars)
    limiter = RateLimiter(settings.rate_limit_per_minute, _Clock())
    for _ in range(settings.rate_limit_per_minute):
        limiter.check("session")
    with pytest.raises(RateLimited):
        limiter.check("session")


@pytest.mark.parametrize("capacity", [1, 3, 20])
def test_full_burst_then_refill(capacity: int) -> None:
    """Allow the configured burst, block the next call, and refill exactly one token."""
    clock = _Clock()
    limiter = RateLimiter(capacity, clock)
    for _ in range(capacity):
        assert limiter.check("session") is None
    with pytest.raises(RateLimited) as error:
        limiter.check("session")
    assert (error.value.guardrail_id, error.value.http_status) == ("G4", 429)
    assert error.value.retry_after_s == pytest.approx(60 / capacity)
    clock.advance(60 / capacity)
    assert limiter.check("session") is None
    with pytest.raises(RateLimited):
        limiter.check("session")


def test_twenty_allowed_twenty_first_blocked() -> None:
    """Cover the required 20-call burst and one-token refill after three seconds."""
    clock = _Clock()
    limiter = RateLimiter(20, clock)
    for _ in range(20):
        limiter.check("key")
    with pytest.raises(RateLimited) as error:
        limiter.check("key")
    assert error.value.retry_after_s == pytest.approx(3.0)
    clock.advance(3.0)
    limiter.check("key")


def test_partial_refill_and_repeated_denials() -> None:
    """Preserve partial tokens across denied requests instead of restarting the wait."""
    clock = _Clock()
    limiter = RateLimiter(20, clock)
    for _ in range(20):
        limiter.check("key")
    for expected_wait in (2.5, 2.0, 1.5, 1.0, 0.5):
        clock.advance(0.5)
        with pytest.raises(RateLimited) as error:
            limiter.check("key")
        assert error.value.retry_after_s == pytest.approx(expected_wait)
    clock.advance(0.5)
    limiter.check("key")


def test_keys_have_independent_buckets() -> None:
    """One exhausted key must not deny requests using another key."""
    limiter = RateLimiter(2, _Clock())
    for key in ("project-a", "project-b", "project-c"):
        limiter.check(key)
        limiter.check(key)
        with pytest.raises(RateLimited):
            limiter.check(key)


def test_idle_refill_is_capped_at_capacity() -> None:
    """Do not accumulate more than one full burst after a long idle period."""
    clock = _Clock()
    limiter = RateLimiter(20, clock)
    limiter.check("key")
    clock.advance(600)
    for _ in range(20):
        limiter.check("key")
    with pytest.raises(RateLimited):
        limiter.check("key")


def test_backward_clock_does_not_mint_tokens() -> None:
    """Keep the previous timestamp and account for rollback in the reported wait."""
    clock = _Clock(10.0)
    limiter = RateLimiter(1, clock)
    limiter.check("key")
    clock.now = 5.0
    with pytest.raises(RateLimited) as error:
        limiter.check("key")
    assert error.value.retry_after_s == pytest.approx(65)
    clock.now = 70.0
    limiter.check("key")


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5, float("inf"), float("nan")])
def test_invalid_capacity(capacity: object) -> None:
    """Reject nonpositive and noninteger capacities before creating a bucket."""
    with pytest.raises(ValueError, match="positive integer"):
        RateLimiter(capacity, _Clock())  # type: ignore[arg-type]


@pytest.mark.parametrize("timestamp", [float("inf"), float("-inf"), float("nan")])
def test_invalid_clock(timestamp: float) -> None:
    """Reject nonfinite clock readings rather than permitting unlimited requests."""
    clock = _Clock(timestamp)
    limiter = RateLimiter(1, clock)
    with pytest.raises(ValueError, match="finite timestamp"):
        limiter.check("key")
    clock.now = 0
    limiter.check("key")
    with pytest.raises(RateLimited):
        limiter.check("key")


def test_concurrent_requests_share_one_atomic_bucket() -> None:
    """Allow exactly 20 of 100 concurrent requests sharing one key and fake time."""
    limiter = RateLimiter(20, _Clock())

    def attempt(_: int) -> bool:
        try:
            limiter.check("shared-key")
        except RateLimited:
            return False
        return True

    with ThreadPoolExecutor(max_workers=32) as pool:
        allowed = list(pool.map(attempt, range(100)))
    assert sum(allowed) == 20
    assert allowed.count(False) == 80
