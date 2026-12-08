"""G4 character limits and a thread-safe, per-key token bucket."""

import math
import threading
import time
from collections.abc import Callable

from routechat.guardrails.errors import PromptTooLong, RateLimited


def check_prompt_length(text: str, max_chars: int) -> None:
    """Reject prompts exceeding the supplied maximum number of characters."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
        raise ValueError("max_chars must be a nonnegative integer")
    if len(text) > max_chars:
        raise PromptTooLong(f"Prompt exceeds the limit of {max_chars} characters")


class RateLimiter:
    """Refill one token bucket per key at requests_per_minute / 60 tokens per second."""

    def __init__(
        self, requests_per_minute: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Start each key with a full bucket and accept an injectable monotonic clock."""
        if (
            isinstance(requests_per_minute, bool)
            or not isinstance(requests_per_minute, int)
            or requests_per_minute <= 0
        ):
            raise ValueError("requests_per_minute must be a positive integer")
        self._capacity = float(requests_per_minute)
        self._refill_per_second = requests_per_minute / 60.0
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Consume one token atomically or raise RateLimited with the refill wait."""
        with self._lock:
            now = self._clock()
            if not math.isfinite(now):
                raise ValueError("The rate-limit clock must return a finite timestamp")
            tokens, last = self._buckets.get(key, (self._capacity, now))
            elapsed = max(0.0, now - last)
            tokens = min(self._capacity, tokens + elapsed * self._refill_per_second)
            last = max(last, now)
            if tokens < 1.0:
                # Refill lazily from the last successful check so repeated denials
                # do not accumulate floating-point rounding at the token boundary.
                raise RateLimited(
                    "Too many requests",
                    retry_after_s=(1.0 - tokens) / self._refill_per_second + max(0.0, last - now),
                )
            self._buckets[key] = (tokens - 1.0, last)
