"""Versioned, atomic JSON cache with explicit bypass for independent repetitions."""

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def cache_key(suite: str, mode: str, model: str, prompt: str) -> str:
    """Hash the complete cache identity without ambiguous string concatenation."""
    value = json.dumps([suite, mode, model, prompt], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class Cache:
    """Store reusable successful measurements and judge replies as JSON."""

    def __init__(self, directory: Path = _CACHE_DIR, *, enabled: bool = True) -> None:
        """Configure the cache without creating files until the first write."""
        self.directory = Path(directory)
        self.enabled = enabled

    def get(self, suite: str, mode: str, model: str, prompt: str) -> dict[str, Any] | None:
        """Return a cached object, treating missing, corrupt, or old entries as misses."""
        if not self.enabled:
            return None
        path = self.directory / f"{cache_key(suite, mode, model, prompt)}.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(value, dict) or value.get("format_version") != 1:
            return None
        data = value.get("data")
        return data if isinstance(data, dict) else None

    def put(self, suite: str, mode: str, model: str, prompt: str, data: dict[str, Any]) -> None:
        """Atomically save a JSON object, leaving the cache untouched when disabled."""
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{cache_key(suite, mode, model, prompt)}.json"
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, suffix=".tmp", delete=False
            ) as file:
                temporary = Path(file.name)
                json.dump(
                    {"format_version": 1, "data": data}, file, ensure_ascii=True, allow_nan=False
                )
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
