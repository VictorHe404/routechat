"""Expose root evaluation modules alongside tests under pytest's prepend import mode."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2] / "evals"))
