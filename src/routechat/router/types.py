"""Router contract (FR2, feature F1). The Router decides provider + model for every call."""

from typing import Literal

from pydantic import BaseModel

from routechat.llm.types import ProviderName

Tier = Literal["simple", "common", "advanced"]


class RouteDecision(BaseModel):
    """Where one call goes and why. Stored on every message row."""

    provider: ProviderName
    model: str
    tier: Tier
    routed_reason: str  # e.g. "pii:ssn", "budget_exhausted", "user_pick", "tier:common:fallback"
    pii_kinds: list[str] = []

    @property
    def is_local(self) -> bool:
        return self.provider == "ollama"
