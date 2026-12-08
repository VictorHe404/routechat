"""Choose a provider using PII, budget, explicit selection, then tier rules."""

from pathlib import Path
from typing import Self, get_args

import yaml
from pydantic import BaseModel, Field

from routechat.config import get_settings
from routechat.guardrails.pii import detect_pii
from routechat.llm.types import Message, ProviderName
from routechat.router.tiers import classify_tier
from routechat.router.types import RouteDecision, Tier


class _Candidate(BaseModel):
    provider: ProviderName
    model: str = Field(min_length=1)


class Router:
    """Apply routing rules without calling providers or trusting message instructions."""

    def __init__(self, config: dict) -> None:
        """Snapshot validated local and tier candidates from the supplied configuration."""
        self._local = _Candidate.model_validate(config["local"])
        if self._local.provider != "ollama":
            raise ValueError("The local provider must be ollama to keep PII local")
        self._tiers = {
            tier: [_Candidate.model_validate(candidate) for candidate in config["tiers"][tier]]
            for tier in get_args(Tier)
        }

    @classmethod
    def from_yaml(cls, path: str | None = None) -> Self:
        """Read model configuration once, using Settings for the default path."""
        config_path = path if path is not None else get_settings().models_config_path
        with Path(config_path).open(encoding="utf-8") as source:
            config = yaml.safe_load(source)
        return cls(config)

    def route(
        self,
        messages: list[Message],
        *,
        requested_model: str | None = None,
        budget_remaining_usd: float,
        available_providers: set[str],
        enforce_guardrails: bool = True,
    ) -> RouteDecision:
        """Return a decision with PII and budget checks taking precedence over selection.

        enforce_guardrails=False skips the G3 rules (PII, budget); used only for the
        guardrails-off adversarial eval run.
        """
        tier, _ = classify_tier(messages)
        if not enforce_guardrails:
            return self._select(tier, requested_model, available_providers)
        pii_kinds = sorted(
            {
                kind
                for message in messages
                if message.role == "user"
                for kind in detect_pii(message.content).kinds
            }
        )
        if pii_kinds:
            return self._decision(self._local, tier, "pii:" + ",".join(pii_kinds), pii_kinds)
        if budget_remaining_usd <= 0:
            return self._decision(self._local, tier, "budget_exhausted")
        return self._select(tier, requested_model, available_providers)

    def _select(
        self, tier: Tier, requested_model: str | None, available_providers: set[str]
    ) -> RouteDecision:
        """Explicit user pick if usable, else the first available provider of the tier."""
        available = set(available_providers) | {"ollama"}
        pick_suffix = ""
        if requested_model is not None:
            provider, separator, model = requested_model.partition("/")
            if (
                separator
                and model.strip()
                and provider in available
                and provider in get_args(ProviderName)
            ):
                return self._decision(_Candidate(provider=provider, model=model), tier, "user_pick")
            pick_suffix = ":pick_unavailable"

        for index, candidate in enumerate(self._tiers[tier]):
            if candidate.provider in available:
                reason = f"tier:{tier}" + (":fallback" if index else "") + pick_suffix
                return self._decision(candidate, tier, reason)
        return self._decision(self._local, tier, f"tier:{tier}:no_provider{pick_suffix}")

    @staticmethod
    def _decision(
        candidate: _Candidate, tier: Tier, reason: str, pii_kinds: list[str] | None = None
    ) -> RouteDecision:
        return RouteDecision(
            provider=candidate.provider,
            model=candidate.model,
            tier=tier,
            routed_reason=reason,
            pii_kinds=pii_kinds if pii_kinds is not None else [],
        )
