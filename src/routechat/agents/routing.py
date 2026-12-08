"""One routed LLM call: Router picks provider/model, MeteredLLMClient calls it and records cost."""

from dataclasses import dataclass

from routechat.cost.metered import MeteredLLMClient
from routechat.guardrails.budget import BudgetGuard
from routechat.llm.types import ChatRequest, ChatResponse, Message
from routechat.router.router import Router
from routechat.router.types import RouteDecision


@dataclass
class RoutedLLM:
    llm: MeteredLLMClient
    router: Router
    budget: BudgetGuard
    guardrails: bool = True  # False only for the guardrails-off eval run (skips G3)

    async def call(
        self,
        messages: list[Message],
        *,
        project_id: int | None,
        requested_model: str | None = None,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> tuple[ChatResponse, RouteDecision]:
        """Route, call and meter one chat request."""
        decision = self.router.route(
            messages,
            requested_model=None if requested_model in (None, "", "auto") else requested_model,
            budget_remaining_usd=self.budget.remaining(project_id),
            available_providers=self.llm.available,
            enforce_guardrails=self.guardrails,
        )
        req = ChatRequest(
            messages=messages, model=decision.model, max_tokens=max_tokens, json_mode=json_mode
        )
        resp = await self.llm.chat(decision.provider, req, project_id=project_id)
        return resp, decision
