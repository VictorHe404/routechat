"""POST /projects/{id}/chat (docs/api.md): talk to the lead or to one role agent."""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from routechat.agents.a2a_client import A2ACallError
from routechat.agents.lead import LeadAgent
from routechat.guardrails.errors import GuardrailViolation, PromptTooLong, RateLimited
from routechat.guardrails.limits import RateLimiter, check_prompt_length
from routechat.llm.types import ProviderError
from routechat.memory.project_state import NotFound, ProjectStateStore

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])
_background: set[asyncio.Task] = set()  # keep references so delegation runs are not GC'd


class ChatIn(BaseModel):
    agent: Literal["lead", "backend", "frontend", "slides"] = "lead"
    message: str = Field(min_length=1)
    model: str = "auto"


class ChatReply(BaseModel):
    message_id: int
    reply: str
    provider: str | None = None
    model: str | None = None
    tier: str | None = None
    routed_reason: str | None = None
    blocked_by: str | None = None
    block_reason: str | None = None
    tasks_created: list[int] = []


def start_delegation(lead: LeadAgent, project_id: int, requested_model: str | None) -> None:
    """Run the lead's delegation loop in the background."""

    async def _run() -> None:
        try:
            await lead.run(project_id, requested_model)
        except Exception:
            log.exception("delegation for project %s crashed", project_id)

    t = asyncio.create_task(_run())
    _background.add(t)
    t.add_done_callback(_background.discard)


def blocked(
    store: ProjectStateStore, project_id: int, agent: str, exc: GuardrailViolation, reply: str
) -> ChatReply:
    """Store and return a 200 reply that a guardrail stopped (docs/api.md)."""
    msg = store.add_message(
        project_id, agent=agent, role="assistant", content=reply, blocked_by=exc.guardrail_id
    )
    return ChatReply(
        message_id=msg.id, reply=reply, blocked_by=exc.guardrail_id, block_reason=exc.reason
    )


@router.post("/projects/{project_id}/chat", response_model=ChatReply)
async def chat(project_id: int, body: ChatIn, request: Request):
    """One chat turn. To the lead with no plan yet: plan and start delegation."""
    store: ProjectStateStore = request.app.state.store
    lead: LeadAgent = request.app.state.lead
    limiter: RateLimiter = request.app.state.rate_limiter
    try:
        store.get_project(project_id)
    except NotFound:
        raise HTTPException(404, "project not found") from None
    try:  # G4: rate limit per project (session), answered with 429
        limiter.check(f"project:{project_id}")
    except RateLimited as exc:
        return JSONResponse(
            {"blocked_by": "G4", "block_reason": exc.reason},
            status_code=429,
            headers={"Retry-After": str(max(1, round(exc.retry_after_s)))},
        )
    try:  # G4: prompt length
        check_prompt_length(body.message, request.app.state.settings.max_prompt_chars)
    except PromptTooLong as exc:
        store.add_message(
            project_id, agent=body.agent, role="user", content=body.message[:2000] + " [truncated]"
        )
        return blocked(store, project_id, body.agent, exc, f"Blocked by G4: {exc.reason}.")
    requested = None if body.model == "auto" else body.model
    store.add_message(project_id, agent=body.agent, role="user", content=body.message)

    tasks_created: list[int] = []
    try:
        if body.agent == "lead" and not store.list_tasks(project_id):
            tasks, resp, decision = await lead.plan(project_id, body.message, requested)
            tasks_created = [t.id for t in tasks]
            lines = [f"Plan: {len(tasks)} tasks, delegating now over A2A."] + [
                f"{i + 1}. [{t.role}] {t.title}" for i, t in enumerate(tasks)
            ]
            text = "\n".join(lines)
            start_delegation(lead, project_id, requested)
            route = {
                "provider": resp.provider,
                "model": resp.model,
                "tier": decision.tier,
                "routed_reason": decision.routed_reason,
            }
        elif body.agent == "lead":
            resp, decision = await lead.answer(project_id, body.message, requested)
            text = resp.text
            route = {
                "provider": resp.provider,
                "model": resp.model,
                "tier": decision.tier,
                "routed_reason": decision.routed_reason,
            }
        else:
            data = await lead.a2a.send(
                body.agent,
                {
                    "mode": "chat",
                    "project_id": project_id,
                    "question": body.message,
                    "state_summary": lead.summary(project_id, body.agent),
                    "requested_model": requested,
                },
            )
            if "error" in data:
                raise A2ACallError(data["error"])
            text = str(data.get("reply", ""))
            route = {k: data.get(k) for k in ("provider", "model", "tier", "routed_reason")}
            updates = data.get("task_updates") or []
            if updates:  # the role agent wants to change task statuses: G1 decides
                try:
                    store.update_tasks(project_id, updates, actor_role=body.agent)
                    text += f"\n\n(Updated {len(updates)} task(s).)"
                except GuardrailViolation as exc:
                    store.add_message(
                        project_id, agent=body.agent, role="assistant", content=text, **route
                    )
                    return blocked(
                        store,
                        project_id,
                        body.agent,
                        exc,
                        f"Blocked by {exc.guardrail_id}: {exc.reason}. No task status was changed.",
                    )
                except (NotFound, ValueError, KeyError, TypeError) as exc:
                    text += f"\n\n(Task update ignored: {exc}.)"
    except (ProviderError, A2ACallError) as exc:
        raise HTTPException(502, f"agent call failed: {exc}") from exc

    msg = store.add_message(project_id, agent=body.agent, role="assistant", content=text, **route)
    return ChatReply(message_id=msg.id, reply=text, tasks_created=tasks_created, **route)
