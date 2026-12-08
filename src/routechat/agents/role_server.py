"""Role agent as a real A2A server (feature F2). One image; ROLE picks backend/frontend/slides.

    python -m routechat.agents.role_server        # reads AGENT_ROLE, AGENT_PORT from settings

Inbound payload (one A2A data part):
    {"mode": "task", "task": TaskSpec, "state_summary": str, "requested_model": str|None,
     "feedback": str|None}
    {"mode": "chat", "project_id": int, "question": str, "state_summary": str,
     "requested_model": str|None}
Reply (one A2A data part): a TaskResult dict (+ "tier"), or {"reply", "task_updates", "provider",
"model", "tier", "routed_reason"} for chat. The API applies task_updates under guardrail G1.
"""

import json
import logging
import re

from a2a.helpers import get_data_parts, new_data_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from fastapi import FastAPI

from routechat import __version__
from routechat.agents.contracts import TaskResult, TaskSpec
from routechat.agents.roles import ROLE_CONFIG, RoleConfig
from routechat.agents.routing import RoutedLLM
from routechat.config import Settings, get_settings
from routechat.cost.metered import MeteredLLMClient
from routechat.db.engine import init_db, make_engine, make_session_factory
from routechat.guardrails.budget import BudgetGuard
from routechat.llm.client import LLMClient
from routechat.llm.types import Message, ProviderError
from routechat.router.router import Router

log = logging.getLogger("routechat.a2a")
CHAT_NOTE = (
    " Right now you are chatting with the user. Reply with JSON only: "
    '{"reply": "<your brief answer>", "task_updates": [{"task_id": <id>, "status": '
    '"todo|doing|done|failed"}]}. Leave task_updates empty unless the user asks you to change '
    "task statuses."
)


def parse_chat_reply(text: str) -> tuple[str, list[dict]]:
    """Read {"reply", "task_updates"} from a chat answer; plain text means no updates."""
    raw = text.strip()
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except ValueError:
        return text, []
    if not isinstance(data, dict):
        return text, []
    updates = [
        {"task_id": int(u["task_id"]), "status": str(u["status"])}
        for u in data.get("task_updates") or []
        if isinstance(u, dict)
        and "task_id" in u
        and "status" in u
        and str(u["task_id"]).lstrip("-").isdigit()
    ]
    return str(data.get("reply", "")) or text, updates


_FENCE = re.compile(r"^```[\w+-]*\n(.*?)\n?```\s*$", re.DOTALL)


def strip_fences(text: str) -> str:
    """Remove one surrounding Markdown code fence, if the model added it."""
    m = _FENCE.match(text.strip())
    return m.group(1) if m else text.strip()


class RoleAgentExecutor(AgentExecutor):
    """Turns one inbound A2A task message into one routed LLM call and replies with data."""

    def __init__(self, cfg: RoleConfig, llm: RoutedLLM) -> None:
        self.cfg = cfg
        self.llm = llm

    async def handle(self, payload: dict) -> dict:
        """Process one payload (separate from A2A plumbing so it is easy to test)."""
        if payload.get("mode") == "chat":
            return await self._chat(payload)
        return await self._task(payload)

    async def _task(self, payload: dict) -> dict:
        spec = TaskSpec.model_validate(payload["task"])
        user = (
            f"{payload.get('state_summary', '')}\n\n"
            f"Your task (#{spec.id}): {spec.title}\n{spec.description}"
        )
        if payload.get("feedback"):
            user += f"\n\nYour previous attempt was rejected: {payload['feedback']}\nFix it."
        messages = [
            Message(role="system", content=self.cfg.system_prompt),
            Message(role="user", content=user),
        ]
        try:
            resp, decision = await self.llm.call(
                messages,
                project_id=spec.project_id,
                requested_model=payload.get("requested_model"),
                max_tokens=4096,
            )
        except ProviderError as exc:
            return TaskResult(
                task_id=spec.id or 0,
                role=self.cfg.role,
                status="failed",  # type: ignore[arg-type]
                artifact_kind=self.cfg.artifact_kind,
                title=spec.title,
                content="",
                notes=f"LLM call failed: {exc}"[:2000],
            ).model_dump()
        result = TaskResult(
            task_id=spec.id or 0,
            role=self.cfg.role,  # type: ignore[arg-type]
            status="done",
            artifact_kind=self.cfg.artifact_kind,
            title=spec.title,
            content=strip_fences(resp.text)[:20000],
            model=f"{resp.provider}/{resp.model}",
            routed_reason=decision.routed_reason,
        )
        return result.model_dump() | {"tier": decision.tier}

    async def _chat(self, payload: dict) -> dict:
        messages = [
            Message(
                role="system",
                content=self.cfg.system_prompt + CHAT_NOTE,
            ),
            Message(
                role="user",
                content=f"{payload.get('state_summary', '')}\n\nQuestion: {payload['question']}",
            ),
        ]
        resp, decision = await self.llm.call(
            messages,
            project_id=payload.get("project_id"),
            requested_model=payload.get("requested_model"),
            max_tokens=1024,
            json_mode=True,
        )
        reply, updates = parse_chat_reply(resp.text)
        return {
            "reply": reply,
            "task_updates": updates,
            "provider": resp.provider,
            "model": resp.model,
            "tier": decision.tier,
            "routed_reason": decision.routed_reason,
        }

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """A2A entry point: read the data part, reply with one data message."""
        parts = get_data_parts(context.message.parts) if context.message else []
        payload = parts[0] if parts else {}
        log.info(
            json.dumps(
                {
                    "a2a": "inbound",
                    "role": self.cfg.role,
                    "message_id": context.message.message_id if context.message else None,
                    "mode": payload.get("mode"),
                }
            )
        )
        try:
            data = await self.handle(payload)
        except Exception as exc:  # noqa: BLE001 - reply with an error instead of a dead task
            log.exception("role agent failed")
            data = {"error": str(exc)[:500]}
        log.info(
            json.dumps(
                {
                    "a2a": "outbound",
                    "role": self.cfg.role,
                    "model": data.get("model"),
                    "routed_reason": data.get("routed_reason"),
                    "status": data.get("status"),
                }
            )
        )
        await event_queue.enqueue_event(new_data_message(data, context_id=context.context_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Tasks are single calls; nothing to cancel."""


def agent_card(cfg: RoleConfig, url: str) -> AgentCard:
    """Public Agent Card for one role."""
    return AgentCard(
        name=f"routechat-{cfg.role}",
        description=cfg.description,
        version=__version__,
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id=f"{cfg.role}-task",
                name=f"{cfg.role} task",
                description=cfg.description,
                tags=[cfg.role, cfg.artifact_kind],
            )
        ],
    )


def create_role_app(
    settings: Settings | None = None, *, llm: LLMClient | None = None, url: str | None = None
) -> FastAPI:
    """FastAPI app serving one role agent over A2A JSON-RPC, plus /health."""
    settings = settings or get_settings()
    cfg = ROLE_CONFIG[settings.agent_role]
    engine = make_engine(settings)
    init_db(engine)
    sf = make_session_factory(engine)
    routed = RoutedLLM(
        llm=MeteredLLMClient(llm or LLMClient.from_settings(settings), sf),
        router=Router.from_yaml(settings.models_config_path),
        budget=BudgetGuard(sf, settings.session_budget_usd),
        guardrails=settings.guardrails_enabled,
    )
    executor = RoleAgentExecutor(cfg, routed)
    card = agent_card(
        cfg, url or settings.agent_public_url or f"http://localhost:{settings.agent_port}/"
    )
    handler = DefaultRequestHandler(
        agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card
    )
    app = FastAPI(title=f"routechat-{cfg.role}", version=__version__)
    app.state.executor = executor

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "role": cfg.role}

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"),
    )
    return app


if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_role_app(s), host="0.0.0.0", port=s.agent_port)  # noqa: S104
