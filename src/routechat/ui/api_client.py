"""Typed synchronous HTTP client for the complete docs/api.md contract."""

import json
from typing import Literal

import httpx
from pydantic import BaseModel, Field, JsonValue, RootModel, TypeAdapter, ValidationError

Agent = Literal["lead", "backend", "frontend", "slides"]
Role = Literal["backend", "frontend", "slides"]
TaskStatus = Literal["todo", "doing", "done", "failed"]
Guardrail = Literal["G1", "G2", "G3", "G4"]


class Health(BaseModel):
    """API health information."""

    status: str
    version: str
    env: str


class Readiness(BaseModel):
    """API readiness information."""

    status: str


class Model(BaseModel):
    """A registered provider/model choice."""

    provider: str
    model: str
    local: bool


class Project(BaseModel):
    """A durable project summary."""

    id: int
    name: str
    goal: str
    created_at: str


class Task(BaseModel):
    """A task assigned to a role agent."""

    id: int
    project_id: int
    role: Role
    title: str
    description: str
    status: TaskStatus
    depends_on: list[int]
    result_artifact_id: int | None
    retries: int
    updated_at: str


class Artifact(BaseModel):
    """A code, UI, slide, or note artifact."""

    id: int
    project_id: int
    role: str
    kind: Literal["code", "ui", "slides", "note"]
    title: str
    content: str
    created_at: str


class Decision(BaseModel):
    """A recorded project decision."""

    id: int
    project_id: int
    text: str
    made_by: str
    created_at: str


class ChatMessage(BaseModel):
    """A stored user, assistant, or A2A message."""

    id: int
    project_id: int
    agent: str
    role: Literal["user", "assistant", "a2a"]
    content: str
    provider: str | None = None
    model: str | None = None
    tier: str | None = None
    routed_reason: str | None = None
    blocked_by: Guardrail | None = None
    # Optional extension: the message schema omits this; the UI can use content instead.
    block_reason: str | None = None
    created_at: str


class ChatReply(BaseModel):
    """An assistant reply or a guardrail block, including rate-limit responses."""

    message_id: int | None = None
    reply: str
    provider: str | None = None
    model: str | None = None
    tier: str | None = None
    routed_reason: str | None = None
    blocked_by: Guardrail | None = None
    block_reason: str | None = None
    tasks_created: list[int] = Field(default_factory=list)


class ModelUsage(BaseModel):
    """Token and cost totals for one model."""

    provider: str
    model: str
    calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float


class UsageTotals(BaseModel):
    """Project totals and their per-model breakdown."""

    project_id: int
    calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    budget_usd: float
    budget_remaining_usd: float
    by_model: list[ModelUsage]


class DebugReply(RootModel[JsonValue]):
    """Preserve JSON from the dev hook, whose response schema is unspecified."""


class ApiError(Exception):
    """An unsuccessful API call; status zero denotes a transport failure."""

    def __init__(self, status: int, body: str) -> None:
        """Keep the HTTP status and response body available to callers."""
        super().__init__(f"RouteChat API error ({status}): {body}")
        self.status = status
        self.body = body


class ApiClient:
    """Call RouteChat endpoints with validated responses and bounded timeouts."""

    def __init__(self, api_base_url: str = "http://localhost:8000") -> None:
        """Create a reusable HTTP session with a ten-second default timeout."""
        self._http = httpx.Client(base_url=api_base_url.rstrip("/") + "/", timeout=10.0)

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()

    def _request[T](
        self,
        method: str,
        path: str,
        schema: type[T],
        *,
        body: dict[str, JsonValue] | None = None,
        params: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> T:
        try:
            response = self._http.request(method, path, json=body, params=params, timeout=timeout)
        except httpx.RequestError as exc:
            raise ApiError(0, "Cannot reach the RouteChat API. Please try again.") from exc
        if not response.is_success:
            raise ApiError(response.status_code, response.text)
        try:
            # The dev hook may return no content; its schema does not prescribe a body.
            payload = response.content or b"null"
            return TypeAdapter(schema).validate_json(payload)
        except ValidationError as exc:
            raise ApiError(
                response.status_code, "The API returned an unexpected response."
            ) from exc

    def get_health(self) -> Health:
        """Fetch API health and version information."""
        return self._request("GET", "/health", Health)

    def get_ready(self) -> Readiness:
        """Fetch readiness, raising ApiError when dependencies are unavailable."""
        return self._request("GET", "/ready", Readiness)

    def list_models(self) -> list[Model]:
        """List models registered on the server."""
        return self._request("GET", "/models", list[Model])

    def create_project(self, name: str, goal: str) -> Project:
        """Create a project from its name and goal."""
        return self._request("POST", "/projects", Project, body={"name": name, "goal": goal})

    def list_projects(self) -> list[Project]:
        """List projects newest first."""
        return self._request("GET", "/projects", list[Project])

    def get_project(self, project_id: int) -> Project:
        """Fetch one project."""
        return self._request("GET", f"/projects/{project_id}", Project)

    def list_tasks(self, project_id: int) -> list[Task]:
        """List project tasks by id."""
        return self._request("GET", f"/projects/{project_id}/tasks", list[Task])

    def list_artifacts(self, project_id: int) -> list[Artifact]:
        """List project artifacts newest first."""
        return self._request("GET", f"/projects/{project_id}/artifacts", list[Artifact])

    def list_decisions(self, project_id: int) -> list[Decision]:
        """List project decisions newest first."""
        return self._request("GET", f"/projects/{project_id}/decisions", list[Decision])

    def list_messages(self, project_id: int, agent: Agent | None = None) -> list[ChatMessage]:
        """List messages oldest first, optionally filtering by agent."""
        params = {"agent": agent} if agent is not None else None
        return self._request(
            "GET", f"/projects/{project_id}/messages", list[ChatMessage], params=params
        )

    def get_usage(self, project_id: int) -> UsageTotals:
        """Fetch project usage and budget totals."""
        return self._request("GET", f"/projects/{project_id}/usage", UsageTotals)

    def chat(self, project_id: int, agent: Agent, message: str, model: str = "auto") -> ChatReply:
        """Send a chat turn with a 180-second timeout, normalizing G4 rate limits."""
        try:
            return self._request(
                "POST",
                f"/projects/{project_id}/chat",
                ChatReply,
                body={"agent": agent, "message": message, "model": model},
                timeout=180.0,
            )
        except ApiError as exc:
            if exc.status != 429:
                raise
            try:
                data = json.loads(exc.body)
            except (ValueError, TypeError):
                data = {}
            reason = data.get("block_reason") if isinstance(data, dict) else None
            if not isinstance(reason, str) or not reason:
                reason = "Too many requests. Please wait a moment and try again."
            return ChatReply(reply=reason, blocked_by="G4", block_reason=reason)

    def inject_agent_output(
        self, project_id: int, task_id: int, raw_result: JsonValue
    ) -> DebugReply:
        """Call the development-only agent-output hook without assuming its response shape."""
        return self._request(
            "POST",
            "/debug/inject_agent_output",
            DebugReply,
            body={"project_id": project_id, "task_id": task_id, "raw_result": raw_result},
        )
