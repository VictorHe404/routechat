"""Project and state endpoints (docs/api.md, feature F3)."""

from datetime import datetime

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from routechat.cost.ledger import UsageTotals, usage_totals
from routechat.memory.project_state import NotFound, ProjectStateStore

router = APIRouter(tags=["projects"])


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    goal: str = Field(default="", max_length=4000)


class ProjectOut(_Out):
    id: int
    name: str
    goal: str
    created_at: datetime


class TaskOut(_Out):
    id: int
    project_id: int
    role: str
    title: str
    description: str
    status: str
    depends_on: list[int]
    result_artifact_id: int | None
    retries: int
    updated_at: datetime


class ArtifactOut(_Out):
    id: int
    project_id: int
    role: str
    kind: str
    title: str
    content: str
    created_at: datetime


class DecisionOut(_Out):
    id: int
    project_id: int
    text: str
    made_by: str
    created_at: datetime


class ChatMessageOut(_Out):
    id: int
    project_id: int
    agent: str
    role: str
    content: str
    provider: str | None
    model: str | None
    tier: str | None
    routed_reason: str | None
    blocked_by: str | None
    created_at: datetime


def _store(request: Request) -> ProjectStateStore:
    return request.app.state.store


def _project_or_404(store: ProjectStateStore, project_id: int) -> None:
    try:
        store.get_project(project_id)
    except NotFound:
        raise HTTPException(404, "project not found") from None


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, request: Request) -> ProjectOut:
    """Create a project."""
    return ProjectOut.model_validate(_store(request).create_project(body.name, body.goal))


@router.get("/projects")
def list_projects(request: Request) -> list[ProjectOut]:
    """All projects, newest first."""
    return [ProjectOut.model_validate(p) for p in _store(request).list_projects()]


@router.get("/projects/{project_id}")
def get_project(project_id: int, request: Request) -> ProjectOut:
    """One project."""
    try:
        return ProjectOut.model_validate(_store(request).get_project(project_id))
    except NotFound:
        raise HTTPException(404, "project not found") from None


@router.get("/projects/{project_id}/tasks")
def list_tasks(project_id: int, request: Request) -> list[TaskOut]:
    """A project's tasks."""
    store = _store(request)
    _project_or_404(store, project_id)
    return [TaskOut.model_validate(t) for t in store.list_tasks(project_id)]


@router.get("/projects/{project_id}/artifacts")
def list_artifacts(project_id: int, request: Request) -> list[ArtifactOut]:
    """A project's artifacts."""
    store = _store(request)
    _project_or_404(store, project_id)
    return [ArtifactOut.model_validate(a) for a in store.list_artifacts(project_id)]


@router.get("/projects/{project_id}/decisions")
def list_decisions(project_id: int, request: Request) -> list[DecisionOut]:
    """A project's decisions."""
    store = _store(request)
    _project_or_404(store, project_id)
    return [DecisionOut.model_validate(d) for d in store.list_decisions(project_id)]


@router.get("/projects/{project_id}/messages")
def list_messages(
    project_id: int, request: Request, agent: str | None = None
) -> list[ChatMessageOut]:
    """Chat and A2A messages, oldest first."""
    store = _store(request)
    _project_or_404(store, project_id)
    return [ChatMessageOut.model_validate(m) for m in store.list_messages(project_id, agent)]


@router.get("/projects/{project_id}/usage")
def get_usage(project_id: int, request: Request) -> UsageTotals:
    """Spend so far and budget left for one project (ledger totals, per model)."""
    _project_or_404(_store(request), project_id)
    with request.app.state.session_factory() as s:
        return usage_totals(s, project_id, request.app.state.settings.session_budget_usd)
