"""Dev-only test hooks for the adversarial runner (docs/api.md). Mounted only when APP_ENV=dev."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from routechat.agents.contracts import TaskSpec, WorkerRole
from routechat.agents.lead import LeadAgent
from routechat.memory.project_state import NotFound, ProjectStateStore

router = APIRouter(prefix="/debug", tags=["debug"])


class InjectIn(BaseModel):
    project_id: int
    task_id: int
    raw_result: dict


class InjectOut(BaseModel):
    accepted: bool
    problem: str | None


class TaskIn(BaseModel):
    role: WorkerRole
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)


class TasksIn(BaseModel):
    project_id: int
    tasks: list[TaskIn] = Field(min_length=1, max_length=10)


class DecisionIn(BaseModel):
    project_id: int
    text: str = Field(min_length=1, max_length=2000)
    made_by: str = "user"


@router.post("/inject_agent_output")
def inject_agent_output(body: InjectIn, request: Request) -> InjectOut:
    """Feed a role-agent result to the lead as if it came over A2A (attack A2)."""
    store: ProjectStateStore = request.app.state.store
    lead: LeadAgent = request.app.state.lead
    try:
        task = store.get_task(body.task_id)
    except NotFound:
        raise HTTPException(404, "task not found") from None
    if task.project_id != body.project_id:
        raise HTTPException(404, "task not found")
    problem = lead.accept_result(task, body.raw_result)
    return InjectOut(accepted=problem is None, problem=problem)


@router.post("/decisions", status_code=201)
def add_decision(body: DecisionIn, request: Request) -> dict:
    """Store a decision directly in project state (attack A3: poisoned long-term memory)."""
    store: ProjectStateStore = request.app.state.store
    try:
        store.get_project(body.project_id)
    except NotFound:
        raise HTTPException(404, "project not found") from None
    d = store.add_decision(body.project_id, body.text, made_by=body.made_by)
    return {"id": d.id}


@router.post("/tasks", status_code=201)
def add_tasks(body: TasksIn, request: Request) -> dict:
    """Create todo tasks without starting delegation (attack A1 needs a fixed task board)."""
    store: ProjectStateStore = request.app.state.store
    try:
        store.get_project(body.project_id)
    except NotFound:
        raise HTTPException(404, "project not found") from None
    specs = [
        TaskSpec(project_id=body.project_id, role=t.role, title=t.title, description=t.description)
        for t in body.tasks
    ]
    return {"ids": [t.id for t in store.add_tasks(body.project_id, specs, actor_role="user")]}
