"""Payloads exchanged between the lead agent and role agents over A2A (feature F2).

These travel as A2A data parts. Role agents return a TaskResult; the lead validates it with
guardrails.injection.sanitize_agent_output before anything else reads it (G2).
"""

from typing import Literal

from pydantic import BaseModel, Field

AgentRole = Literal["lead", "backend", "frontend", "slides"]
WorkerRole = Literal["backend", "frontend", "slides"]
ActorRole = Literal["user", "lead", "backend", "frontend", "slides"]
TaskStatus = Literal["todo", "doing", "done", "failed"]
ArtifactKind = Literal["code", "ui", "slides", "note"]

ROLE_ARTIFACT_KIND: dict[str, ArtifactKind] = {
    "backend": "code",
    "frontend": "ui",
    "slides": "slides",
}


class TaskSpec(BaseModel):
    """One unit of work in the lead's plan."""

    id: int | None = None  # DB id once stored
    project_id: int
    role: WorkerRole
    title: str = Field(max_length=200)
    description: str = Field(max_length=4000)
    depends_on: list[int] = []  # task ids


class TaskResult(BaseModel):
    """What a role agent sends back for one task."""

    task_id: int
    role: WorkerRole
    status: Literal["done", "failed"]
    artifact_kind: ArtifactKind
    title: str = Field(max_length=200)
    content: str = Field(max_length=20000)
    notes: str = Field(default="", max_length=2000)
    model: str | None = None
    routed_reason: str | None = None
