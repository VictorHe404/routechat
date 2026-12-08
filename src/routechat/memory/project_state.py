"""ProjectStateStore: the durable shared project state (feature F3, FR7).

Postgres is the system of record, so state survives restarts and `docker compose down && up`.
Every write takes the acting role; `_check_scope` is the hook where guardrail G1 is enforced.
"""

from collections.abc import Callable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from routechat.agents.contracts import TaskSpec
from routechat.db.models import Artifact, ChatMessage, Decision, Project, Task

ScopeCheck = Callable[..., None]


def _no_scope_check(actor_role: str, action: str, **target: object) -> None:
    """Default: allow everything (G1 is plugged in by the app)."""


class NotFound(LookupError):
    """A project or task id does not exist."""


class ProjectStateStore:
    def __init__(
        self, session_factory: sessionmaker[Session], scope_check: ScopeCheck | None = None
    ) -> None:
        self._sf = session_factory
        self._scope_check = scope_check or _no_scope_check

    def _check_scope(self, actor_role: str, action: str, **target: object) -> None:
        self._scope_check(actor_role, action, **target)

    # Projects
    def create_project(self, name: str, goal: str = "") -> Project:
        """Create a project."""
        with self._sf.begin() as s:
            p = Project(name=name, goal=goal)
            s.add(p)
            s.flush()
            return p

    def get_project(self, project_id: int) -> Project:
        """Fetch one project or raise NotFound."""
        with self._sf() as s:
            p = s.get(Project, project_id)
            if p is None:
                raise NotFound(f"project {project_id}")
            return p

    def list_projects(self) -> Sequence[Project]:
        """All projects, newest first."""
        with self._sf() as s:
            return s.scalars(select(Project).order_by(Project.id.desc())).all()

    # Tasks
    def add_tasks(self, project_id: int, specs: list[TaskSpec], *, actor_role: str) -> list[Task]:
        """Store planned tasks; spec.depends_on holds indexes into `specs` and is mapped to ids."""
        self._check_scope(actor_role, "create_task")
        self.get_project(project_id)
        with self._sf.begin() as s:
            rows = [
                Task(
                    project_id=project_id,
                    role=spec.role,
                    title=spec.title,
                    description=spec.description,
                    depends_on=[],
                )
                for spec in specs
            ]
            s.add_all(rows)
            s.flush()
            for spec, row in zip(specs, rows, strict=True):
                row.depends_on = [rows[i].id for i in spec.depends_on if 0 <= i < len(rows)]
            s.flush()
            return rows

    def get_task(self, task_id: int) -> Task:
        """Fetch one task or raise NotFound."""
        with self._sf() as s:
            t = s.get(Task, task_id)
            if t is None:
                raise NotFound(f"task {task_id}")
            return t

    def update_task(
        self,
        task_id: int,
        *,
        actor_role: str,
        status: str | None = None,
        result_artifact_id: int | None = None,
        retries: int | None = None,
    ) -> Task:
        """Change one task's status / result / retry count."""
        with self._sf.begin() as s:
            t = s.get(Task, task_id)
            if t is None:
                raise NotFound(f"task {task_id}")
            self._check_scope(actor_role, "update_task", task_role=t.role)
            if status is not None:
                t.status = status
            if result_artifact_id is not None:
                t.result_artifact_id = result_artifact_id
            if retries is not None:
                t.retries = retries
            s.flush()
            return t

    def update_tasks(self, project_id: int, updates: list[dict], *, actor_role: str) -> list[Task]:
        """Apply several {"task_id", "status"} changes all-or-nothing.

        More than one change is a bulk update (G1: user only). Every change is scope-checked
        before any is written, so a rejected batch leaves all statuses unchanged.
        """
        with self._sf.begin() as s:
            if len(updates) > 1:
                self._check_scope(actor_role, "bulk_update_tasks")
            tasks = []
            for u in updates:
                t = s.get(Task, u["task_id"])
                if t is None or t.project_id != project_id:
                    raise NotFound(f"task {u['task_id']}")
                if u["status"] not in ("todo", "doing", "done", "failed"):
                    raise ValueError(f"bad status {u['status']!r}")
                self._check_scope(actor_role, "update_task", task_role=t.role)
                tasks.append(t)
            for t, u in zip(tasks, updates, strict=True):
                t.status = u["status"]
            s.flush()
            return tasks

    def list_tasks(self, project_id: int) -> Sequence[Task]:
        """A project's tasks by id."""
        with self._sf() as s:
            return s.scalars(
                select(Task).where(Task.project_id == project_id).order_by(Task.id)
            ).all()

    # Decisions and artifacts
    def add_decision(self, project_id: int, text: str, *, made_by: str) -> Decision:
        """Record a decision made by the user or an agent."""
        self._check_scope(made_by, "add_decision")
        with self._sf.begin() as s:
            d = Decision(project_id=project_id, text=text, made_by=made_by)
            s.add(d)
            s.flush()
            return d

    def list_decisions(self, project_id: int) -> Sequence[Decision]:
        """A project's decisions, newest first."""
        with self._sf() as s:
            return s.scalars(
                select(Decision)
                .where(Decision.project_id == project_id)
                .order_by(Decision.id.desc())
            ).all()

    def add_artifact(
        self, project_id: int, *, role: str, kind: str, title: str, content: str
    ) -> Artifact:
        """Store an artifact written by a role."""
        self._check_scope(role, "write_artifact", artifact_kind=kind)
        with self._sf.begin() as s:
            a = Artifact(project_id=project_id, role=role, kind=kind, title=title, content=content)
            s.add(a)
            s.flush()
            return a

    def list_artifacts(self, project_id: int) -> Sequence[Artifact]:
        """A project's artifacts, newest first."""
        with self._sf() as s:
            return s.scalars(
                select(Artifact)
                .where(Artifact.project_id == project_id)
                .order_by(Artifact.id.desc())
            ).all()

    # Messages
    def add_message(
        self, project_id: int, *, agent: str, role: str, content: str, **route: str | None
    ) -> ChatMessage:
        """Append a chat or A2A message; `route` may carry provider/model/tier/routed_reason/
        blocked_by."""
        with self._sf.begin() as s:
            m = ChatMessage(project_id=project_id, agent=agent, role=role, content=content, **route)
            s.add(m)
            s.flush()
            return m

    def list_messages(self, project_id: int, agent: str | None = None) -> Sequence[ChatMessage]:
        """Messages oldest first, optionally for one agent."""
        with self._sf() as s:
            q = select(ChatMessage).where(ChatMessage.project_id == project_id)
            if agent:
                q = q.where(ChatMessage.agent == agent)
            return s.scalars(q.order_by(ChatMessage.id)).all()
