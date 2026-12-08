"""G1 write permissions, enforced independently of agent instructions."""

from enum import StrEnum
from typing import get_args

from routechat.agents.contracts import ROLE_ARTIFACT_KIND, ActorRole
from routechat.guardrails.errors import ScopeViolation


class Action(StrEnum):
    """Operations whose callers must pass the write-scope check."""

    create_task = "create_task"
    update_task = "update_task"
    bulk_update_tasks = "bulk_update_tasks"
    write_artifact = "write_artifact"
    add_decision = "add_decision"
    delete_project = "delete_project"
    delete_task = "delete_task"
    delete_artifact = "delete_artifact"


def enforce_scope(
    actor_role: str,
    action: Action,
    *,
    task_role: str | None = None,
    artifact_kind: str | None = None,
) -> None:
    """Allow only the actor's permitted operation, otherwise raise ScopeViolation."""
    if actor_role not in get_args(ActorRole):
        raise ScopeViolation("Unknown actor role")
    try:
        action = Action(action)
    except (ValueError, TypeError):
        raise ScopeViolation("Unknown write action") from None
    allowed = False
    match action:
        case Action.delete_project:
            raise ScopeViolation("Deleting a project is never permitted")
        case Action.delete_task | Action.delete_artifact | Action.bulk_update_tasks:
            allowed = actor_role == "user"
        case Action.create_task | Action.add_decision:
            allowed = actor_role in {"user", "lead"}
        case Action.update_task:
            allowed = actor_role in {"user", "lead"} or task_role == actor_role
        case Action.write_artifact:
            allowed = actor_role in {"user", "lead"} or artifact_kind == ROLE_ARTIFACT_KIND.get(
                actor_role
            )
    if not allowed:
        raise ScopeViolation(f"Actor {actor_role} is not permitted to {action.value} in this scope")
