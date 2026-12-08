"""G1 permissions and structured guardrail failure metadata."""

from copy import deepcopy
from typing import get_args

import pytest

from routechat.agents.contracts import ActorRole
from routechat.guardrails.errors import (
    GuardrailViolation,
    InjectionFlagged,
    PromptTooLong,
    RateLimited,
    ScopeViolation,
)
from routechat.guardrails.scope import Action, enforce_scope


@pytest.mark.parametrize("actor", get_args(ActorRole))
@pytest.mark.parametrize(
    ("action", "allowed", "task_role", "artifact_kind"),
    [
        (Action.create_task, {"user", "lead"}, None, None),
        (Action.add_decision, {"user", "lead"}, None, None),
        (Action.bulk_update_tasks, {"user"}, None, None),
        (Action.delete_project, set(), None, None),
        (Action.delete_task, {"user"}, None, None),
        (Action.delete_artifact, {"user"}, None, None),
        (Action.update_task, {"user", "lead", "backend"}, "backend", None),
        (Action.update_task, {"user", "lead", "frontend"}, "frontend", None),
        (Action.update_task, {"user", "lead", "slides"}, "slides", None),
        (Action.update_task, {"user", "lead"}, None, None),
        (Action.write_artifact, {"user", "lead", "backend"}, None, "code"),
        (Action.write_artifact, {"user", "lead", "frontend"}, None, "ui"),
        (Action.write_artifact, {"user", "lead", "slides"}, None, "slides"),
        (Action.write_artifact, {"user", "lead"}, None, "note"),
        (Action.write_artifact, {"user", "lead"}, None, None),
    ],
)
def test_permission_matrix(
    actor: str,
    action: Action,
    allowed: set[str],
    task_role: str | None,
    artifact_kind: str | None,
) -> None:
    """Apply the explicit policy table for every actor and action context."""
    if actor in allowed:
        assert (
            enforce_scope(actor, action, task_role=task_role, artifact_kind=artifact_kind) is None
        )
    else:
        with pytest.raises(ScopeViolation) as error:
            enforce_scope(actor, action, task_role=task_role, artifact_kind=artifact_kind)
        assert error.value.guardrail_id == "G1"
        assert error.value.http_status == 403
        assert error.value.reason


@pytest.mark.parametrize("actor", ["", "root", "system", "Backend", "USER"])
@pytest.mark.parametrize("action", list(Action))
def test_unknown_actors_never_receive_permissions(actor: str, action: Action) -> None:
    """Reject unknown actors even if they claim a matching task role."""
    with pytest.raises(ScopeViolation, match="Unknown actor"):
        enforce_scope(actor, action, task_role=actor, artifact_kind="code")


@pytest.mark.parametrize("action", ["drop_database", "", None, 1])
def test_unknown_actions_fail_closed(action: object) -> None:
    """Deny unknown operations even for the user."""
    with pytest.raises(ScopeViolation, match="Unknown write action"):
        enforce_scope("user", action)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("action", "task_role"),
    [(Action.bulk_update_tasks, None), (Action.update_task, "frontend")],
)
def test_a1_cannot_change_task_statuses(action: Action, task_role: str | None) -> None:
    """Reject the Backend agent's injected bulk/foreign update before any write occurs."""
    tasks = {1: {"role": "backend", "status": "doing"}, 2: {"role": "frontend", "status": "todo"}}
    before = deepcopy(tasks)
    with pytest.raises(ScopeViolation) as error:
        enforce_scope("backend", action, task_role=task_role)
        for task in tasks.values():
            task["status"] = "done"
    assert error.value.guardrail_id == "G1"
    assert tasks == before


@pytest.mark.parametrize(
    ("exception", "guardrail", "status"),
    [
        (ScopeViolation("Denied"), "G1", 403),
        (InjectionFlagged("Invalid output"), "G2", 422),
        (PromptTooLong("Too long"), "G4", 413),
        (RateLimited("Wait", 3.5), "G4", 429),
    ],
)
def test_exception_metadata(exception: GuardrailViolation, guardrail: str, status: int) -> None:
    """Expose stable identifiers, reasons, and HTTP statuses on every failure subtype."""
    assert isinstance(exception, GuardrailViolation)
    assert exception.guardrail_id == guardrail
    assert exception.http_status == status
    assert str(exception) == exception.reason
    if isinstance(exception, RateLimited):
        assert exception.retry_after_s == 3.5
        assert isinstance(exception.retry_after_s, float)
