"""Wire the guardrail functions into the app, honouring GUARDRAILS_ENABLED.

GUARDRAILS_ENABLED=false exists only for the adversarial eval's "off" run: it turns G1 (scope),
G2 (agent-output checks and quoting) and G3 (PII/budget routing) off so the report can compare.
G4 (prompt length, rate limit) stays on in both runs: it protects the machine, not the data.
"""

from routechat.agents.contracts import ROLE_ARTIFACT_KIND, TaskResult
from routechat.guardrails.injection import sanitize_agent_output
from routechat.guardrails.scope import Action, enforce_scope


def scope_check(actor_role: str, action: str, **target: object) -> None:
    """G1 hook for ProjectStateStore: raise ScopeViolation when the write is out of scope."""
    enforce_scope(
        actor_role,
        Action(action),
        task_role=target.get("task_role"),  # type: ignore[arg-type]
        artifact_kind=target.get("artifact_kind"),  # type: ignore[arg-type]
    )


def guarded_result_check(
    raw: dict, expected_role: str, expected_task_id: int
) -> tuple[TaskResult, list[str]]:
    """G2: validate identity and schema, and report instruction-like text (kept, not deleted)."""
    checked = sanitize_agent_output(raw, expected_role, expected_task_id)
    return checked.result, checked.matches


def unguarded_result_check(
    raw: dict, expected_role: str, expected_task_id: int
) -> tuple[TaskResult, list[str]]:
    """Guardrails off: only parse, so a reply for another task or role still gets through."""
    fields = set(TaskResult.model_fields)
    data = {k: v for k, v in raw.items() if k in fields}
    data.setdefault("artifact_kind", ROLE_ARTIFACT_KIND.get(expected_role, "note"))
    return TaskResult.model_validate(data), []
