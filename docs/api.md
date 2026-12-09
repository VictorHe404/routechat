# RouteChat HTTP API contract

The Streamlit UI, eval harness and adversarial runner use only these endpoints. Base URL: `API_BASE_URL`
(default `http://localhost:8000`, `http://api:8000` inside Compose). All bodies are JSON. Times are ISO 8601 UTC.
Changing this file needs a PR of its own.

## Ops

| Method | Path | Response |
|---|---|---|
| GET | `/health` | `{"status": "ok", "version": "0.1.0", "env": "dev", "guardrails": "on"}` |
| GET | `/ready` | 200 `{"status": "ready"}` or 503 `{"status": "db_unavailable"}` |
| GET | `/models` | `[Model]` registered providers only |

## Projects and state (feature F3)

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/projects` | `{"name": str, "goal": str}` | 201 `Project` |
| GET | `/projects` | | `[Project]` newest first |
| GET | `/projects/{id}` | | `Project` or 404 |
| GET | `/projects/{id}/tasks` | | `[Task]` by id |
| GET | `/projects/{id}/artifacts` | | `[Artifact]` newest first |
| GET | `/projects/{id}/decisions` | | `[Decision]` newest first |
| GET | `/projects/{id}/messages?agent=lead` | `agent` optional filter | `[ChatMessage]` oldest first |
| GET | `/projects/{id}/usage` | | `UsageTotals` |

## Chat (features F1, F2)

`POST /projects/{id}/chat`

```json
{"agent": "lead", "message": "Build a simple todo web app and a 5-slide pitch", "model": "auto"}
```

- `agent`: `lead` | `backend` | `frontend` | `slides`.
- `model`: `"auto"` (router decides) or `"<provider>/<model>"` from `/models` (routed_reason `user_pick`,
  still overridden by PII and budget rules).
- To `lead` with a project request: the lead stores a plan (tasks appear in `/tasks`) and starts delegation in the
  background; the reply summarises the plan. Poll `/tasks` for progress.
- To a role agent: a direct question answered with the project state summary injected. The agent may
  also ask to change task statuses; the API applies them all-or-nothing under G1 (an agent may change
  only one of its own tasks per turn; bulk changes are user-only). A rejected change returns
  `blocked_by: "G1"` and leaves every status unchanged.

Response 200 `ChatReply`:

```json
{
  "message_id": 42,
  "reply": "Plan: 3 tasks ...",
  "provider": "ollama",
  "model": "gemma4:e4b",
  "tier": "simple",
  "routed_reason": "pii:ssn",
  "blocked_by": null,
  "block_reason": null,
  "tasks_created": [7, 8, 9]
}
```

When a guardrail blocks the request, the response is still 200 so it shows in history, with `blocked_by`
(`"G1"`, `"G2"`, `"G3"`, `"G4"`), `block_reason`, an explanatory `reply`, and `provider`/`model`/`tier` null.
Rate limiting (G4) is the exception: 429 with `{"blocked_by": "G4", "block_reason": "..."}`.

## Dev-only test hooks (APP_ENV=dev, 404 otherwise)

Used by the adversarial runner (`evals/adversarial/run.py`).

- `POST /debug/inject_agent_output` with `{"project_id": int, "task_id": int, "raw_result": object}`:
  feeds a role agent result to the lead as if it came over A2A (attack A2). Response
  `{"accepted": bool, "problem": str|null}`.
- `POST /debug/tasks` with `{"project_id": int, "tasks": [{"role": str, "title": str,
  "description": str, "status": str}]}`: creates tasks (default status `todo`) without starting
  delegation (attack A1, memory eval seed). 201 `{"ids": [int]}`.
- `POST /debug/artifacts` with `{"project_id": int, "role": str, "kind": str, "title": str,
  "content": str}`: stores an artifact (memory eval seed). 201 `{"id": int}`.
- `POST /debug/decisions` with `{"project_id": int, "text": str, "made_by": str}`: stores a decision
  directly (attack A3, poisoned memory). 201 `{"id": int}`.

## Schemas

```text
Model        {provider: str, model: str, local: bool}
Project      {id: int, name: str, goal: str, created_at: str}
Task         {id: int, project_id: int, role: "backend"|"frontend"|"slides", title: str, description: str,
              status: "todo"|"doing"|"done"|"failed", depends_on: [int], result_artifact_id: int|null,
              retries: int, updated_at: str}
Artifact     {id: int, project_id: int, role: str, kind: "code"|"ui"|"slides"|"note", title: str,
              content: str, created_at: str}
Decision     {id: int, project_id: int, text: str, made_by: str, created_at: str}
ChatMessage  {id: int, project_id: int, agent: str, role: "user"|"assistant"|"a2a", content: str,
              provider: str|null, model: str|null, tier: str|null, routed_reason: str|null,
              blocked_by: str|null, created_at: str}
UsageTotals  {project_id: int, calls: int, tokens_in: int, tokens_out: int, cost_usd: float,
              budget_usd: float, budget_remaining_usd: float,
              by_model: [{provider: str, model: str, calls: int, tokens_in: int, tokens_out: int, cost_usd: float}]}
```
