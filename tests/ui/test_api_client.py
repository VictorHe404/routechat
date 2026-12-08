"""HTTP contract coverage with respx; no backend or external services required."""

import json
from collections.abc import Iterator

import httpx
import pytest
import respx

from routechat.ui.api_client import (
    ApiClient,
    ApiError,
    Artifact,
    ChatMessage,
    ChatReply,
    DebugReply,
    Decision,
    Health,
    Model,
    Project,
    Readiness,
    Task,
    UsageTotals,
)

_BASE = "https://routechat.test"
_TIME = "2026-12-07T20:00:00Z"
# Synthetic HTTP fixtures deliberately independent of production model catalogs.
_LOCAL_MODEL = {"provider": "ollama", "model": "fixture-local", "local": True}
_CLOUD_MODEL = {"provider": "nim", "model": "fixture/cloud", "local": False}
_CLOUD_PICK = f"{_CLOUD_MODEL['provider']}/{_CLOUD_MODEL['model']}"
_PROJECT = {"id": 1, "name": "Demo", "goal": "Build a todo app", "created_at": _TIME}
_TASK = {
    "id": 7,
    "project_id": 1,
    "role": "backend",
    "title": "Build API",
    "description": "Todo API",
    "status": "doing",
    "depends_on": [],
    "result_artifact_id": None,
    "retries": 1,
    "updated_at": _TIME,
}
_ARTIFACT = {
    "id": 3,
    "project_id": 1,
    "role": "backend",
    "kind": "code",
    "title": "API",
    "content": "print('demo')",
    "created_at": _TIME,
}
_DECISION = {
    "id": 4,
    "project_id": 1,
    "text": "Keep it small",
    "made_by": "lead",
    "created_at": _TIME,
}
_MESSAGE = {
    "id": 5,
    "project_id": 1,
    "agent": "lead",
    "role": "assistant",
    "content": "Working on it",
    "provider": _LOCAL_MODEL["provider"],
    "model": _LOCAL_MODEL["model"],
    "tier": "simple",
    "routed_reason": "tier:simple",
    "blocked_by": None,
    "created_at": _TIME,
}
_USAGE = {
    "project_id": 1,
    "calls": 1,
    "tokens_in": 10,
    "tokens_out": 20,
    "cost_usd": 0.001,
    "budget_usd": 0.5,
    "budget_remaining_usd": 0.499,
    "by_model": [
        {
            "provider": _CLOUD_MODEL["provider"],
            "model": _CLOUD_MODEL["model"],
            "calls": 1,
            "tokens_in": 10,
            "tokens_out": 20,
            "cost_usd": 0.001,
        }
    ],
}
_REPLY = {
    "message_id": 6,
    "reply": "Plan ready",
    "provider": _LOCAL_MODEL["provider"],
    "model": _LOCAL_MODEL["model"],
    "tier": "simple",
    "routed_reason": "tier:simple",
    "blocked_by": None,
    "block_reason": None,
    "tasks_created": [7],
}


@pytest.fixture
def client() -> Iterator[ApiClient]:
    """Create a reusable HTTP client and close it after each test."""
    api = ApiClient(_BASE)
    yield api
    api.close()


@pytest.mark.parametrize(
    ("method", "path", "function", "args", "kwargs", "body", "payload", "schema", "status"),
    [
        (
            "GET",
            "/health",
            "get_health",
            (),
            {},
            None,
            {"status": "ok", "version": "0.1.0", "env": "dev"},
            Health,
            200,
        ),
        ("GET", "/ready", "get_ready", (), {}, None, {"status": "ready"}, Readiness, 200),
        (
            "GET",
            "/models",
            "list_models",
            (),
            {},
            None,
            [{"provider": _LOCAL_MODEL["provider"], "model": _LOCAL_MODEL["model"], "local": True}],
            Model,
            200,
        ),
        (
            "POST",
            "/projects",
            "create_project",
            ("Demo", "Build a todo app"),
            {},
            {"name": "Demo", "goal": "Build a todo app"},
            _PROJECT,
            Project,
            201,
        ),
        ("GET", "/projects", "list_projects", (), {}, None, [_PROJECT], Project, 200),
        ("GET", "/projects/1", "get_project", (1,), {}, None, _PROJECT, Project, 200),
        ("GET", "/projects/1/tasks", "list_tasks", (1,), {}, None, [_TASK], Task, 200),
        (
            "GET",
            "/projects/1/artifacts",
            "list_artifacts",
            (1,),
            {},
            None,
            [_ARTIFACT],
            Artifact,
            200,
        ),
        (
            "GET",
            "/projects/1/decisions",
            "list_decisions",
            (1,),
            {},
            None,
            [_DECISION],
            Decision,
            200,
        ),
        (
            "GET",
            "/projects/1/messages",
            "list_messages",
            (1,),
            {},
            None,
            [_MESSAGE],
            ChatMessage,
            200,
        ),
        (
            "GET",
            "/projects/1/messages?agent=lead",
            "list_messages",
            (1,),
            {"agent": "lead"},
            None,
            [_MESSAGE],
            ChatMessage,
            200,
        ),
        ("GET", "/projects/1/usage", "get_usage", (1,), {}, None, _USAGE, UsageTotals, 200),
        (
            "POST",
            "/projects/1/chat",
            "chat",
            (1, "lead", "Build it"),
            {},
            {"agent": "lead", "message": "Build it", "model": "auto"},
            _REPLY,
            ChatReply,
            200,
        ),
        (
            "POST",
            "/projects/1/chat",
            "chat",
            (1, "backend", "Fix it"),
            {"model": _CLOUD_PICK},
            {"agent": "backend", "message": "Fix it", "model": _CLOUD_PICK},
            _REPLY,
            ChatReply,
            200,
        ),
        (
            "POST",
            "/debug/inject_agent_output",
            "inject_agent_output",
            (1, 7, {"text": "demo"}),
            {},
            {"project_id": 1, "task_id": 7, "raw_result": {"text": "demo"}},
            {"status": "accepted"},
            DebugReply,
            200,
        ),
    ],
)
def test_every_endpoint(
    client: ApiClient,
    respx_mock: respx.MockRouter,
    method: str,
    path: str,
    function: str,
    args: tuple,
    kwargs: dict,
    body: dict | None,
    payload: dict | list,
    schema: type,
    status: int,
) -> None:
    """Validate endpoint paths, payloads, response models, filtering, and both timeouts."""
    route = respx_mock.route(method=method, url=_BASE + path).mock(
        return_value=httpx.Response(status, json=payload)
    )
    result = getattr(client, function)(*args, **kwargs)
    request = route.calls.last.request
    assert json.loads(request.content) == body if body is not None else not request.content
    expected_timeout = 180.0 if function == "chat" else 10.0
    assert set(request.extensions["timeout"].values()) == {expected_timeout}
    if isinstance(payload, list):
        assert all(isinstance(item, schema) for item in result)
        assert [item.model_dump(exclude_unset=True) for item in result] == payload
    else:
        assert isinstance(result, schema)
        assert result.model_dump(exclude_unset=True) == payload


@pytest.mark.parametrize("status", [302, 400, 404, 429, 500, 503])
def test_non_success_preserves_status_and_body(
    client: ApiClient, respx_mock: respx.MockRouter, status: int
) -> None:
    """Raise ApiError for every non-success class, including non-chat rate limits."""
    respx_mock.get(_BASE + "/projects").respond(status, text="Server explanation")
    with pytest.raises(ApiError) as error:
        client.list_projects()
    assert (error.value.status, error.value.body) == (status, "Server explanation")


def test_unready_is_an_api_error(client: ApiClient, respx_mock: respx.MockRouter) -> None:
    """Preserve a readiness failure instead of presenting it as ready."""
    respx_mock.get(_BASE + "/ready").respond(503, json={"status": "db_unavailable"})
    with pytest.raises(ApiError) as error:
        client.get_ready()
    assert error.value.status == 503
    assert json.loads(error.value.body) == {"status": "db_unavailable"}


@pytest.mark.parametrize("status", [400, 404, 500])
def test_other_chat_errors_raise(
    client: ApiClient, respx_mock: respx.MockRouter, status: int
) -> None:
    """Normalize only 429, keeping other chat errors visible to callers."""
    respx_mock.post(_BASE + "/projects/1/chat").respond(status, text="Chat unavailable")
    with pytest.raises(ApiError) as error:
        client.chat(1, "lead", "Hello")
    assert error.value.status == status


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('{"blocked_by":"G4","block_reason":"Wait 30 seconds"}', "Wait 30 seconds"),
        ('{"blocked_by":"G4"}', "Too many requests. Please wait a moment and try again."),
        ("not JSON", "Too many requests. Please wait a moment and try again."),
        ("[]", "Too many requests. Please wait a moment and try again."),
    ],
)
def test_chat_429_becomes_g4_reply(
    client: ApiClient, respx_mock: respx.MockRouter, body: str, reason: str
) -> None:
    """Render rate limits as blocked replies even when the error body is incomplete."""
    respx_mock.post(_BASE + "/projects/1/chat").respond(429, text=body)
    reply = client.chat(1, "lead", "Hello")
    assert reply.blocked_by == "G4"
    assert reply.block_reason == reply.reply == reason
    assert reply.provider is None and reply.model is None and reply.tier is None


def test_chat_200_guardrail_block(client: ApiClient, respx_mock: respx.MockRouter) -> None:
    """Accept nullable routing information on a normal guardrail-block response."""
    respx_mock.post(_BASE + "/projects/1/chat").respond(
        200,
        json={
            "message_id": 8,
            "reply": "Blocked",
            "provider": None,
            "model": None,
            "tier": None,
            "routed_reason": None,
            "blocked_by": "G1",
            "block_reason": "Private instructions",
            "tasks_created": [],
        },
    )
    assert client.chat(1, "lead", "Hello").blocked_by == "G1"


@pytest.mark.parametrize("exception", [httpx.ConnectError, httpx.ReadTimeout])
def test_transport_failure_is_friendly(
    client: ApiClient, respx_mock: respx.MockRouter, exception: type[httpx.RequestError]
) -> None:
    """Turn connection failures and timeouts into errors the UI can explain."""
    respx_mock.get(_BASE + "/projects").mock(side_effect=exception("offline"))
    with pytest.raises(ApiError, match="Cannot reach") as error:
        client.list_projects()
    assert error.value.status == 0


@pytest.mark.parametrize("body", ["not JSON", '{"unexpected":true}'])
def test_invalid_success_payload_is_reported(
    client: ApiClient, respx_mock: respx.MockRouter, body: str
) -> None:
    """Reject malformed success payloads rather than failing inside Streamlit rendering."""
    respx_mock.get(_BASE + "/projects/1").respond(200, text=body)
    with pytest.raises(ApiError, match="unexpected response"):
        client.get_project(1)


def test_dev_hook_can_return_no_content(client: ApiClient, respx_mock: respx.MockRouter) -> None:
    """Support an empty success response because the dev hook has no response schema."""
    respx_mock.post(_BASE + "/debug/inject_agent_output").respond(204)
    assert client.inject_agent_output(1, 7, {"text": "demo"}).root is None
