"""Mock-client behavior and Streamlit interactions without a live backend."""

import inspect
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import respx
import streamlit as st
from streamlit.testing.v1 import AppTest

from routechat.ui.api_client import Agent, ApiClient, ApiError, ChatReply, Model
from routechat.ui.mock_api import MockApiClient
from routechat.ui.settings import UISettings

_APP = Path(__file__).resolve().parents[2] / "src/routechat/ui/app.py"


@pytest.fixture
def api() -> MockApiClient:
    """Create isolated canned data for each test."""
    return MockApiClient()


@pytest.fixture
def local_model(api: MockApiClient) -> Model:
    """Derive the expected local choice from the public mock catalog."""
    return next(model for model in api.list_models() if model.local)


def test_initial_data(api: MockApiClient) -> None:
    """Seed every required panel and a visible guardrail-blocked conversation turn."""
    assert api.get_health().status == "ok"
    assert api.get_ready().status == "ready"
    assert [project.name for project in api.list_projects()] == ["Todo app + pitch"]
    tasks = api.list_tasks(1)
    assert len(tasks) == 4
    assert {task.status for task in tasks} == {"todo", "doing", "done", "failed"}
    assert {task.role for task in tasks} == {"backend", "frontend", "slides"}
    assert [task.id for task in tasks] == sorted(task.id for task in tasks)
    assert {artifact.kind for artifact in api.list_artifacts(1)} == {"code", "slides"}
    assert len(api.get_usage(1).by_model) == 2
    assert api.list_decisions(1)
    assert any(message.blocked_by == "G1" for message in api.list_messages(1))
    assert any(message.role == "a2a" for message in api.list_messages(1))


@pytest.mark.parametrize("agent", [None, "lead", "backend", "frontend", "slides"])
def test_filter_messages(api: MockApiClient, agent: Agent | None) -> None:
    """Keep conversations agent-specific and messages ordered by id."""
    messages = api.list_messages(1, agent=agent)
    assert messages
    assert agent is None or all(message.agent == agent for message in messages)
    assert [message.id for message in messages] == sorted(message.id for message in messages)


def test_create_project_and_empty_resources(api: MockApiClient) -> None:
    """Initialize all project views and return new projects first."""
    project = api.create_project(" Another demo ", " Build a small project ")
    assert project.id == 2
    assert (project.name, project.goal) == ("Another demo", "Build a small project")
    assert api.get_project(2) == project
    assert [project.id for project in api.list_projects()] == [2, 1]
    assert api.list_tasks(2) == api.list_artifacts(2) == api.list_decisions(2) == []
    assert api.list_messages(2) == []
    assert api.get_usage(2).calls == 0
    assert api.get_usage(2).budget_remaining_usd == 0.5


@pytest.mark.parametrize("agent", ["lead", "backend", "frontend", "slides"])
@pytest.mark.parametrize("selection", ["auto", "local", "cloud"])
def test_chat_appends_reply_and_updates_usage(
    api: MockApiClient, agent: Agent, selection: str
) -> None:
    """Preserve selected agents/models without assuming catalog model identifiers."""
    model = "auto"
    if selection != "auto":
        selected = next(item for item in api.list_models() if item.local == (selection == "local"))
        model = f"{selected.provider}/{selected.model}"
    before_messages = api.list_messages(1, agent)
    before_usage = api.get_usage(1)
    reply = api.chat(1, agent, "Please continue the demo", model=model)
    messages = api.list_messages(1, agent)
    assert len(messages) == len(before_messages) + 2
    assert (messages[-2].role, messages[-2].content) == ("user", "Please continue the demo")
    assert messages[-1].id == reply.message_id
    assert messages[-1].content == reply.reply
    assert f"Mock reply from {agent.title()}" in reply.reply
    assert reply.routed_reason == ("tier:common" if model == "auto" else "user_pick")
    if model != "auto":
        assert f"{reply.provider}/{reply.model}" == model
    usage = api.get_usage(1)
    assert usage.calls == before_usage.calls + 1
    assert usage.calls == sum(row.calls for row in usage.by_model)
    assert usage.tokens_in == sum(row.tokens_in for row in usage.by_model)
    assert usage.tokens_out == sum(row.tokens_out for row in usage.by_model)
    assert usage.cost_usd == pytest.approx(sum(row.cost_usd for row in usage.by_model))
    assert usage.budget_remaining_usd == pytest.approx(usage.budget_usd - usage.cost_usd)
    if selection == "local":
        assert usage.cost_usd == before_usage.cost_usd


def test_state_and_returned_values_are_isolated(api: MockApiClient) -> None:
    """Do not share mock projects or writable response objects across sessions."""
    api.create_project("New", "Another goal")
    assert len(MockApiClient().list_projects()) == 1
    api.get_project(1).name = "Changed"
    api.list_tasks(1)[0].title = "Changed"
    api.get_usage(1).by_model.clear()
    assert api.get_project(1).name == "Todo app + pitch"
    assert api.list_tasks(1)[0].title == "Build the todo API"
    assert len(api.get_usage(1).by_model) == 2


@pytest.mark.parametrize(
    ("function", "args"),
    [
        ("get_project", (999,)),
        ("list_tasks", (999,)),
        ("list_artifacts", (999,)),
        ("list_decisions", (999,)),
        ("list_messages", (999,)),
        ("get_usage", (999,)),
        ("chat", (999, "lead", "Hello")),
        ("inject_agent_output", (999, 1, {})),
    ],
)
def test_unknown_project(api: MockApiClient, function: str, args: tuple) -> None:
    """Match the HTTP client's not-found behavior on every project endpoint."""
    with pytest.raises(ApiError) as error:
        getattr(api, function)(*args)
    assert error.value.status == 404


@pytest.mark.parametrize(("name", "goal"), [(" ", "Goal"), ("Name", " ")])
def test_project_requires_name_and_goal(api: MockApiClient, name: str, goal: str) -> None:
    """Reject blank mock project submissions."""
    with pytest.raises(ApiError) as error:
        api.create_project(name, goal)
    assert error.value.status == 422


def test_invalid_model_does_not_append_messages(api: MockApiClient) -> None:
    """Keep failed model selections from partially mutating the conversation."""
    before = api.list_messages(1)
    with pytest.raises(ApiError):
        api.chat(1, "lead", "Hello", model="unknown/model")
    assert api.list_messages(1) == before


def test_debug_hook_records_a2a_message(api: MockApiClient) -> None:
    """Support the dev hook in mock mode without executing agent output."""
    result = api.inject_agent_output(1, 1, {"text": "Demo result"})
    assert result.root == {"status": "accepted"}
    assert api.list_messages(1, "lead")[-1].role == "a2a"
    with pytest.raises(ApiError) as error:
        api.inject_agent_output(1, 999, {})
    assert error.value.status == 404


def test_mock_and_http_have_matching_signatures() -> None:
    """Allow the UI to swap clients without adapting endpoint arguments or return types."""
    for name, method in inspect.getmembers(ApiClient, inspect.isfunction):
        if not name.startswith("_"):
            assert inspect.signature(getattr(MockApiClient, name)) == inspect.signature(method), (
                name
            )


def test_settings_defaults_need_no_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the standalone UI independent of the server's required database setting."""
    for key in ("DATABASE_URL", "API_BASE_URL", "MOCK_API"):
        monkeypatch.delenv(key, raising=False)
    settings = UISettings(_env_file=None)
    assert settings.api_base_url == "http://localhost:8000"
    assert not settings.mock_api


@pytest.mark.parametrize(("value", "enabled"), [("1", True), ("0", False), ("true", True)])
def test_ui_settings_read_environment(
    monkeypatch: pytest.MonkeyPatch, value: str, enabled: bool
) -> None:
    """Support the documented environment switches without reading environment elsewhere."""
    monkeypatch.setenv("MOCK_API", value)
    monkeypatch.setenv("API_BASE_URL", "http://api:8000")
    settings = UISettings(_env_file=None)
    assert settings.mock_api is enabled
    assert settings.api_base_url == "http://api:8000"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> AppTest:
    """Run the actual Streamlit script with no database and no permitted HTTP calls."""
    monkeypatch.setenv("MOCK_API", "1")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return AppTest.from_file(_APP, default_timeout=15).run()


def test_all_tabs_render_mock_data(app: AppTest, local_model: Model) -> None:
    """Render chat, every task state, both artifacts, model choices, and cost metrics."""
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Chat", "Task board", "Artifacts", "Cost"]
    assert app.selectbox(key="project_id").value == 1
    assert app.radio(key="agent").value == "lead"
    assert (
        f"{local_model.provider}/{local_model.model} (local)"
        in app.selectbox(key="selected_model").options
    )
    assert len(app.metric) == 5
    assert app.metric[0].value == "$0.0123"
    assert app.code
    assert any(item.label == "A2A message" for item in app.expander)
    assert any("Blocked by G1" in item.value for item in app.error)
    assert any("Retries: 2" == item.value for item in app.caption)


def test_chat_and_selection_persist(app: AppTest, local_model: Model) -> None:
    """Send through a chosen agent/model and keep the resulting history on rerun."""
    app.radio(key="agent").set_value("backend").run()
    app.selectbox(key="selected_model").select(f"{local_model.provider}/{local_model.model}").run()
    app.chat_input[0].set_value("Continue the backend work").run()
    assert not app.exception
    assert any("Mock reply from Backend" in item.value for item in app.markdown)
    assert any(f"{local_model.model} · common · user_pick" in item.value for item in app.caption)
    app.run()
    assert not app.exception
    assert app.radio(key="agent").value == "backend"
    assert app.selectbox(key="project_id").value == 1
    assert any("Continue the backend work" in item.value for item in app.markdown)


def test_create_and_switch_projects(app: AppTest) -> None:
    """Create a project, select it, and keep its conversation separate from the demo."""
    app.text_input(key="new_project_name").set_value("Second project")
    app.text_area(key="new_project_goal").set_value("Build a small notes app")
    next(button for button in app.button if button.label == "Create project").click().run()
    assert not app.exception
    assert app.selectbox(key="project_id").value == 2
    app.chat_input[0].set_value("Only in the second project").run()
    assert not app.exception
    app.selectbox(key="project_id").select(1).run()
    assert not app.exception
    assert not any("Only in the second project" in item.value for item in app.markdown)


def test_rate_limit_reply_is_visible(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display a G4 reply from the client as a friendly guardrail error."""
    monkeypatch.setattr(
        MockApiClient,
        "chat",
        Mock(
            return_value=ChatReply(
                reply="Please wait",
                blocked_by="G4",
                block_reason="Too many requests",
            )
        ),
    )
    app.chat_input[0].set_value("Try this request").run()
    assert not app.exception
    assert any(item.value == "Blocked by G4: Too many requests" for item in app.error)


def test_task_polling_starts_and_stops(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure three-second refresh only while the public task response contains doing work."""
    original_fragment = st.fragment
    intervals = []

    def fragment(*args, **kwargs):
        intervals.append(kwargs.get("run_every"))
        return original_fragment(*args, **kwargs)

    monkeypatch.setattr(st, "fragment", fragment)
    app.run()
    assert not app.exception
    assert intervals[-1] == 3
    monkeypatch.setattr(MockApiClient, "list_tasks", lambda self, project_id: [])
    app.run()
    assert not app.exception
    assert intervals[-1] is None


def test_api_down_shows_friendly_error(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    """Keep the real HTTP UI usable when the backend cannot be reached."""
    monkeypatch.setenv("MOCK_API", "0")
    monkeypatch.setenv("API_BASE_URL", "https://offline.routechat.test")
    for endpoint in ("projects", "models"):
        respx_mock.get(f"https://offline.routechat.test/{endpoint}").mock(
            side_effect=httpx.ConnectError("offline")
        )
    app = AppTest.from_file(_APP, default_timeout=15).run()
    assert not app.exception
    assert any("Could not reach the RouteChat API" in item.value for item in app.error)
