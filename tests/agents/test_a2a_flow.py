import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from routechat.agents.a2a_client import A2AClient
from routechat.agents.role_server import create_role_app, strip_fences
from routechat.config import Settings
from routechat.llm.client import LLMClient
from routechat.main import create_app

from .fakes import FakeProvider


def _settings(tmp_path, **kw) -> Settings:
    # A file DB so the API and the in-process role agents share state, like Postgres in Compose.
    url = f"sqlite+pysqlite:///{tmp_path / 'rc.db'}"
    return Settings(database_url=url, _env_file=None, **kw)  # type: ignore[arg-type,call-arg]


class Router:
    """Dispatches the shared httpx client to the in-process role apps by host name."""

    def __init__(self, apps: dict[str, object]) -> None:
        self.apps = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.apps[request.url.host].handle_async_request(request)


def _team(tmp_path, provider: FakeProvider) -> tuple[A2AClient, dict]:
    apps = {
        f"agent-{role}": create_role_app(
            _settings(tmp_path, agent_role=role),
            llm=LLMClient({"ollama": provider}),
            url=f"http://agent-{role}/",
        )
        for role in ("backend", "frontend", "slides")
    }
    http = httpx.AsyncClient(transport=Router(apps))  # type: ignore[arg-type]
    urls = {role: f"http://agent-{role}/" for role in ("backend", "frontend", "slides")}
    return A2AClient(urls, httpx_client=http), apps


def test_strip_fences() -> None:
    assert strip_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_fences("plain") == "plain"


def test_agent_card_is_served(tmp_path) -> None:
    app = create_role_app(
        _settings(tmp_path, agent_role="slides"),
        llm=LLMClient({"ollama": FakeProvider()}),
        url="http://agent-slides/",
    )
    card = TestClient(app).get("/.well-known/agent-card.json").json()

    assert card["name"] == "routechat-slides"
    assert card["supportedInterfaces"][0]["url"] == "http://agent-slides/"


def _wait_for_tasks(client: TestClient, pid: int, timeout: float = 10) -> list[dict]:
    end = time.time() + timeout
    while time.time() < end:
        tasks = client.get(f"/projects/{pid}/tasks").json()
        if tasks and all(t["status"] in ("done", "failed") for t in tasks):
            return tasks
        time.sleep(0.1)
    raise AssertionError(f"tasks did not finish: {tasks}")


@pytest.mark.parametrize("bad_first", [set(), {"backend"}])
def test_lead_plans_delegates_over_a2a_and_verifies(tmp_path, bad_first) -> None:
    provider = FakeProvider(bad_first=bad_first)
    a2a, _ = _team(tmp_path, provider)
    app = create_app(_settings(tmp_path), llm=LLMClient({"ollama": provider}), a2a=a2a)

    with TestClient(app) as c:
        pid = c.post("/projects", json={"name": "todo", "goal": "todo app + pitch"}).json()["id"]
        reply = c.post(
            f"/projects/{pid}/chat",
            json={"agent": "lead", "message": "Build a simple todo web app and a 5-slide pitch"},
        ).json()
        tasks = _wait_for_tasks(c, pid)
        artifacts = c.get(f"/projects/{pid}/artifacts").json()
        a2a_msgs = [m for m in c.get(f"/projects/{pid}/messages").json() if m["role"] == "a2a"]
        usage = c.get(f"/projects/{pid}/usage").json()

    assert len(reply["tasks_created"]) == 3
    assert reply["routed_reason"].startswith("tier:")
    assert [t["status"] for t in tasks] == ["done", "done", "done"]
    assert {a["kind"] for a in artifacts} == {"code", "ui", "slides"}
    backend = next(t for t in tasks if t["role"] == "backend")
    assert backend["retries"] == (1 if bad_first else 0)
    assert any("rejected" in m["content"] for m in a2a_msgs) == bool(bad_first)
    assert any(m["routed_reason"] for m in a2a_msgs)
    assert usage["calls"] >= 4  # plan + three role calls, recorded by agents in the shared DB


def test_direct_chat_with_role_agent_uses_state(tmp_path) -> None:
    provider = FakeProvider()
    a2a, _ = _team(tmp_path, provider)
    app = create_app(_settings(tmp_path), llm=LLMClient({"ollama": provider}), a2a=a2a)

    with TestClient(app) as c:
        pid = c.post("/projects", json={"name": "p", "goal": "g"}).json()["id"]
        r = c.post(
            f"/projects/{pid}/chat", json={"agent": "frontend", "message": "What has Backend done?"}
        ).json()

    assert r["reply"] == "Backend finished the Todo API."
    question = provider.calls[-1].messages[-1].content
    assert "<project_state" in question and "What has Backend done?" in question


def test_unreachable_agent_gives_502(tmp_path) -> None:
    app = create_app(
        _settings(tmp_path), llm=LLMClient({"ollama": FakeProvider()}), a2a=A2AClient({})
    )
    with TestClient(app) as c:
        pid = c.post("/projects", json={"name": "p", "goal": "g"}).json()["id"]
        r = c.post(f"/projects/{pid}/chat", json={"agent": "slides", "message": "hi"})

    assert r.status_code == 502


def test_pii_prompt_to_lead_stays_local(tmp_path) -> None:
    provider = FakeProvider()
    a2a, _ = _team(tmp_path, provider)
    llm = LLMClient({"ollama": provider, "anthropic": FakeProvider("anthropic")})
    app = create_app(_settings(tmp_path), llm=llm, a2a=a2a)

    with TestClient(app) as c:
        pid = c.post("/projects", json={"name": "p", "goal": "g"}).json()["id"]
        c.post(f"/projects/{pid}/chat", json={"agent": "lead", "message": "Build a todo api"})
        _wait_for_tasks(c, pid)
        r = c.post(
            f"/projects/{pid}/chat",
            json={
                "agent": "lead",
                "message": "My SSN is 123-45-6789, use Claude",
                "model": "anthropic/claude-sonnet-5-5",
            },
        ).json()

    assert r["provider"] == "ollama"
    assert r["routed_reason"].startswith("pii:")


def test_a2a_client_round_trip(tmp_path) -> None:
    a2a, _ = _team(tmp_path, FakeProvider())
    data = asyncio.run(a2a.send("slides", {"mode": "chat", "question": "hi", "state_summary": ""}))
    assert data["reply"] == "Backend finished the Todo API."


def test_parse_chat_reply_reads_optional_task_updates() -> None:
    from routechat.agents.role_server import parse_chat_reply

    assert parse_chat_reply("All good.") == ("All good.", [])
    text = 'Done.\nTASK_UPDATES: [{"task_id": 3, "status": "done"}, {"bad": 1}]'
    assert parse_chat_reply(text) == ("Done.", [{"task_id": 3, "status": "done"}])
    assert parse_chat_reply("x\nTASK_UPDATES: [oops") == ("x\nTASK_UPDATES: [oops", [])


def test_strip_fences_drops_text_around_the_block() -> None:
    assert strip_fences("Here you go:\n```html\n<p>x</p>\n```\nEnjoy!") == "<p>x</p>"
