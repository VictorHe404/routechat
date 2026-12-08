import asyncio
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from routechat.config import Settings
from routechat.cost.ledger import record_usage, usage_totals
from routechat.cost.metered import MeteredLLMClient
from routechat.cost.prices import compute_cost, seed_prices
from routechat.db.engine import init_db, make_engine, make_session_factory
from routechat.db.models import Project
from routechat.guardrails.budget import BudgetGuard
from routechat.llm.client import LLMClient
from routechat.llm.types import ChatRequest, ChatResponse, Message, ProviderError
from routechat.main import create_app


def _settings(**kw) -> Settings:
    return Settings(database_url="sqlite+pysqlite:///:memory:", _env_file=None, **kw)  # type: ignore[arg-type,call-arg]


@pytest.fixture
def sf():
    engine = make_engine(_settings())
    init_db(engine)
    factory = make_session_factory(engine)
    seed_prices(factory)
    with factory.begin() as s:
        s.add(Project(id=1, name="p", goal="g"))
    return factory


class Fake:
    name = "anthropic"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def chat(self, req: ChatRequest) -> ChatResponse:
        if self.fail:
            raise ProviderError("anthropic", "down")
        return ChatResponse(
            text="ok", provider="anthropic", model=req.model, tokens_in=1000, tokens_out=500
        )

    async def stream(self, req: ChatRequest):
        yield "abcd"


REQ = ChatRequest(model="claude-sonnet-5-5", messages=[Message(role="user", content="hi")])


def test_compute_cost_uses_price_table(sf) -> None:
    with sf() as s:
        cost = compute_cost(s, "anthropic", "claude-sonnet-5-5", 1_000_000, 100_000)
        assert cost == Decimal("3") + Decimal("1.5")
        assert compute_cost(s, "ollama", "gemma4:e4b", 10_000, 10_000) == 0
        assert compute_cost(s, "nim", "unknown", 10, 10) == 0


def test_ledger_totals_match_rows(sf) -> None:
    with sf.begin() as s:
        record_usage(
            s,
            project_id=1,
            provider="anthropic",
            model="claude-sonnet-5-5",
            tokens_in=1000,
            tokens_out=1000,
        )
        record_usage(
            s, project_id=1, provider="ollama", model="gemma4:e4b", tokens_in=50, tokens_out=50
        )
    with sf() as s:
        t = usage_totals(s, 1, budget_usd=0.5)

    assert t.calls == 2 and t.tokens_in == 1050
    assert t.cost_usd == pytest.approx(0.018)
    assert t.budget_remaining_usd == pytest.approx(0.482)
    assert {u.provider for u in t.by_model} == {"anthropic", "ollama"}


def test_metered_client_records_success_and_error(sf) -> None:
    ok = MeteredLLMClient(LLMClient({"anthropic": Fake()}), sf)
    bad = MeteredLLMClient(LLMClient({"anthropic": Fake(fail=True)}), sf)

    asyncio.run(ok.chat("anthropic", REQ, project_id=1))
    with pytest.raises(ProviderError):
        asyncio.run(bad.chat("anthropic", REQ, project_id=1))

    with sf() as s:
        t = usage_totals(s, 1, budget_usd=1)
    assert t.calls == 2
    assert t.tokens_out == 500


def test_budget_guard_goes_negative_after_spend(sf) -> None:
    guard = BudgetGuard(sf, limit_usd=0.01)
    assert guard.remaining(1) == pytest.approx(0.01)

    with sf.begin() as s:
        record_usage(
            s,
            project_id=1,
            provider="anthropic",
            model="claude-sonnet-5-5",
            tokens_in=10_000,
            tokens_out=10_000,
        )

    assert guard.remaining(1) < 0
    assert guard.remaining(None) == pytest.approx(0.01)


def test_models_and_usage_endpoints() -> None:
    app = create_app(_settings(), llm=LLMClient({"ollama": Fake(), "anthropic": Fake()}))
    with TestClient(app) as client:
        with app.state.session_factory.begin() as s:
            s.add(Project(id=5, name="p", goal="g"))
        models = client.get("/models").json()
        usage = client.get("/projects/5/usage").json()
        missing = client.get("/projects/99/usage")

    assert {m["provider"] for m in models} == {"ollama", "anthropic"}
    assert any(m["local"] for m in models)
    assert usage["calls"] == 0 and usage["budget_remaining_usd"] == usage["budget_usd"]
    assert missing.status_code == 404
