"""Usage ledger (FR3): one row per LLM call with tokens, cost and latency."""

from decimal import Decimal

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from routechat.cost.prices import compute_cost
from routechat.db.models import UsageLedger


class ModelUsage(BaseModel):
    provider: str
    model: str
    calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float


class UsageTotals(BaseModel):
    project_id: int
    calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    budget_usd: float
    budget_remaining_usd: float
    by_model: list[ModelUsage]


def record_usage(
    session: Session,
    *,
    project_id: int | None,
    provider: str,
    model: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    latency_ms: int = 0,
    status: str = "ok",
    message_id: int | None = None,
) -> UsageLedger:
    """Write one ledger row; cost comes from the price table."""
    row = UsageLedger(
        project_id=project_id,
        message_id=message_id,
        provider=provider,
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=compute_cost(session, provider, model, tokens_in, tokens_out),
        latency_ms=latency_ms,
        status=status,
    )
    session.add(row)
    session.flush()
    return row


def project_cost(session: Session, project_id: int) -> Decimal:
    """Total USD spent on a project."""
    total = session.scalar(
        select(func.coalesce(func.sum(UsageLedger.cost_usd), 0)).where(
            UsageLedger.project_id == project_id
        )
    )
    return Decimal(str(total))


def usage_totals(session: Session, project_id: int, budget_usd: float) -> UsageTotals:
    """Aggregate a project's ledger, overall and per model."""
    rows = session.execute(
        select(
            UsageLedger.provider,
            UsageLedger.model,
            func.count(),
            func.coalesce(func.sum(UsageLedger.tokens_in), 0),
            func.coalesce(func.sum(UsageLedger.tokens_out), 0),
            func.coalesce(func.sum(UsageLedger.cost_usd), 0),
        )
        .where(UsageLedger.project_id == project_id)
        .group_by(UsageLedger.provider, UsageLedger.model)
        .order_by(UsageLedger.provider, UsageLedger.model)
    ).all()
    by_model = [
        ModelUsage(provider=p, model=m, calls=c, tokens_in=ti, tokens_out=to, cost_usd=float(cost))
        for p, m, c, ti, to, cost in rows
    ]
    cost = sum(Decimal(str(u.cost_usd)) for u in by_model)
    return UsageTotals(
        project_id=project_id,
        calls=sum(u.calls for u in by_model),
        tokens_in=sum(u.tokens_in for u in by_model),
        tokens_out=sum(u.tokens_out for u in by_model),
        cost_usd=float(cost),
        budget_usd=budget_usd,
        budget_remaining_usd=float(Decimal(str(budget_usd)) - cost),
        by_model=by_model,
    )
