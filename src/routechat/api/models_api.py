"""GET /models and GET /projects/{id}/usage (docs/api.md)."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from routechat.cost.ledger import UsageTotals, usage_totals
from routechat.db.models import Project
from routechat.llm.types import LOCAL_PROVIDERS

router = APIRouter()


class ModelOut(BaseModel):
    provider: str
    model: str
    local: bool


@router.get("/models", tags=["models"])
def list_models(request: Request) -> list[ModelOut]:
    """Pickable models whose provider is configured."""
    available = request.app.state.llm.available
    return [
        ModelOut(provider=m["provider"], model=m["model"], local=m["provider"] in LOCAL_PROVIDERS)
        for m in request.app.state.models_config.get("pickable", [])
        if m["provider"] in available
    ]


@router.get("/projects/{project_id}/usage", tags=["cost"])
def get_usage(project_id: int, request: Request) -> UsageTotals:
    """Ledger totals for one project, with budget remaining."""
    with request.app.state.session_factory() as s:
        if s.get(Project, project_id) is None:
            raise HTTPException(404, "project not found")
        return usage_totals(s, project_id, request.app.state.settings.session_budget_usd)
