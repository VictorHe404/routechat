"""Per-project budget cap (guardrail G3). The router sends calls local once it is used up."""

from sqlalchemy.orm import Session, sessionmaker

from routechat.cost.ledger import project_cost


class BudgetGuard:
    def __init__(self, session_factory: sessionmaker[Session], limit_usd: float) -> None:
        self._sf = session_factory
        self.limit_usd = limit_usd

    def remaining(self, project_id: int | None) -> float:
        """USD left for this project; calls outside a project get the full limit."""
        if project_id is None:
            return self.limit_usd
        with self._sf() as s:
            return self.limit_usd - float(project_cost(s, project_id))
