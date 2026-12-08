"""Model price table: seeded from config/prices.yaml into model_prices; cost math in Decimal."""

import logging
from decimal import Decimal
from pathlib import Path

import yaml
from sqlalchemy.orm import Session, sessionmaker

from routechat.db.models import ModelPrice

log = logging.getLogger(__name__)
MTOK = Decimal(1_000_000)


def load_prices(path: str | Path = "config/prices.yaml") -> list[dict]:
    """Read the YAML price list."""
    return yaml.safe_load(Path(path).read_text()) or []


def seed_prices(session_factory: sessionmaker[Session], path: str | Path = "config/prices.yaml"):
    """Upsert every price row from the YAML file."""
    with session_factory.begin() as s:
        for row in load_prices(path):
            s.merge(
                ModelPrice(
                    provider=row["provider"],
                    model=row["model"],
                    input_per_mtok=Decimal(str(row["input_per_mtok"])),
                    output_per_mtok=Decimal(str(row["output_per_mtok"])),
                    context_window=int(row.get("context_window", 0)),
                )
            )


def compute_cost(
    session: Session, provider: str, model: str, tokens_in: int, tokens_out: int
) -> Decimal:
    """Cost of one call in USD; unknown models cost 0 and log a warning."""
    price = session.get(ModelPrice, (provider, model))
    if price is None:
        if provider != "ollama":
            log.warning("no price for %s/%s; recording cost 0", provider, model)
        return Decimal(0)
    return (
        Decimal(tokens_in) * price.input_per_mtok + Decimal(tokens_out) * price.output_per_mtok
    ) / MTOK
