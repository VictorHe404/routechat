from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from routechat.agents.contracts import ROLE_ARTIFACT_KIND, TaskResult, TaskSpec
from routechat.llm.types import ChatRequest, Message
from routechat.router.types import RouteDecision


@pytest.fixture
def model_config() -> dict:
    """Load catalog values so schema examples never pin production model IDs."""
    return yaml.safe_load(Path("config/models.yaml").read_text())


def test_chat_request_round_trip(model_config: dict) -> None:
    req = ChatRequest(
        messages=[Message(role="user", content="hi")], model=model_config["local"]["model"]
    )

    assert ChatRequest.model_validate_json(req.model_dump_json()) == req


def test_task_result_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        TaskResult(
            task_id=1, role="hacker", status="done", artifact_kind="code", title="t", content="c"
        )  # type: ignore[arg-type]


def test_task_spec_defaults() -> None:
    spec = TaskSpec(project_id=1, role="backend", title="API", description="Build it")

    assert spec.depends_on == []


def test_every_worker_role_has_an_artifact_kind() -> None:
    assert set(ROLE_ARTIFACT_KIND) == {"backend", "frontend", "slides"}


def test_route_decision_is_local(model_config: dict) -> None:
    d = RouteDecision(**model_config["local"], tier="simple", routed_reason="pii:ssn")

    assert d.is_local


def test_models_yaml_is_consistent(model_config: dict) -> None:
    cfg = model_config

    assert cfg["local"]["provider"] == "ollama"
    assert set(cfg["tiers"]) == {"simple", "common", "advanced"}
    for candidates in cfg["tiers"].values():
        assert all(c["provider"] in {"ollama", "nim", "gemini", "anthropic"} for c in candidates)
