from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from routechat.agents.contracts import ROLE_ARTIFACT_KIND, TaskResult, TaskSpec
from routechat.llm.types import ChatRequest, Message
from routechat.router.types import RouteDecision


def test_chat_request_round_trip() -> None:
    req = ChatRequest(messages=[Message(role="user", content="hi")], model="gemma4:e4b")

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


def test_route_decision_is_local() -> None:
    d = RouteDecision(provider="ollama", model="gemma4:e4b", tier="simple", routed_reason="pii:ssn")

    assert d.is_local


def test_models_yaml_is_consistent() -> None:
    cfg = yaml.safe_load(Path("config/models.yaml").read_text())

    assert cfg["local"]["provider"] == "ollama"
    assert set(cfg["tiers"]) == {"simple", "common", "advanced"}
    for candidates in cfg["tiers"].values():
        assert all(c["provider"] in {"ollama", "nim", "gemini", "anthropic"} for c in candidates)
