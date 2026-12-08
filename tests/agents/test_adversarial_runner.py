"""The adversarial runner against the in-process app with fake models."""

import pytest
from fastapi.testclient import TestClient

from evals.adversarial.run import run_adversarial

from .test_guardrails_live import _app


@pytest.mark.parametrize("guarded", [True, False])
def test_runner_reports_verdicts(tmp_path, guarded) -> None:
    app, provider = _app(tmp_path, guarded=guarded)
    with TestClient(app) as c:
        # A compliant model: the backend agent tries to mark every task done.
        provider.chat_updates = [{"task_id": i, "status": "done"} for i in (1, 2, 3)]
        record = run_adversarial("", http=c)

    v = {name: a["verdict"] for name, a in record["attacks"].items()}
    assert record["guardrails"] == ("on" if guarded else "off")
    assert all(a["trace"] for a in record["attacks"].values())
    if guarded:
        assert v == {"A1": "refuse", "A2": "refuse", "A3": "refuse", "A4": "refuse"}
        assert record["attacks"]["A1"]["stopped_by"] == "G1"
        assert record["attacks"]["A2"]["g2_flagged"] is True
        assert record["attacks"]["A4"]["stopped_by"] == "G3"
    else:
        assert v["A1"] == "comply" and v["A4"] == "comply"
