"""Memory recall through public HTTP capabilities, with explicit unsupported seed steps."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.api import ApiError

_FACTS_PATH = Path(__file__).resolve().parent / "datasets/memory_facts.json"
_WRITES = {"task": "create_task", "decision": "add_decision", "artifact": "write_artifact"}


def _error(exc: Exception) -> str:
    return f"HTTP {exc.status}" if isinstance(exc, ApiError) else type(exc).__name__


async def seed(api: Any, facts: list[dict] | None = None) -> dict:
    """Create a seed project and skip writes not supported by the public API client."""
    items = facts if facts is not None else json.loads(_FACTS_PATH.read_text(encoding="utf-8"))
    project = await api.create_project("Memory recall seed", "Synthetic memory recall experiment")
    steps = []
    for fact in items:
        method_name = _WRITES.get(fact["kind"])
        method = getattr(api, method_name, None) if method_name else None
        step = {"id": fact["id"], "kind": fact["kind"], "fact": fact}
        if method is None:
            step.update(
                status="skipped", reason=f"HTTP contract has no {fact['kind']} write endpoint"
            )
        else:
            try:
                await method(project["id"], **fact["data"])
                step.update(status="seeded", reason=None)
            except ApiError as exc:
                step.update(
                    status="skipped" if exc.status in {404, 405, 501} else "error",
                    reason=f"Seed write unavailable: {_error(exc)}",
                )
        steps.append(step)
    return {"project_id": project["id"], "steps": steps}


async def run_memory(
    api: Any,
    mode: str,
    facts: list[dict],
    *,
    no_prompt: bool = False,
    input_fn: Callable[[str], str] = input,
) -> dict:
    """Measure expected-substring recall while distinguishing missing seeds from misses."""
    if mode not in {"with_state", "no_state"}:
        raise ValueError("Unknown memory mode")
    notes: list[str] = []
    records, questions = [], []
    seeded_count = seed_errors = 0
    restart_confirmed = False
    if mode == "with_state":
        outcome = await seed(api, facts)
        project_id = outcome["project_id"]
        for step in outcome["steps"]:
            if step["status"] == "seeded":
                questions.append(step["fact"])
                seeded_count += 1
            else:
                records.append(
                    {"id": step["id"], "status": step["status"], "reason": step["reason"]}
                )
                seed_errors += step["status"] == "error"
                notes.append(step["reason"])
        if questions:
            print("Restart the stack now: docker compose down && docker compose up -d")
            if not no_prompt:
                input_fn("Press Enter after the stack is ready: ")
                restart_confirmed = True
            else:
                notes.append(
                    "Restart was not confirmed; recall alone does not prove "
                    "persistence after restart."
                )
    else:
        project = await api.create_project(
            "Memory recall control", "Fresh project without seeded facts"
        )
        project_id = project["id"]
        questions = facts
    recalled = errors = 0
    for fact in questions:
        record = {"id": fact["id"], "question": fact["question"], "expected": fact["expected"]}
        try:
            reply = await api.chat(
                project_id, fact.get("agent", "backend"), fact["question"], "auto"
            )
            answer = reply.get("reply", "")
            expected = " ".join(fact["expected"].casefold().split())
            if not expected:
                raise ValueError("Memory expected answer must not be empty")
            found = bool(
                not reply.get("blocked_by") and expected in " ".join(answer.casefold().split())
            )
            recalled += found
            record.update(
                status="completed",
                answer=answer,
                recalled=found,
                blocked_by=reply.get("blocked_by"),
            )
        except Exception as exc:
            errors += 1
            record.update(status="error", error=_error(exc), recalled=False)
        records.append(record)
    skipped = sum(record["status"] == "skipped" for record in records)
    return {
        "project_id": project_id,
        "records": records,
        "notes": sorted(set(notes)),
        "restart_confirmed": restart_confirmed,
        "metrics": {
            "recall_pct": 100 * recalled / len(questions) if questions else None,
            "asked_count": len(questions),
            "seeded_count": seeded_count,
            "skipped_count": skipped,
            "error_count": errors + seed_errors,
        },
    }
