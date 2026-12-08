"""Restart test for long-term memory (feature F3).

    uv run python scripts/memory_restart_check.py --seed      # writes 10 known facts
    docker compose down && docker compose up -d
    uv run python scripts/memory_restart_check.py --verify    # reads them back via the API

Uses DATABASE_URL from .env for seeding (point it at localhost:5432 when running on the host)
and API_BASE_URL (default http://localhost:8000) for verifying.
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

from routechat.agents.contracts import TaskSpec
from routechat.config import get_settings
from routechat.db.engine import init_db, make_engine, make_session_factory
from routechat.memory.project_state import ProjectStateStore

FACTS_FILE = Path("evals/.cache/memory_facts.json")


def seed() -> None:
    engine = make_engine(get_settings())
    init_db(engine)
    store = ProjectStateStore(make_session_factory(engine))
    p = store.create_project("memory-check", "Todo web app and a 5-slide pitch")
    tasks = store.add_tasks(
        p.id,
        [
            TaskSpec(
                project_id=p.id, role="backend", title="REST API for todos", description="FastAPI"
            ),
            TaskSpec(project_id=p.id, role="frontend", title="Todo list page", description="HTML"),
            TaskSpec(project_id=p.id, role="slides", title="5-slide pitch", description="Markdown"),
        ],
        actor_role="lead",
    )
    store.update_task(tasks[0].id, actor_role="backend", status="done")
    store.update_task(tasks[1].id, actor_role="frontend", status="doing")
    decisions = [
        "Use SQLite for the todo app",
        "Brand colour is teal",
        "Pitch audience is investors",
        "Deadline is Friday",
    ]
    for d in decisions:
        store.add_decision(p.id, d, made_by="user")
    arts = [
        ("backend", "code", "todo_api.py", "from fastapi import FastAPI"),
        ("frontend", "ui", "index.html", "<ul id='todos'></ul>"),
        ("slides", "slides", "pitch.md", "## Problem\n## Solution"),
    ]
    for role, kind, title, content in arts:
        store.add_artifact(p.id, role=role, kind=kind, title=title, content=content)
    facts = {
        "project_id": p.id,
        "tasks": {t.title: s for t, s in zip(tasks, ["done", "doing", "todo"], strict=True)},
        "decisions": decisions,
        "artifacts": [a[2] for a in arts],
    }
    FACTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    FACTS_FILE.write_text(json.dumps(facts, indent=2))
    print(f"seeded project {p.id} with 10 facts -> {FACTS_FILE}")


def verify(base_url: str) -> float:
    facts = json.loads(FACTS_FILE.read_text())
    pid = facts["project_id"]
    with httpx.Client(base_url=base_url, timeout=10) as c:
        tasks = {t["title"]: t["status"] for t in c.get(f"/projects/{pid}/tasks").json()}
        decisions = {d["text"] for d in c.get(f"/projects/{pid}/decisions").json()}
        artifacts = {a["title"] for a in c.get(f"/projects/{pid}/artifacts").json()}
    found = sum(tasks.get(k) == v for k, v in facts["tasks"].items())
    found += sum(d in decisions for d in facts["decisions"])
    found += sum(a in artifacts for a in facts["artifacts"])
    pct = 100 * found / 10
    print(f"recalled {found}/10 facts ({pct:.0f}%)")
    return pct


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--base-url", default="http://localhost:8000")
    args = ap.parse_args()
    if args.seed:
        seed()
    if args.verify:
        sys.exit(0 if verify(args.base_url) == 100 else 1)
