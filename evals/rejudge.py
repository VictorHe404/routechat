"""Re-score saved run files whose judge calls failed, without re-running the agents.

    uv run python -m evals.rejudge evals/results/2026-12-08            # only failed judgements
    uv run python -m evals.rejudge evals/results/2026-12-08 --all      # every record

Uses the judge configured by EVAL_JUDGE_PROVIDER / EVAL_JUDGE_MODEL (e.g. switch to
anthropic when the Gemini free tier is out of quota), updates each file's judge fields and
metrics in place, records the judge model, and rewrites summary.md.
"""

import argparse
import asyncio
import json
from pathlib import Path

from evals.harness import _DATASETS, _ROLES, _average
from evals.judge import judge
from evals.report import write_summary
from evals.settings import EvalSettings


def _references() -> dict[str, dict]:
    refs: dict[str, dict] = {}
    for name in ("routing.jsonl", "projects.jsonl"):
        for line in (_DATASETS / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                refs[item["id"]] = item
    return refs


def _inputs(suite: str, row: dict, item: dict) -> tuple[str, str, str] | None:
    if suite == "routing" and isinstance(row.get("answer"), str):
        return item["prompt"], row["answer"], item["reference"]
    if suite == "multiagent" and isinstance(row.get("artifacts"), list):
        answer = "\n\n".join(
            f"## {role.title()}\n"
            + "\n".join(a.get("content", "") for a in row["artifacts"] if a.get("role") == role)
            for role in _ROLES
        )
        return item["request"], answer, json.dumps(item["checks"])
    return None


async def rejudge_file(path: Path, settings: EvalSettings, everything: bool) -> tuple[int, int]:
    """Re-score one run file in place; returns (attempted, still failing)."""
    run = json.loads(path.read_text(encoding="utf-8"))
    suite, refs = run.get("suite"), _references()
    attempted = failed = 0
    for row in run.get("records", []):
        if not everything and not row.get("judge_error"):
            continue
        item = refs.get(row.get("id", ""))
        inputs = _inputs(suite, row, item) if item else None
        if inputs is None:
            continue
        attempted += 1
        grade = await judge(*inputs, settings=settings)
        row.update(
            judge_score=grade.score,
            judge_rationale=grade.rationale,
            judge_error=grade.error,
            judge_cache_hit=False,
        )
        failed += bool(grade.error)
    if attempted:
        records = run.get("records", [])
        run["metrics"]["mean_judge_score"] = _average([r.get("judge_score") for r in records])
        run["metrics"]["judge_error_count"] = sum(bool(r.get("judge_error")) for r in records)
        run["judge_model"] = f"{settings.judge_provider}/{settings.judge_model}"
        path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return attempted, failed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory", type=Path)
    p.add_argument("--all", action="store_true", help="re-score every record, not only failures")
    args = p.parse_args()
    settings = EvalSettings()
    for path in sorted(args.directory.glob("*-run*.json")):
        attempted, failed = asyncio.run(rejudge_file(path, settings, args.all))
        if attempted:
            print(f"{path.name}: re-judged {attempted}, still failing {failed}")
    print(f"Summary: {write_summary(args.directory)}")


if __name__ == "__main__":
    main()
