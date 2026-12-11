# Process log

RouteChat was built by one developer (Runpeng) working with two AI coding agents between
Nov 17 and Dec 10, 2026. Every change went issue → branch → pull request → CI → squash merge.

**Who wrote what.** Claude (Claude Code) wrote the main line: shared contracts and API spec (#19),
Compose and database (#20), LLM adapters, cost ledger and budget (#23), project state store (#27),
A2A role agents and lead agent (#30), guardrail wiring and the adversarial runner (#32), README
(#34) and two eval fixes (#35, #36). Codex wrote independent, well-specified pieces from
self-contained task files: CI (#21), router and PII detection (#24), Streamlit UI (#25), guardrail
functions (#28) and the evaluation harness (#33). Setup PRs #8–#11 came first.

**How it was verified.** Claude reviewed every Codex PR against the contracts before merge and
sent back fixes (hard-coded model ids in router tests, a passport-number false positive on
"passport renewal form"). Every PR passed lint, tests, Docker build and secret scanning in CI.
Victor ran each stack-level change on the ROG laptop (RTX 4060, WSL 2): Postgres persistence
across restarts, a provider smoke test against all four providers, the full lead → A2A → role
agent flow, and the evals.

**What real runs caught that tests did not.** Retired or renamed cloud model ids (Gemini 404,
NIM 410), Gemma returning empty text until thinking was disabled, a single-agent baseline cut
off at 1024 tokens, and judge calls failing on free-tier rate limits. Each became a fix PR.

**Lessons.** Freezing contracts first let two agents work in parallel without conflicts; running
the real stack early mattered more than test count.
