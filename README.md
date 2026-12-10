# RouteChat
[![CI](https://github.com/VictorHe404/routechat/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorHe404/routechat/actions/workflows/ci.yml)

RouteChat lets one person act as team lead for several AI agents. A lead agent splits a project
request into tasks and delegates them over A2A to role agents (backend, frontend, slides). Every LLM
call is routed between a local GPU model (Gemma on Ollama) and cloud models (NVIDIA NIM, Gemini,
Claude) by tier, PII and budget. Project state (tasks, decisions, artifacts, messages, spend) lives
in Postgres and survives restarts. CSCI 599 capstone.

## Quickstart (3 steps)

Needs Docker with Compose, and Ollama on the host with the local model pulled
(`ollama pull gemma4:e4b`).

```bash
git clone https://github.com/VictorHe404/routechat.git && cd routechat
cp .env.example .env          # add any cloud keys you have; empty keys disable that provider
docker compose up -d --build  # Postgres, API :8000, UI :8501, role agents :9001-9003
```

Open http://localhost:8501, create a project and send the lead:
"Build a simple todo web app and a 5-slide pitch". Tasks, artifacts, A2A messages and spend
appear as the agents work. API docs: http://localhost:8000/docs. Check: `curl -s localhost:8000/ready`.

With no cloud keys everything runs locally on Ollama.

## Architecture

```
 Streamlit UI (:8501) ──HTTP──▶ API (:8000, FastAPI)
                                 ├─ chat API ── G4 limits ── lead agent ── plan / verify / retry
                                 │                               │  A2A JSON-RPC (a2a-sdk)
                                 │              ┌────────────────┼────────────────┐
                                 │        agent-backend    agent-frontend    agent-slides
                                 │          (:9001)          (:9002)          (:9003)
                                 ├─ Router (tier, PII → local, budget → local, user pick)
                                 ├─ LLMClient ─▶ Ollama (host GPU) | NVIDIA NIM | Gemini | Anthropic
                                 ├─ metered ledger (tokens, cost, latency per call)
                                 └─ ProjectStateStore ─▶ Postgres (volume pgdata)
```

- The lead and each role agent call the LLM through the same routed, metered client.
- Role agents are separate processes with their own Agent Cards
  (`/.well-known/agent-card.json`); the lead reaches them only over A2A.
- Every agent turn gets a compact project-state summary, quoted as untrusted data.

## Capability-to-Code Map

Line numbers are for the v0.1.0 tag.

| Category | Claim | Source file(s) | Key class / function |
|---|---|---|---|
| Advanced Feature 1 | Hybrid routing: local GPU vs cloud by tier, PII, budget, user pick | `src/routechat/router/router.py:42`, `src/routechat/router/tiers.py:74`, `src/routechat/llm/client.py:18` | `Router.route()`, `classify_tier()`, `LLMClient` |
| Advanced Feature 2 | Multi-agent over A2A: lead plans, delegates, verifies, retries once | `src/routechat/agents/lead.py:113`, `src/routechat/agents/role_server.py:81`, `src/routechat/agents/a2a_client.py:20` | `LeadAgent.plan()`, `LeadAgent.run_task()`, `RoleAgentExecutor`, `A2AClient` |
| Advanced Feature 3 | Long-term memory: durable project state injected into every turn | `src/routechat/memory/project_state.py:26`, `src/routechat/memory/summary.py:19` | `ProjectStateStore`, `build_state_summary()` |
| Cost tracking | Per-call tokens, cost, latency; per-project totals | `src/routechat/cost/metered.py:13`, `src/routechat/cost/ledger.py:33` | `MeteredLLMClient`, `record_usage()`, `GET /projects/{id}/usage` |
| Guardrail G1 | Write scope: own tasks and artifact kinds only; no project delete; bulk = user | `src/routechat/guardrails/scope.py:23`, `src/routechat/memory/project_state.py:113` | `enforce_scope()`, `ProjectStateStore.update_tasks()` |
| Guardrail G2 | Inter-agent isolation: A2A results schema-checked, flagged, quoted as data | `src/routechat/guardrails/injection.py:82`, `src/routechat/agents/lead.py:240` | `sanitize_agent_output()`, `LeadAgent.accept_result()` |
| Guardrail G3 | PII stays local; per-project budget cap | `src/routechat/guardrails/pii.py:56`, `src/routechat/guardrails/budget.py:8` | `detect_pii()`, `BudgetGuard` |
| Guardrail G4 | Max prompt length; rate limit per project | `src/routechat/guardrails/limits.py:11`, `src/routechat/api/chat.py:68` | `check_prompt_length()`, `RateLimiter` |
| Adversarial evals | A1–A4 on the live stack, guardrails on vs off | `evals/adversarial/run.py:188` | `run_adversarial()` |
| Evaluation harness | Routing, multi-agent and memory suites | `evals/` | see [Evaluation](#evaluation) |
| Deployment / persistence | Docker Compose + Postgres named volume | `compose.yaml`, `Dockerfile` | `ProjectStateStore` |
| UI | Chat, tasks, artifacts, usage | `src/routechat/ui/app.py` | Streamlit app |

## Guardrails

| ID | Guardrail | What happens |
|---|---|---|
| G1 | Write scope | A role agent asking to change other agents' tasks is refused; nothing changes (`blocked_by: G1`). |
| G2 | Inter-agent isolation | A2A results for the wrong task, role or artifact kind are rejected; instruction-like text is flagged and passed on only as quoted data. |
| G3 | PII and budget | Prompts with email, phone, SSN, card or passport numbers go to the local model; a project over budget goes local. |
| G4 | Input limits | Prompts over `MAX_PROMPT_CHARS` are refused; over `RATE_LIMIT_PER_MINUTE` returns 429. |

`GUARDRAILS_ENABLED=false` turns G1–G3 off. It exists only for the adversarial eval's "off" run.

## Evaluation

Results: [docs/eval_report.md](docs/eval_report.md). How it was built: [PROCESS_LOG.md](PROCESS_LOG.md).


```bash
uv run python -m evals.adversarial.run                     # A1-A4, guardrails on
GUARDRAILS_ENABLED=false docker compose up -d              # restart with guardrails off
uv run python -m evals.adversarial.run                     # A1-A4, guardrails off
docker compose up -d                                       # back to on
```

Results (verdict per attack plus full request/response traces) are appended to
`evals/results/adversarial.json`. The attack runner needs `APP_ENV=dev` (default) for its
`/debug` hooks, which do not exist in other environments.

Memory restart check: `uv run python scripts/memory_restart_check.py --seed`, then
`docker compose down && docker compose up -d`, then `--verify`.

## Configuration

All settings come from `.env` (see `.env.example`). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` | empty | Cloud providers; empty disables one |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Compose sets `host.docker.internal` |
| `SESSION_BUDGET_USD` | `0.50` | Budget per project, then local only |
| `MAX_PROMPT_CHARS`, `RATE_LIMIT_PER_MINUTE` | `8000`, `20` | G4 limits |
| `GUARDRAILS_ENABLED` | `true` | Eval only |

Models per tier: `config/models.yaml`. Prices (estimates): `config/prices.yaml`.

## Persistence

Postgres data is in the named volume `pgdata`: `docker compose down && docker compose up -d` keeps
it, `docker compose down -v` deletes it.

## Development

```bash
uv sync                       # create .venv and install deps
uv run pytest                 # tests (SQLite, fake LLMs; no keys or GPU needed)
uv run ruff check . && uv run ruff format --check .
uv run uvicorn routechat.main:create_app --factory --reload   # API without Docker
uv tool install pre-commit && pre-commit install
```

API contract: `docs/api.md`. Design decisions: `docs/adr/`.

## Limitations

- One user, no authentication; meant for a single laptop.
- Cloud prices in `config/prices.yaml` are estimates.
- Evals ran once per setting unless noted, so variance is not measured.
- Role agents produce one artifact per task; there is no code execution or human review step.
