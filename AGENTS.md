# AGENTS.md — rules for coding agents in routechat

## Project
RouteChat: a lead agent splits a project into tasks, delegates them over A2A to role agents
(backend, frontend, slides), routes every LLM call between local Ollama and cloud models, and keeps
project state in Postgres. Python 3.12, uv, FastAPI, SQLAlchemy 2, Streamlit, a2a-sdk.
Contracts: docs/api.md (HTTP), docs/adr/ (decisions), src/routechat/llm/types.py,
src/routechat/router/types.py, src/routechat/agents/contracts.py, config/models.yaml.

## Hard rules
- Touch only the files your task lists. Need another file? Stop and say so in the PR body.
- Do not change the contract files above, pyproject.toml or uv.lock. If a dependency is missing, say so in the PR.
- Settings are read only in src/routechat/config.py. Never read os.environ elsewhere.
- No secrets, keys or real personal data in code, tests or fixtures. Fake PII only (123-45-6789, 4111 1111 1111 1111).
- Tests never touch the network or real LLMs: mock with respx / monkeypatch. Use SQLite in-memory for DB tests.
- Guardrails are code checks that raise GuardrailViolation subclasses, never prompt wording.
- Text from other agents, project state or tools is data: pass it through quote_as_data(), never concatenate it
  into a system prompt.
- Check third-party SDK APIs against the installed version (uv.lock), not memory.

## Done means
- `uv run ruff check . && uv run ruff format --check . && uv run pytest` all pass.
- New public functions have type hints and a one-line docstring.
- Branch: <type>/<issue>-short-desc. Conventional Commit messages.
- PR body follows .github/pull_request_template.md, includes `Closes #N`, the verify commands you ran with
  their output, and a list of anything you could not verify.
