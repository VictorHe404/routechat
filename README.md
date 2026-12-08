# RouteChat
[![CI](https://github.com/VictorHe404/routechat/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorHe404/routechat/actions/workflows/ci.yml)

A lead agent splits a project into tasks, delegates them over A2A to role agents on different models, routes every call between a local GPU model and cloud models, and keeps durable project state.

## Dev setup

```bash
uv sync                 # create .venv and install deps
uv run pytest           # run tests
cp .env.example .env    # then edit values
uv run uvicorn routechat.main:create_app --factory --reload   # http://localhost:8000/docs
uv tool install pre-commit
pre-commit install
```

## Run the stack (Docker Compose)

```bash
cp .env.example .env          # fill in provider keys; compose overrides DATABASE_URL and OLLAMA_BASE_URL
docker compose up -d --build
curl -s localhost:8000/ready  # {"status":"ready"}
# UI: http://localhost:8501
```

Postgres data is in the named volume `pgdata`: `docker compose down && docker compose up -d` keeps it,
`docker compose down -v` deletes it. Ollama runs on the host; containers reach it at
`http://host.docker.internal:11434`.
