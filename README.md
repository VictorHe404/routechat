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
