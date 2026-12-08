"""Application settings, loaded once from environment variables (and .env in dev).

Rule: this is the ONLY module that reads the environment. Everything else receives a Settings.
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # unrelated vars in .env must not crash startup
    )

    # Required: no default, so a missing value fails at startup, not on first request.
    database_url: SecretStr  # contains the DB password -> never printed or logged

    # Optional, with safe defaults.
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # LLM providers. Keys come from .env (no BYOK UI in v1, see PRD scope).
    # A provider whose key is missing is simply not registered.
    ollama_base_url: str = "http://localhost:11434"
    nvidia_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    models_config_path: str = "config/models.yaml"

    # Guardrails (G3 budget, G4 limits). Set GUARDRAILS_ENABLED=false only for the "off" eval run.
    session_budget_usd: float = 0.50
    max_prompt_chars: int = 8000
    rate_limit_per_minute: int = 20
    guardrails_enabled: bool = True

    # Role agents (A2A). Comma-separated role=url pairs, e.g.
    # "backend=http://agent-backend:9001,frontend=http://agent-frontend:9002"
    agent_urls: str = ""
    # Set only in role-agent containers.
    agent_role: Literal["backend", "frontend", "slides"] = "backend"
    agent_port: int = 9001
    agent_public_url: str = ""  # URL other containers use, e.g. http://agent-backend:9001/

    def agent_url_map(self) -> dict[str, str]:
        """Parse AGENT_URLS ("role=url,role=url") into a dict."""
        pairs = (p.split("=", 1) for p in self.agent_urls.split(",") if "=" in p)
        return {role.strip(): url.strip() for role, url in pairs}


@lru_cache
def get_settings() -> Settings:
    """Read the environment once per process."""
    return Settings()  # type: ignore[call-arg]  # values come from env, not arguments
