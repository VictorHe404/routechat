"""Standalone evaluation settings; importing evals never requires a database URL."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalSettings(BaseSettings):
    """Read evaluation options and unprefixed judge keys from environment or .env."""

    model_config = SettingsConfigDict(
        env_prefix="EVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )
    api_base_url: str = "http://localhost:8000"
    judge_provider: Literal["gemini", "anthropic"] = "gemini"
    judge_model: str = "gemini-flash-latest"
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
