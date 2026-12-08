"""Settings for the standalone UI process, independent of database configuration."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    """Read only the API location and mock-mode switch for the UI."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_base_url: str = "http://localhost:8000"
    mock_api: bool = False
