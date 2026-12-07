"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# The project folder: a relative SQLite path is taken from here, not from
# wherever the server happens to be started.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SQLITE = "sqlite:///"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HARMONY_", env_file=".env", extra="ignore", populate_by_name=True
    )

    app_name: str = "Harmony Memory Engine"
    database_url: str = "sqlite:///./harmony.db"

    # LLM used for memory extraction.
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    # Comma-separated; tried in order when the model above is overloaded.
    llm_fallback_models: str = "gemma-4-31b-it,gemini-2.5-flash"
    # Extraction runs in the background, so a slow fallback (Gemma) is fine.
    llm_timeout_seconds: float = 90.0
    # Choosing what to forget happens while the user waits: main model only,
    # one attempt, short timeout; if it fails, every candidate is deleted.
    forget_llm_timeout_seconds: float = 5.0
    # Read from GEMINI_API_KEY, or HARMONY_LLM_API_KEY as a fallback.
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "HARMONY_LLM_API_KEY"),
    )

    @field_validator("database_url")
    @classmethod
    def _anchor_sqlite_path(cls, url: str) -> str:
        """sqlite:///./harmony.db -> sqlite:////<project folder>/harmony.db."""
        if not url.startswith(_SQLITE):
            return url
        path = url[len(_SQLITE):]
        if path in ("", ":memory:") or path.startswith("file:") or Path(path).is_absolute():
            return url
        return _SQLITE + str((PROJECT_ROOT / path).resolve())

    @property
    def llm_models(self) -> list[str]:
        """Primary model first, then the fallbacks, without blanks or repeats."""
        names = [self.llm_model, *self.llm_fallback_models.split(",")]
        return list(dict.fromkeys(n.strip() for n in names if n.strip()))


@lru_cache
def get_settings() -> Settings:
    return Settings()
