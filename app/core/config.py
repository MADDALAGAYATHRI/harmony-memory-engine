"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    @property
    def llm_models(self) -> list[str]:
        """Primary model first, then the fallbacks, without blanks or repeats."""
        names = [self.llm_model, *self.llm_fallback_models.split(",")]
        return list(dict.fromkeys(n.strip() for n in names if n.strip()))


@lru_cache
def get_settings() -> Settings:
    return Settings()
