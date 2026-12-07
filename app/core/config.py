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
    llm_model: str = "gemini-2.5-flash"
    # Comma-separated; tried in order when the model above is overloaded.
    llm_fallback_models: str = ""
    llm_timeout_seconds: float = 30.0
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
