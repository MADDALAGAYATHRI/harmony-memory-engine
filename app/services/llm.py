"""A minimal LLM client: Gemini over REST, plus a FakeLLM for tests.

No SDK: one HTTPS call with httpx keeps dependencies small and the request
easy to inspect.

Two kinds of retry, kept separate on purpose:
- Overload (HTTP 503, HTTP 429, timeout): retry the same model once after a
  short wait; if it still fails, move to the next model in the list.
- Broken JSON: retry once on the SAME model (generate_json). Never switch
  models for this, so a bad answer can't be blamed on a fallback.
Every response records which model produced it.
"""

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

OVERLOADED_STATUSES = frozenset({429, 503})

# Extraction doesn't need thinking. thinkingBudget 0 turns it off on
# gemini-2.5-flash and gemini-3.5-flash. Models that reject 0 get their lowest
# setting here. Checked against the live API on 2026-12-07:
#   gemini-3.5-flash-lite: thinkingBudget 0 -> HTTP 400; lowest is thinkingLevel "minimal".
#   gemma-4-31b-it: "Thinking budget is not supported"; thinkingLevel "minimal" works.
THINKING_OFF: dict[str, Any] = {"thinkingBudget": 0}
LOWEST_THINKING: dict[str, dict[str, Any]] = {
    "gemini-3.5-flash-lite": {"thinkingLevel": "minimal"},
    "gemma-4-31b-it": {"thinkingLevel": "minimal"},
}

T = TypeVar("T")


class LLMError(Exception):
    """The LLM call failed, or returned unusable output twice."""


class ModelOverloaded(LLMError):
    """A 503, 429 or timeout: worth retrying, or trying another model."""


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    thinking_tokens: int = 0  # the thinking share of output_tokens, kept for visibility

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.thinking_tokens + other.thinking_tokens,
        )


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMClient(Protocol):
    def generate(self, system: str, prompt: str, model: str | None = None) -> LLMResponse:
        """Return JSON text from the model. With `model`, use only that model."""
        ...


def thinking_config(model: str) -> dict[str, Any]:
    return LOWEST_THINKING.get(model, THINKING_OFF)


class GeminiClient:
    def __init__(
        self,
        models: list[str],
        api_key: str,
        http: httpx.Client | None = None,
        timeout: float = 30.0,
        retry_wait: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        attempts_per_model: int = 2,
    ) -> None:
        if isinstance(models, str):
            raise TypeError("models must be a list of model names, not a string")
        if not models:
            raise LLMError("No Gemini model configured")
        self.models = models
        self._api_key = api_key
        self._http = http or httpx.Client(timeout=timeout)
        self._retry_wait = retry_wait
        self._sleep = sleep
        self._attempts = attempts_per_model

    def generate(self, system: str, prompt: str, model: str | None = None) -> LLMResponse:
        failures: list[str] = []
        for name in [model] if model else self.models:
            for attempt in range(self._attempts):
                try:
                    return self._call(name, system, prompt)
                except ModelOverloaded as exc:
                    failures.append(f"{name} attempt {attempt + 1}: {exc}")
                    logger.warning("%s overloaded (%s), attempt %d", name, exc, attempt + 1)
                    if attempt + 1 < self._attempts:
                        self._sleep(self._retry_wait)
        raise LLMError("All models overloaded: " + "; ".join(failures))

    def _call(self, model: str, system: str, prompt: str) -> LLMResponse:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "thinkingConfig": thinking_config(model),
            },
        }
        try:
            response = self._http.post(
                GEMINI_URL.format(model=model),
                headers={"x-goog-api-key": self._api_key},
                json=body,
            )
        except httpx.TimeoutException:
            raise ModelOverloaded("timeout") from None
        except httpx.HTTPError as exc:
            # Never include the request here: its headers carry the API key.
            raise LLMError(f"{model}: request failed ({type(exc).__name__})") from None

        if response.status_code in OVERLOADED_STATUSES:
            raise ModelOverloaded(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise LLMError(f"{model}: HTTP {response.status_code}: {response.text[:300]}")

        data = response.json()
        meta = data.get("usageMetadata", {})
        thinking = meta.get("thoughtsTokenCount", 0)
        usage = TokenUsage(
            input_tokens=meta.get("promptTokenCount", 0),
            output_tokens=meta.get("candidatesTokenCount", 0) + thinking,
            thinking_tokens=thinking,
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            # e.g. blocked by safety filters: treated like broken output.
            return LLMResponse(text="", model=model, usage=usage)
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return LLMResponse(text=text, model=model, usage=usage)


class FakeLLM:
    """Returns scripted responses in order; records every call it receives.

    Each response may be a dict (sent as JSON) or a raw string (to simulate
    broken output). The last response repeats if called more times.
    """

    def __init__(self, responses: Iterable[dict[str, Any] | str], model: str = "fake-model") -> None:
        self.responses = list(responses)
        self.model = model
        self.calls: list[tuple[str, str]] = []
        self.models_requested: list[str | None] = []

    @classmethod
    def returning(
        cls, operations: list[dict[str, Any]], account_holder_speaking: bool = True
    ) -> "FakeLLM":
        return cls(
            [{"account_holder_speaking": account_holder_speaking, "operations": operations}]
        )

    def generate(self, system: str, prompt: str, model: str | None = None) -> LLMResponse:
        self.calls.append((system, prompt))
        self.models_requested.append(model)
        index = min(len(self.calls), len(self.responses)) - 1
        response = self.responses[index]
        text = response if isinstance(response, str) else json.dumps(response)
        return LLMResponse(
            text=text, model=model or self.model, usage=TokenUsage(input_tokens=100, output_tokens=20)
        )


@dataclass
class JSONResult[T]:
    value: T
    model: str  # the model whose answer was used
    raw_outputs: list[str]  # every raw text received, including a broken first attempt
    usage: TokenUsage


def generate_json(
    llm: LLMClient, system: str, prompt: str, parse: Callable[[str], T]
) -> JSONResult[T]:
    """Call the LLM and parse its JSON, retrying once on the same model if parsing fails."""
    raw_outputs: list[str] = []
    usage = TokenUsage()
    model: str | None = None
    last_error: Exception | None = None
    for _attempt in range(2):
        response = llm.generate(system, prompt, model=model)
        model = response.model  # pin the retry to whichever model answered
        raw_outputs.append(response.text)
        usage = usage + response.usage
        try:
            return JSONResult(parse(response.text), model, raw_outputs, usage)
        except ValueError as exc:  # json.JSONDecodeError and pydantic ValidationError
            last_error = exc
    raise LLMError(f"{model} returned unusable JSON twice: {last_error}")


def _api_key(settings: Settings) -> str:
    if settings.llm_provider != "gemini":
        raise LLMError(f"Unsupported LLM provider: {settings.llm_provider!r}")
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        raise LLMError("No Gemini API key: set GEMINI_API_KEY in .env")
    return settings.llm_api_key.get_secret_value()


def get_llm(settings: Settings) -> LLMClient:
    """For extraction: the full model list, retries and fallbacks, long timeout."""
    return GeminiClient(settings.llm_models, _api_key(settings), timeout=settings.llm_timeout_seconds)


def get_forget_llm(settings: Settings) -> LLMClient:
    """For choosing what to forget while the user waits: main model, one try, short timeout."""
    return GeminiClient(
        settings.llm_models[:1],
        _api_key(settings),
        timeout=settings.forget_llm_timeout_seconds,
        attempts_per_model=1,
    )
