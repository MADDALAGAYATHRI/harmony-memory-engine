import json

import httpx
import pytest

from app.core.config import Settings
from app.schemas.extraction import ExtractionOutput
from app.services.llm import (
    FakeLLM,
    GeminiClient,
    LLMError,
    LLMResponse,
    TokenUsage,
    generate_json,
    get_forget_llm,
    get_llm,
)

GOOD = {"account_holder_speaking": True, "operations": []}
MODELS = ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]


def ok(text='{"operations": []}', thoughts=0) -> httpx.Response:
    return httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 40,
                          "thoughtsTokenCount": thoughts},
    })


class ScriptedGemini:
    """An httpx transport that answers per model from a script, and logs requests."""

    def __init__(self, script: dict[str, list]) -> None:
        self.script = {model: list(answers) for model, answers in script.items()}
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        model = request.url.path.split("/models/")[1].split(":")[0]
        self.requests.append((model, json.loads(request.content)))
        answer = self.script[model].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def models_called(self) -> list[str]:
        return [model for model, _ in self.requests]


def client(transport: ScriptedGemini, sleeps: list | None = None) -> GeminiClient:
    return GeminiClient(
        MODELS, "test-key", http=httpx.Client(transport=httpx.MockTransport(transport)),
        retry_wait=2.0, sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )


TIMEOUT = httpx.ReadTimeout("slow")


# --- request format -------------------------------------------------------------


def test_request_asks_for_json_at_temperature_zero_without_thinking():
    gemini = ScriptedGemini({"gemini-2.5-flash": [ok(thoughts=0)]})

    response = client(gemini).generate("SYSTEM", "PROMPT")

    model, body = gemini.requests[0]
    assert model == "gemini-2.5-flash"
    assert body["generationConfig"] == {
        "temperature": 0, "responseMimeType": "application/json",
        "thinkingConfig": {"thinkingBudget": 0}}
    assert body["systemInstruction"]["parts"][0]["text"] == "SYSTEM"
    assert body["contents"][0]["parts"][0]["text"] == "PROMPT"
    assert response.model == "gemini-2.5-flash"
    assert response.usage == TokenUsage(input_tokens=900, output_tokens=40, thinking_tokens=0)


def test_flash_lite_gets_its_lowest_thinking_level_because_it_rejects_zero():
    gemini = ScriptedGemini({"gemini-3.5-flash-lite": [ok()]})
    client(gemini).generate("s", "p", model="gemini-3.5-flash-lite")
    assert gemini.requests[0][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}


def test_thought_parts_are_dropped_but_their_tokens_are_counted():
    answer = httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "{}"}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}})
    response = client(ScriptedGemini({"gemini-2.5-flash": [answer]})).generate("s", "p")
    assert response.text == "{}"
    assert response.usage == TokenUsage(10, 12, 7)


def test_api_key_header_is_sent_but_never_appears_in_errors():
    seen = {}

    def handler(request):
        seen["key"] = request.headers["x-goog-api-key"]
        return httpx.Response(400, text="bad request")

    gemini = GeminiClient(MODELS, "test-key", http=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMError) as exc:
        gemini.generate("s", "p")
    assert seen["key"] == "test-key"
    assert "test-key" not in str(exc.value)


# --- overload: retry once, then the next model -----------------------------------


@pytest.mark.parametrize("first_failure", [httpx.Response(503), httpx.Response(429), TIMEOUT])
def test_overload_is_retried_once_on_the_same_model_after_a_short_wait(first_failure):
    gemini = ScriptedGemini({"gemini-2.5-flash": [first_failure, ok()]})
    sleeps = []

    response = client(gemini, sleeps).generate("s", "p")

    assert gemini.models_called == ["gemini-2.5-flash", "gemini-2.5-flash"]
    assert sleeps == [2.0]
    assert response.model == "gemini-2.5-flash"


def test_still_overloaded_after_the_retry_moves_down_the_list():
    gemini = ScriptedGemini({
        "gemini-2.5-flash": [httpx.Response(503), TIMEOUT],
        "gemini-3.5-flash": [httpx.Response(429), httpx.Response(503)],
        "gemini-3.5-flash-lite": [ok()],
    })

    response = client(gemini).generate("s", "p")

    assert gemini.models_called == ["gemini-2.5-flash"] * 2 + ["gemini-3.5-flash"] * 2 + [
        "gemini-3.5-flash-lite"]
    assert response.model == "gemini-3.5-flash-lite"


def test_every_model_overloaded_is_an_error_listing_each_attempt():
    gemini = ScriptedGemini({m: [httpx.Response(503), httpx.Response(503)] for m in MODELS})
    with pytest.raises(LLMError, match="All models overloaded") as exc:
        client(gemini).generate("s", "p")
    assert len(gemini.requests) == 6
    assert "gemini-3.5-flash-lite attempt 2: HTTP 503" in str(exc.value)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
def test_other_errors_do_not_retry_or_fall_back(status):
    gemini = ScriptedGemini({"gemini-2.5-flash": [httpx.Response(status, text="nope")]})
    with pytest.raises(LLMError, match=f"HTTP {status}"):
        client(gemini).generate("s", "p")
    assert gemini.models_called == ["gemini-2.5-flash"]


def test_pinned_model_is_retried_but_never_swapped():
    gemini = ScriptedGemini({"gemini-3.5-flash": [httpx.Response(503), httpx.Response(503)]})
    with pytest.raises(LLMError):
        client(gemini).generate("s", "p", model="gemini-3.5-flash")
    assert gemini.models_called == ["gemini-3.5-flash", "gemini-3.5-flash"]


def test_models_must_be_a_list():
    with pytest.raises(TypeError):
        GeminiClient("gemini-2.5-flash", "k")


# --- broken JSON: one retry on the same model -------------------------------------


def test_broken_json_is_retried_once_on_the_model_that_answered():
    gemini = ScriptedGemini({
        "gemini-2.5-flash": [httpx.Response(503), httpx.Response(503)],
        "gemini-3.5-flash": [ok("{broken"), ok(json.dumps(GOOD))],
    })

    result = generate_json(client(gemini), "s", "p", ExtractionOutput.model_validate_json)

    # The retry went to the fallback that answered, not back to the top of the list.
    assert gemini.models_called == ["gemini-2.5-flash", "gemini-2.5-flash",
                                    "gemini-3.5-flash", "gemini-3.5-flash"]
    assert result.model == "gemini-3.5-flash"
    assert result.raw_outputs == ["{broken", json.dumps(GOOD)]
    assert result.usage.input_tokens == 1800


def test_broken_json_twice_gives_up_without_switching_models():
    llm = FakeLLM(["not json", '{"operations": "not a list"}'])
    with pytest.raises(LLMError, match="fake-model returned unusable JSON twice"):
        generate_json(llm, "s", "p", ExtractionOutput.model_validate_json)
    assert llm.models_requested == [None, "fake-model"]


def test_valid_json_needs_no_retry():
    result = generate_json(FakeLLM([GOOD]), "s", "p", ExtractionOutput.model_validate_json)
    assert len(result.raw_outputs) == 1 and result.model == "fake-model"


# --- settings ------------------------------------------------------------------------


def test_model_list_comes_from_settings_in_order_without_blanks_or_repeats():
    settings = Settings(_env_file=None, llm_model="gemini-2.5-flash",
                        llm_fallback_models=" gemini-3.5-flash, ,gemini-2.5-flash,gemini-3.5-flash-lite ")
    assert settings.llm_models == MODELS
    defaults = Settings(_env_file=None)
    assert defaults.llm_models == ["gemini-3.5-flash-lite", "gemma-4-31b-it", "gemini-2.5-flash"]
    assert (defaults.llm_timeout_seconds, defaults.forget_llm_timeout_seconds) == (90.0, 5.0)


def test_get_llm_needs_gemini_and_a_key():
    with pytest.raises(LLMError, match="provider"):
        get_llm(Settings(_env_file=None, llm_provider="openai", llm_api_key="k"))
    with pytest.raises(LLMError, match="key"):
        get_llm(Settings(_env_file=None, llm_api_key=""))
    llm = get_llm(Settings(_env_file=None, llm_api_key="k", llm_fallback_models="gemma-4-31b-it"))
    assert isinstance(llm, GeminiClient) and llm.models == ["gemini-3.5-flash-lite", "gemma-4-31b-it"]


def test_forget_client_uses_the_main_model_once_with_a_short_timeout():
    forget_llm = get_forget_llm(Settings(_env_file=None, llm_api_key="k"))
    assert forget_llm.models == ["gemini-3.5-flash-lite"]
    assert forget_llm._attempts == 1
    assert forget_llm._http.timeout.read == 5.0
    assert get_llm(Settings(_env_file=None, llm_api_key="k"))._http.timeout.read == 90.0


def test_one_attempt_per_model_means_no_retry_and_no_wait():
    gemini = ScriptedGemini({"gemini-2.5-flash": [TIMEOUT]})
    sleeps = []
    one_shot = GeminiClient(["gemini-2.5-flash"], "k", attempts_per_model=1, sleep=sleeps.append,
                            http=httpx.Client(transport=httpx.MockTransport(gemini)))
    with pytest.raises(LLMError, match="timeout"):
        one_shot.generate("s", "p")
    assert gemini.models_called == ["gemini-2.5-flash"] and sleeps == []


def test_gemma_gets_thinking_level_minimal():
    gemini = ScriptedGemini({"gemma-4-31b-it": [ok()]})
    client(gemini).generate("s", "p", model="gemma-4-31b-it")
    assert gemini.requests[0][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}


def test_llm_response_records_the_model():
    assert LLMResponse(text="{}", model="m").model == "m"
