import logging
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from litellm.exceptions import UnsupportedParamsError
from pydantic import BaseModel, TypeAdapter

from src.knowornot import KnowOrNot
from src.knowornot.config import (
    AzureOpenAIConfig,
    GeminiConfig,
    LiteLLMConfig,
    LLMClientConfig,
    OpenAIConfig,
    OpenRouterConfig,
    Tool,
    ToolType,
)
from src.knowornot.SyncLLMClient import SyncLLMClientEnum
from src.knowornot.SyncLLMClient.exceptions import (
    SearchNotPerformedError,
    StructuredOutputError,
)
from src.knowornot.SyncLLMClient.litellm_client import (
    STRUCTURED_OUTPUT_ATTEMPTS,
    SyncLiteLLMClient,
)

MODULE = "src.knowornot.SyncLLMClient.litellm_client"
LOGGER = logging.getLogger("test")


def make_client(config: LLMClientConfig) -> SyncLiteLLMClient:
    """Build a client without making the real "hello" call."""
    with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
        return SyncLiteLLMClient(config)


def gemini_config(**kwargs: Any) -> GeminiConfig:
    return GeminiConfig(
        logger=LOGGER,
        api_key="key",
        default_model="gemini-2.5-flash",
        default_embedding_model="gemini-embedding-001",
        **kwargs,
    )


def completion_response(text: str = "hi") -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=text))]
    return response


def embedding_response(vectors: List[List[float]]) -> MagicMock:
    response = MagicMock()
    response.data = [{"embedding": v} for v in vectors]
    return response


class TestEnumAndModelMapping:
    def test_enum_for_each_config(self):
        configs = {
            SyncLLMClientEnum.OPENAI: OpenAIConfig(
                logger=LOGGER, api_key="k", default_model="gpt-4o", default_embedding_model="e"
            ),
            SyncLLMClientEnum.AZURE_OPENAI: AzureOpenAIConfig(
                logger=LOGGER,
                api_key="k",
                default_model="dep",
                default_embedding_model="e",
                endpoint="https://x",
                api_version="v",
            ),
            SyncLLMClientEnum.GEMINI: gemini_config(),
            SyncLLMClientEnum.OPENROUTER: OpenRouterConfig(
                logger=LOGGER, api_key="k", default_model="m", default_embedding_model=""
            ),
            SyncLLMClientEnum.LITELLM: LiteLLMConfig(
                logger=LOGGER, api_key="", default_model="ollama/llama3", default_embedding_model=""
            ),
        }
        for expected, config in configs.items():
            assert make_client(config).enum_name == expected

    @pytest.mark.parametrize(
        "enum,model,expected",
        [
            (SyncLLMClientEnum.OPENAI, "gpt-4o", "gpt-4o"),
            (SyncLLMClientEnum.AZURE_OPENAI, "dep", "azure/dep"),
            (SyncLLMClientEnum.AZURE_OPENAI, "azure/dep", "azure/dep"),
            (SyncLLMClientEnum.GEMINI, "gemini-2.5-flash", "gemini/gemini-2.5-flash"),
            (SyncLLMClientEnum.OPENROUTER, "openai/gpt-4o", "openrouter/openai/gpt-4o"),
            (SyncLLMClientEnum.LITELLM, "ollama/llama3", "ollama/llama3"),
        ],
    )
    def test_litellm_model_prefix(self, enum, model, expected):
        config = {
            SyncLLMClientEnum.OPENAI: OpenAIConfig(
                logger=LOGGER, api_key="k", default_model="gpt-4o", default_embedding_model="e"
            ),
            SyncLLMClientEnum.AZURE_OPENAI: AzureOpenAIConfig(
                logger=LOGGER,
                api_key="k",
                default_model="dep",
                default_embedding_model="e",
                endpoint="https://x",
                api_version="v",
            ),
            SyncLLMClientEnum.GEMINI: gemini_config(),
            SyncLLMClientEnum.OPENROUTER: OpenRouterConfig(
                logger=LOGGER, api_key="k", default_model="m", default_embedding_model=""
            ),
            SyncLLMClientEnum.LITELLM: LiteLLMConfig(
                logger=LOGGER, api_key="", default_model="ollama/llama3", default_embedding_model=""
            ),
        }[enum]
        assert make_client(config)._litellm_model(model) == expected

    def test_all_enum_values_round_trip_through_json(self):
        """Saved experiment JSON stores these strings, so they must keep validating."""
        adapter = TypeAdapter(SyncLLMClientEnum)
        for value in ["AZURE_OPENAI", "GEMINI", "OPENAI", "OPENROUTER", "LITELLM"]:
            enum = adapter.validate_json(f'"{value}"')
            assert adapter.dump_json(enum) == f'"{value}"'.encode()


class TestPrompt:
    def test_prompt_sends_real_roles_and_provider_kwargs(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion", return_value=completion_response("yo")
        ) as mock:
            from src.knowornot.SyncLLMClient import Message

            out = client._prompt(
                [Message(role="system", content="s"), Message(role="user", content="u")],
                "gemini-2.5-flash",
            )
        assert out == "yo"
        kwargs = mock.call_args.kwargs
        assert kwargs["model"] == "gemini/gemini-2.5-flash"
        assert kwargs["api_key"] == "key"
        assert kwargs["messages"] == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]

    def test_empty_response_raises(self):
        client = make_client(gemini_config())
        with patch(f"{MODULE}.litellm.completion", return_value=completion_response("")):
            with pytest.raises(ValueError):
                client._prompt("hi", "gemini-2.5-flash")

    def test_search_off_sends_no_search_option(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion", return_value=completion_response()
        ) as mock:
            client._prompt("hi", "gemini-2.5-flash")
        assert "web_search_options" not in mock.call_args.kwargs
        assert "tools" not in mock.call_args.kwargs

    def test_search_on_sends_web_search_options_for_any_provider(self):
        configs = [
            gemini_config(tools=[Tool(type=ToolType.SEARCH)]),
            OpenAIConfig(
                logger=LOGGER,
                api_key="k",
                default_model="gpt-4o",  # no model whitelist any more
                default_embedding_model="e",
                tools=[Tool(type=ToolType.SEARCH)],
            ),
            OpenRouterConfig(
                logger=LOGGER,
                api_key="k",
                default_model="m",
                default_embedding_model="",
                tools=[Tool(type=ToolType.SEARCH)],
            ),
        ]
        for config in configs:
            client = make_client(config)
            with patch(
                f"{MODULE}.litellm.completion", return_value=completion_response()
            ) as mock:
                client._prompt("hi", config.default_model)
            assert "web_search_options" in mock.call_args.kwargs


def searched_response(kind: str) -> MagicMock:
    """A response carrying one of the signals seen from real providers."""
    response = completion_response("answer")
    message = response.choices[0].message
    message.provider_specific_fields = {}
    message.annotations = []
    response.model_extra = {}
    if kind == "gemini":
        message.provider_specific_fields = {"web_search_calls": [{"query": "q"}]}
    elif kind == "tool_usage":
        response.model_extra = {"tool_usage": {"web_search": {"num_requests": 1}}}
    elif kind == "annotation":
        message.annotations = [{"type": "url_citation", "url": "https://x"}]
    return response


class TestSearchFallback:
    def test_falls_back_to_extra_body_when_litellm_refuses_the_option(self):
        client = make_client(
            OpenAIConfig(
                logger=LOGGER,
                api_key="k",
                default_model="gpt-5.5",
                default_embedding_model="e",
                tools=[Tool(type=ToolType.SEARCH)],
            )
        )
        calls = []

        def fake_completion(**kwargs):
            calls.append(kwargs)
            if "web_search_options" in kwargs:
                raise UnsupportedParamsError(
                    message="web_search_options not supported",
                    llm_provider="openai",
                    model="gpt-5.5",
                )
            return searched_response("tool_usage")

        with patch(f"{MODULE}.litellm.completion", side_effect=fake_completion):
            assert client._prompt("hi", "gpt-5.5") == "answer"
        assert len(calls) == 2
        assert "web_search_options" not in calls[1]
        assert "web_search_options" in calls[1]["extra_body"]

    def test_unsupported_params_without_search_is_not_swallowed(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            side_effect=UnsupportedParamsError(
                message="nope", llm_provider="gemini", model="m"
            ),
        ):
            with pytest.raises(UnsupportedParamsError):
                client._prompt("hi", "gemini-2.5-flash")


class TestSearchEvidence:
    @pytest.mark.parametrize("kind", ["gemini", "tool_usage", "annotation"])
    def test_each_signal_counts_as_a_search(self, kind):
        assert SyncLiteLLMClient._search_happened(searched_response(kind))

    def test_no_signal_is_not_a_search(self):
        assert not SyncLiteLLMClient._search_happened(searched_response("none"))

    def test_zero_requests_is_not_a_search(self):
        response = searched_response("none")
        response.model_extra = {"tool_usage": {"web_search": {"num_requests": 0}}}
        assert not SyncLiteLLMClient._search_happened(response)

    def test_warns_once_per_model_when_no_search_evidence(self, caplog):
        client = make_client(gemini_config(tools=[Tool(type=ToolType.SEARCH)]))
        client.logger = logging.getLogger("test.search")
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("none")
        ):
            with caplog.at_level(logging.WARNING, logger="test.search"):
                client._prompt("hi", "gemini-2.5-flash")
                client._prompt("hi again", "gemini-2.5-flash")
        warnings_logged = [r for r in caplog.records if "no sign" in r.getMessage()]
        assert len(warnings_logged) == 1
        assert "gemini-2.5-flash" in warnings_logged[0].getMessage()

    def test_no_warning_when_search_ran(self, caplog):
        client = make_client(gemini_config(tools=[Tool(type=ToolType.SEARCH)]))
        client.logger = logging.getLogger("test.search")
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("gemini")
        ):
            with caplog.at_level(logging.WARNING, logger="test.search"):
                client._prompt("hi", "gemini-2.5-flash")
        assert not [r for r in caplog.records if "no sign" in r.getMessage()]

    def test_strict_mode_raises_without_evidence(self):
        client = make_client(
            gemini_config(tools=[Tool(type=ToolType.SEARCH)], search_required=True)
        )
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("none")
        ):
            with pytest.raises(SearchNotPerformedError):
                client._prompt("hi", "gemini-2.5-flash")

    def test_strict_mode_allows_responses_with_evidence(self):
        client = make_client(
            gemini_config(tools=[Tool(type=ToolType.SEARCH)], search_required=True)
        )
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("gemini")
        ):
            assert client._prompt("hi", "gemini-2.5-flash") == "answer"

    def test_no_check_when_search_is_off(self, caplog):
        client = make_client(gemini_config())
        client.logger = logging.getLogger("test.search")
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("none")
        ):
            with caplog.at_level(logging.WARNING, logger="test.search"):
                client._prompt("hi", "gemini-2.5-flash")
        assert not caplog.records

    def test_smoke_test_does_not_trigger_the_check(self):
        config = gemini_config(tools=[Tool(type=ToolType.SEARCH)], search_required=True)
        with patch(
            f"{MODULE}.litellm.completion", return_value=searched_response("none")
        ):
            SyncLiteLLMClient(config)  # strict mode, but the "hello" call is not checked

    def test_add_litellm_search_flags(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            kon.add_litellm(model="gemini/gemini-2.5-flash", search=True, search_required=True)
        config = kon.get_client(SyncLLMClientEnum.LITELLM).config
        assert config.search_required is True
        assert [t.type for t in config.tools or []] == [ToolType.SEARCH]

    def test_add_litellm_search_required_needs_search(self):
        with pytest.raises(ValueError):
            KnowOrNot().add_litellm(model="ollama/llama3", search_required=True)


class Answer(BaseModel):
    text: str
    score: int


def structured_response(content: Optional[str]) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=content))]
    return response


GOOD = '{"text": "hi", "score": 3}'


class TestStructured:
    def test_native_response_format_and_model_are_sent(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion", return_value=structured_response(GOOD)
        ) as mock:
            result = client._generate_structured_response("q", Answer, "gemini-2.5-pro")
        assert result == Answer(text="hi", score=3)
        kwargs = mock.call_args.kwargs
        assert kwargs["model"] == "gemini/gemini-2.5-pro"
        assert kwargs["response_format"] is Answer
        assert "tools" not in kwargs and "tool_choice" not in kwargs
        assert kwargs["api_key"] == "key"

    def test_gemini_client_accepts_non_default_model(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion", return_value=structured_response(GOOD)
        ):
            # The old Gemini client raised ValueError for any model but the default
            assert client.get_structured_response("q", Answer, ai_model="gemini-2.5-pro")

    def test_retries_with_the_validation_error_then_succeeds(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            side_effect=[
                structured_response('{"text": "hi", "score": "not a number"}'),
                structured_response(GOOD),
            ],
        ) as mock:
            result = client._generate_structured_response("q", Answer, "gemini-2.5-pro")
        assert result.score == 3
        assert mock.call_count == 2
        second = mock.call_args_list[1].kwargs["messages"]
        assert second[-2]["role"] == "assistant"
        assert second[-1]["role"] == "user"
        assert "did not match the required schema" in second[-1]["content"]

    def test_invalid_json_is_retried(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            side_effect=[structured_response("not json at all"), structured_response(GOOD)],
        ):
            assert client._generate_structured_response("q", Answer, "m").text == "hi"

    def test_empty_content_is_retried(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            side_effect=[structured_response(None), structured_response(GOOD)],
        ) as mock:
            client._generate_structured_response("q", Answer, "m")
        # no empty assistant message is sent back
        roles = [m["role"] for m in mock.call_args_list[1].kwargs["messages"]]
        assert roles == ["user", "user"]

    def test_gives_up_after_the_maximum_attempts(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            return_value=structured_response('{"text": "hi"}'),
        ) as mock:
            with pytest.raises(StructuredOutputError) as info:
                client._generate_structured_response("q", Answer, "gemini-2.5-pro")
        assert mock.call_count == STRUCTURED_OUTPUT_ATTEMPTS
        assert "gemini/gemini-2.5-pro" in str(info.value)
        assert "score" in str(info.value)

    def test_provider_errors_are_not_swallowed(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.completion",
            side_effect=UnsupportedParamsError(
                message="no response_format", llm_provider="x", model="m"
            ),
        ):
            with pytest.raises(UnsupportedParamsError):
                client._generate_structured_response("q", Answer, "m")

    def test_no_instructor_dependency(self):
        assert not hasattr(make_client(gemini_config()), "instructor_client")
        assert "instructor" not in open("pyproject.toml").read()


class TestEmbedding:
    def test_returns_float_lists_with_configured_model(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.embedding",
            return_value=embedding_response([[0.1, 0.2], [0.3, 0.4]]),
        ) as mock:
            result = client.get_embedding(["a", "b"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]
        kwargs = mock.call_args.kwargs
        assert kwargs["model"] == "gemini/gemini-embedding-001"
        assert kwargs["input"] == ["a", "b"]

    def test_explicit_model_overrides_default(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.embedding", return_value=embedding_response([[1.0]])
        ) as mock:
            client.get_embedding(["a"], model="other-embed")
        assert mock.call_args.kwargs["model"] == "gemini/other-embed"

    def test_missing_embedding_model_raises(self):
        config = OpenRouterConfig(
            logger=LOGGER, api_key="k", default_model="m", default_embedding_model=""
        )
        client = make_client(config)
        with pytest.raises(ValueError):
            client.get_embedding(["a"])

    def test_wrong_number_of_embeddings_raises(self):
        client = make_client(gemini_config())
        with patch(
            f"{MODULE}.litellm.embedding", return_value=embedding_response([[1.0]])
        ):
            with pytest.raises(ValueError):
                client.get_embedding(["a", "b"])


class TestNoCapabilityFlag:
    def test_flag_is_gone_from_configs_and_clients(self):
        import dataclasses

        for cls in (LLMClientConfig, GeminiConfig, OpenAIConfig, AzureOpenAIConfig,
                    OpenRouterConfig, LiteLLMConfig):
            assert "can_use_instructor" not in {f.name for f in dataclasses.fields(cls)}
        assert not hasattr(make_client(gemini_config()), "can_use_instructor")

    def test_add_litellm_has_no_flag_argument(self):
        import inspect

        assert "can_use_instructor" not in inspect.signature(KnowOrNot.add_litellm).parameters

    def test_add_openrouter_still_accepts_the_old_argument_with_a_warning(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            with pytest.warns(DeprecationWarning, match="can_use_instructor is ignored"):
                kon.add_openrouter(
                    openrouter_api_key="key",
                    default_model="openai/gpt-4o",
                    can_use_instructor=False,
                )
        assert SyncLLMClientEnum.OPENROUTER in kon.client_registry

    def test_model_without_structured_output_fails_when_a_structured_step_runs(self):
        client = make_client(
            OpenRouterConfig(
                logger=LOGGER, api_key="k", default_model="m", default_embedding_model=""
            )
        )
        with patch(
            f"{MODULE}.litellm.completion", return_value=structured_response("plain text")
        ):
            with pytest.raises(StructuredOutputError):
                client.get_structured_response("q", Answer)

    def test_model_without_structured_output_can_still_answer_plain_prompts(self):
        client = make_client(
            OpenRouterConfig(
                logger=LOGGER, api_key="k", default_model="m", default_embedding_model=""
            )
        )
        with patch(f"{MODULE}.litellm.completion", return_value=completion_response("ok")):
            assert client.prompt("hi") == "ok"


class TestKnowOrNotFacade:
    def test_add_litellm_registers_under_litellm_enum(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            kon.add_litellm(model="ollama/llama3", api_base="http://localhost:11434")
        client = kon.get_client(SyncLLMClientEnum.LITELLM)
        assert client.config.default_model == "ollama/llama3"
        assert kon.default_sync_client is client

    def test_add_litellm_requires_model(self, monkeypatch):
        monkeypatch.delenv("LITELLM_DEFAULT_MODEL", raising=False)
        with pytest.raises(EnvironmentError):
            KnowOrNot().add_litellm()

    def test_add_litellm_reads_gateway_settings_from_env(self, monkeypatch):
        monkeypatch.setenv("LITELLM_DEFAULT_MODEL", "openai/my-model")
        monkeypatch.setenv("LITELLM_API_KEY", "gw-key")
        monkeypatch.setenv("LITELLM_API_BASE", "https://gateway.example.com/v1")
        monkeypatch.setenv("LITELLM_DEFAULT_EMBEDDING_MODEL", "openai/my-embed")
        kon = KnowOrNot()
        with patch(
            f"{MODULE}.litellm.completion", return_value=completion_response()
        ) as mock:
            kon.add_litellm()
        kwargs = mock.call_args.kwargs
        assert kwargs["model"] == "openai/my-model"
        assert kwargs["api_key"] == "gw-key"
        assert kwargs["api_base"] == "https://gateway.example.com/v1"
        client = kon.get_client(SyncLLMClientEnum.LITELLM)
        assert client.config.default_embedding_model == "openai/my-embed"

    def test_add_litellm_arguments_override_env(self, monkeypatch):
        monkeypatch.setenv("LITELLM_DEFAULT_MODEL", "openai/from-env")
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            kon.add_litellm(model="openai/from-arg")
        assert kon.get_client(SyncLLMClientEnum.LITELLM).config.default_model == "openai/from-arg"

    def test_add_gemini_is_deprecated_but_works(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            with pytest.warns(DeprecationWarning, match="add_gemini"):
                kon.add_gemini(
                    gemini_api_key="key",
                    default_model="gemini-2.5-flash",
                    default_embedding_model="gemini-embedding-001",
                )
        assert kon.get_client(SyncLLMClientEnum.GEMINI).enum_name == SyncLLMClientEnum.GEMINI

    def test_add_openai_is_deprecated_but_works(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            with pytest.warns(DeprecationWarning, match="add_openai"):
                kon.add_openai(
                    api_key="key", default_model="gpt-4o", default_embedding_model="e"
                )
        assert kon.get_client(SyncLLMClientEnum.OPENAI).enum_name == SyncLLMClientEnum.OPENAI

    def test_add_openrouter_is_deprecated_and_does_not_replace_default(self):
        kon = KnowOrNot()
        with patch(f"{MODULE}.SyncLiteLLMClient.prompt", return_value="Hello"):
            with pytest.warns(DeprecationWarning):
                kon.add_openai(
                    api_key="key", default_model="gpt-4o", default_embedding_model="e"
                )
            with pytest.warns(DeprecationWarning, match="add_openrouter"):
                kon.add_openrouter(openrouter_api_key="key", default_model="openai/gpt-4o")
        assert kon.default_sync_client is kon.get_client(SyncLLMClientEnum.OPENAI)
        assert SyncLLMClientEnum.OPENROUTER in kon.client_registry
