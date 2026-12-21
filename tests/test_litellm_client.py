import logging
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest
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
from src.knowornot.SyncLLMClient.litellm_client import SyncLiteLLMClient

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

    def test_gemini_search_tool(self):
        client = make_client(gemini_config(tools=[Tool(type=ToolType.SEARCH)]))
        with patch(
            f"{MODULE}.litellm.completion", return_value=completion_response()
        ) as mock:
            client._prompt("hi", "gemini-2.5-flash")
        assert mock.call_args.kwargs["tools"] == [{"googleSearch": {}}]

    def test_openai_search_requires_search_model(self):
        config = OpenAIConfig(
            logger=LOGGER,
            api_key="k",
            default_model="gpt-4o",
            default_embedding_model="e",
            tools=[Tool(type=ToolType.SEARCH)],
        )
        with pytest.raises(ValueError):
            make_client(config)

    def test_search_unsupported_on_openrouter(self):
        config = OpenRouterConfig(
            logger=LOGGER,
            api_key="k",
            default_model="m",
            default_embedding_model="",
            tools=[Tool(type=ToolType.SEARCH)],
        )
        with pytest.raises(ValueError):
            make_client(config)


class TestStructured:
    def test_model_is_passed_per_call(self):
        class Answer(BaseModel):
            text: str

        client = make_client(gemini_config())
        client.instructor_client = MagicMock()
        client._generate_structured_response("q", Answer, "gemini-2.5-pro")
        kwargs = client.instructor_client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "gemini/gemini-2.5-pro"
        assert kwargs["response_model"] is Answer

    def test_gemini_client_accepts_non_default_model(self):
        class Answer(BaseModel):
            text: str

        client = make_client(gemini_config())
        client.instructor_client = MagicMock()
        # The old Gemini client raised ValueError for any model but the default
        client.get_structured_response("q", Answer, ai_model="gemini-2.5-pro")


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
