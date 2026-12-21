from typing import Any, Dict, List, Optional, Type, TypeVar, Union, cast

import instructor
import litellm
from litellm import EmbeddingResponse, ModelResponse
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from ..config import (
    AzureOpenAIConfig,
    GeminiConfig,
    LiteLLMConfig,
    LLMClientConfig,
    OpenAIConfig,
    OpenRouterConfig,
    ToolType,
)
from . import Message, SyncLLMClient, SyncLLMClientEnum
from .exceptions import InitialCallFailedException

T = TypeVar("T", bound=BaseModel)

# Models that perform web search natively when called through the OpenAI API.
OPENAI_SEARCH_MODELS = ["gpt-4o-search-preview"]


class SyncLiteLLMClient(SyncLLMClient):
    """A single litellm-backed client for every supported provider.

    The provider is taken from the type of `config` (OpenAI, Azure, Gemini,
    OpenRouter or the generic `LiteLLMConfig`). It decides how model names
    are prefixed for litellm, which extra keyword arguments are sent and which
    `SyncLLMClientEnum` value the client is registered under.
    """

    def __init__(self, config: LLMClientConfig):
        super().__init__(config)
        self.config: LLMClientConfig = config
        self.logger = config.logger

        self._enum = self._enum_for(config)
        self._validate_tools()
        self.instructor_client = instructor.from_litellm(litellm.completion)

        try:
            self.prompt("hello", ai_model=self.config.default_model)
        except Exception as e:
            raise InitialCallFailedException(
                model_name=self.config.default_model, error_message=str(e)
            )

        self.logger.info(
            f"Using model: {self.config.default_model} as the default model"
        )

    # ------------------------------------------------------------------
    # Provider handling
    # ------------------------------------------------------------------
    @staticmethod
    def _enum_for(config: LLMClientConfig) -> SyncLLMClientEnum:
        if isinstance(config, AzureOpenAIConfig):
            return SyncLLMClientEnum.AZURE_OPENAI
        if isinstance(config, OpenAIConfig):
            return SyncLLMClientEnum.OPENAI
        if isinstance(config, GeminiConfig):
            return SyncLLMClientEnum.GEMINI
        if isinstance(config, OpenRouterConfig):
            return SyncLLMClientEnum.OPENROUTER
        if isinstance(config, LiteLLMConfig):
            return SyncLLMClientEnum.LITELLM
        raise ValueError(f"Unsupported config type for litellm: {type(config)}")

    def _litellm_model(self, model: str) -> str:
        """Turn a model / deployment name into a litellm model string."""
        prefix = {
            SyncLLMClientEnum.AZURE_OPENAI: "azure/",
            SyncLLMClientEnum.GEMINI: "gemini/",
            SyncLLMClientEnum.OPENROUTER: "openrouter/",
        }.get(self._enum)
        if prefix and not model.startswith(prefix):
            return prefix + model
        return model

    def _provider_kwargs(self) -> Dict[str, Any]:
        """Credentials and endpoint settings sent with every litellm call."""
        config = self.config
        kwargs: Dict[str, Any] = {}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if isinstance(config, AzureOpenAIConfig):
            kwargs["api_base"] = config.endpoint
            kwargs["api_version"] = config.api_version
        elif isinstance(config, OpenAIConfig):
            if config.organization:
                kwargs["organization"] = config.organization
        elif isinstance(config, LiteLLMConfig):
            if config.api_base:
                kwargs["api_base"] = config.api_base
            if config.api_version:
                kwargs["api_version"] = config.api_version
            kwargs.update(config.extra_kwargs)
        return kwargs

    def _validate_tools(self) -> None:
        if not self.config.tools:
            return
        for tool in self.config.tools:
            if tool.type != ToolType.SEARCH:
                raise ValueError(f"Tool type {tool.type} is not supported.")
            if self._enum == SyncLLMClientEnum.GEMINI:
                continue
            if self._enum == SyncLLMClientEnum.OPENAI:
                if self.config.default_model not in OPENAI_SEARCH_MODELS:
                    raise ValueError(
                        f"Search tool requires one of {OPENAI_SEARCH_MODELS} for OpenAI, "
                        f"but the default model is {self.config.default_model}."
                    )
                continue
            raise ValueError(
                f"The search tool is not supported for {self._enum.value} clients."
            )

    def _tool_kwargs(self) -> Dict[str, Any]:
        """Search tool arguments for plain (non-structured) prompts."""
        if not self.config.tools:
            return {}
        if self._enum == SyncLLMClientEnum.GEMINI:
            return {"tools": [{"googleSearch": {}}]}
        if self._enum == SyncLLMClientEnum.OPENAI:
            return {"web_search_options": {}}
        return {}

    # ------------------------------------------------------------------
    # SyncLLMClient interface
    # ------------------------------------------------------------------
    @staticmethod
    def _to_messages(
        prompt: Union[str, List[Message]],
    ) -> List[ChatCompletionMessageParam]:
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        messages: List[ChatCompletionMessageParam] = []
        for m in prompt:
            if m.role == "user":
                messages.append({"role": "user", "content": m.content})
            elif m.role == "system":
                messages.append({"role": "system", "content": m.content})
            elif m.role == "assistant":
                messages.append({"role": "assistant", "content": m.content})
        return messages

    def _prompt(self, prompt: Union[str, List[Message]], ai_model: str) -> str:
        """Send a prompt through litellm and return the text of the response.

        Raises:
            ValueError: If the response does not contain any content.
        """
        response = cast(
            ModelResponse,
            litellm.completion(
                model=self._litellm_model(ai_model),
                messages=self._to_messages(prompt),
                **self._provider_kwargs(),
                **self._tool_kwargs(),
            ),
        )
        output = cast(Any, response.choices[0]).message.content
        if not output:
            raise ValueError(
                f"Expected output that was not none for {prompt} but got {output}"
            )
        return output

    def _generate_structured_response(
        self,
        prompt: Union[str, List[Message]],
        response_model: Type[T],
        model_used: str,
    ) -> T:
        """Generate a structured response through litellm and instructor."""
        return self.instructor_client.chat.completions.create(
            model=self._litellm_model(model_used),
            messages=self._to_messages(prompt),
            response_model=response_model,
            **self._provider_kwargs(),
        )

    def get_embedding(
        self, prompt_list: List[str], model: Optional[str] = None
    ) -> List[List[float]]:
        """Get embeddings for a list of prompts.

        Uses `model` if given, otherwise the configured default embedding model.

        Raises:
            ValueError: If no embedding model is configured, or the API returns
                no embedding for the prompts.
        """
        model_to_use = model or self.config.default_embedding_model
        if not model_to_use:
            raise ValueError(
                f"No embedding model configured for {self._enum.value} client"
            )

        response = cast(
            EmbeddingResponse,
            litellm.embedding(
                model=self._litellm_model(model_to_use),
                input=prompt_list,
                **self._provider_kwargs(),
            ),
        )
        data = response.data
        if not data or len(data) != len(prompt_list):
            raise ValueError(
                f"Expected {len(prompt_list)} embeddings but got {len(data) if data else 0}"
            )
        return [list(item["embedding"]) for item in data]

    @property
    def enum_name(self) -> SyncLLMClientEnum:
        return self._enum
