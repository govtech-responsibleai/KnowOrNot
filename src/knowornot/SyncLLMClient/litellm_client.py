from typing import Any, Dict, List, Optional, Type, TypeVar, Union, cast

import litellm
from litellm import EmbeddingResponse, ModelResponse
from litellm.exceptions import UnsupportedParamsError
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
from .exceptions import (
    InitialCallFailedException,
    SearchNotPerformedError,
    StructuredOutputError,
)

T = TypeVar("T", bound=BaseModel)

# How many times to ask for structured output before giving up. After a response
# that fails validation, the error is sent back to the model for the next attempt.
STRUCTURED_OUTPUT_ATTEMPTS = 3
MAX_ERROR_CHARS = 500

class SyncLiteLLMClient(SyncLLMClient):
    """A single litellm-backed client for every supported provider.

    The provider is taken from the type of `config` (OpenAI, Azure, Gemini,
    OpenRouter or the generic `LiteLLMConfig`). It decides how model names
    are prefixed for litellm, which extra keyword arguments are sent and which
    `SyncLLMClientEnum` value the client is registered under by default; pass
    `name` to register it under a different name.
    """

    def __init__(self, config: LLMClientConfig, name: Optional[str] = None):
        super().__init__(config)
        self.config: LLMClientConfig = config
        self.logger = config.logger

        # `_enum` is the provider kind, which decides model prefixes and kwargs.
        # `_name` is the registry key; it defaults to the provider kind's name.
        self._enum = self._enum_for(config)
        self._name = name or self._enum.value
        self._validate_tools()
        self._warned_no_search: set = set()
        # The "hello" smoke test below should not trigger the no-search check.
        self._check_search = False

        try:
            self.prompt("hello", ai_model=self.config.default_model)
        except Exception as e:
            raise InitialCallFailedException(
                model_name=self.config.default_model, error_message=str(e)
            )

        self._check_search = True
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
        for tool in self.config.tools or []:
            if tool.type != ToolType.SEARCH:
                raise ValueError(f"Tool type {tool.type} is not supported.")

    @property
    def _search_enabled(self) -> bool:
        return any(t.type == ToolType.SEARCH for t in self.config.tools or [])

    def _tool_kwargs(self) -> Dict[str, Any]:
        """Search arguments for plain (non-structured) prompts.

        litellm translates `web_search_options` for providers that support it.
        Whether the provider or gateway honours it for a given model is checked
        after the call, see `_check_search_happened`.
        """
        if not self._search_enabled:
            return {}
        return {"web_search_options": {"search_context_size": "medium"}}

    @staticmethod
    def _search_happened(response: Any) -> bool:
        """Whether the response shows evidence that a web search ran.

        Looks for the signals seen from litellm: Gemini's `web_search_calls`,
        a gateway's `tool_usage.web_search.num_requests`, and url_citation
        annotations. The absence of all of them does not prove that no search
        ran, only that none was reported.
        """
        message = response.choices[0].message
        fields = getattr(message, "provider_specific_fields", None)
        if isinstance(fields, dict) and fields.get("web_search_calls"):
            return True
        extra = getattr(response, "model_extra", None)
        tool_usage = extra.get("tool_usage") if isinstance(extra, dict) else None
        if isinstance(tool_usage, dict):
            web = tool_usage.get("web_search")
            if isinstance(web, dict) and (web.get("num_requests") or 0) > 0:
                return True
        annotations = getattr(message, "annotations", None)
        if isinstance(annotations, list):
            for a in annotations:
                kind = a.get("type") if isinstance(a, dict) else getattr(a, "type", None)
                if kind == "url_citation":
                    return True
        return False

    def _check_search_happened(self, response: Any, model: str) -> None:
        """Warn (or raise, in strict mode) if a search-enabled call shows no search."""
        if not (self._search_enabled and self._check_search):
            return
        if self._search_happened(response):
            return
        if self.config.search_required:
            raise SearchNotPerformedError(model)
        if model not in self._warned_no_search:
            self._warned_no_search.add(model)
            self.logger.warning(
                f"Search was requested for {model} but the response shows no sign "
                "that a search ran. The model may have chosen not to search, or your "
                "provider or gateway may not support web search for this model. "
                "Check its documentation. This warning is shown once per model."
            )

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

    def _completion(self, ai_model: str, prompt: Union[str, List[Message]]) -> ModelResponse:
        """Call litellm, sending the search option if search is on.

        litellm refuses `web_search_options` for some models even when the
        provider or gateway accepts it (for example newer GPT models behind a
        gateway). In that case the option is sent in `extra_body` instead and
        `_check_search_happened` decides whether it did anything.
        """
        kwargs: Dict[str, Any] = {
            "model": self._litellm_model(ai_model),
            "messages": self._to_messages(prompt),
            **self._provider_kwargs(),
        }
        search = self._tool_kwargs()
        try:
            return cast(ModelResponse, litellm.completion(**kwargs, **search))
        except UnsupportedParamsError:
            if not search:
                raise
            extra_body = {**kwargs.get("extra_body", {}), **search}
            return cast(
                ModelResponse,
                litellm.completion(**{**kwargs, "extra_body": extra_body}),
            )

    def _prompt(self, prompt: Union[str, List[Message]], ai_model: str) -> str:
        """Send a prompt through litellm and return the text of the response.

        Raises:
            ValueError: If the response does not contain any content.
        """
        response = self._completion(ai_model, prompt)
        self._check_search_happened(response, ai_model)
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
        """Generate a structured response using the provider's native structured output.

        The Pydantic model is sent to litellm as `response_format`, and the reply is
        validated against it. If validation fails, the error is sent back to the model
        and it is asked again, up to `STRUCTURED_OUTPUT_ATTEMPTS` times in total.

        Raises:
            StructuredOutputError: If no attempt returned valid output.
        """
        model = self._litellm_model(model_used)
        messages: List[ChatCompletionMessageParam] = self._to_messages(prompt)
        last_error = ""
        for attempt in range(1, STRUCTURED_OUTPUT_ATTEMPTS + 1):
            response = cast(
                ModelResponse,
                litellm.completion(
                    model=model,
                    messages=messages,
                    response_format=response_model,
                    **self._provider_kwargs(),
                ),
            )
            content = cast(Any, response.choices[0]).message.content
            try:
                if not content:
                    raise ValueError("The model returned no content.")
                return response_model.model_validate_json(content)
            except ValueError as e:  # pydantic's ValidationError is a ValueError
                last_error = str(e).replace("\n", " ")[:MAX_ERROR_CHARS]
                self.logger.warning(
                    f"Structured output attempt {attempt}/{STRUCTURED_OUTPUT_ATTEMPTS} "
                    f"from {model} was invalid: {last_error}"
                )
                if content:
                    messages = messages + [{"role": "assistant", "content": content}]
                messages = messages + [
                    {
                        "role": "user",
                        "content": (
                            "Your previous response did not match the required schema: "
                            f"{last_error}\nReply again with JSON that matches the schema."
                        ),
                    }
                ]
        raise StructuredOutputError(model, STRUCTURED_OUTPUT_ATTEMPTS, last_error)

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
    def enum_name(self) -> str:
        return self._name
