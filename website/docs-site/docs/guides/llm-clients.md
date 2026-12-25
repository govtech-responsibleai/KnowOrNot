---
id: llm-clients
title: LLM clients
---

LLMs are used throughout the pipeline: generating questions, running the experiments and evaluating responses. This guide shows how to register the clients the rest of the pipeline uses.

## Registering a client

LLMs are used throughout the pipeline (for generating questions, running the experiments, and evaluating responses). You need to register at least one LLM client with the `KnowOrNot` instance. The library supports clients for various providers, configured using environment variables.

Use `add_litellm` to register a client for any provider [litellm](https://github.com/BerriAI/litellm) supports, or for your own OpenAI-compatible gateway. You choose the models. `model` is the default for every step, and you can pick a different one for a specific step later.

```python
    # Any litellm model string, e.g. "anthropic/claude-sonnet-4-5" or "ollama/llama3".
    # api_key is optional for providers that don't need one (e.g. a local Ollama server).
    kon.add_litellm(
        model="anthropic/claude-sonnet-4-5",
        api_key="...",
        default_embedding_model="...",  # only needed if you use embeddings
    )
```

To use your own OpenAI-compatible gateway, point `api_base` at it and prefix the model with `openai/`:

```python
    kon.add_litellm(
        model="openai/<model-name-on-your-gateway>",
        api_base="https://your-gateway.example.com/v1",
        api_key="...",
        default_embedding_model="openai/<embedding-model>",
    )
```

Any argument you leave out is read from the environment (or `.env`, once `load_dotenv()` has run): `LITELLM_DEFAULT_MODEL`, `LITELLM_API_KEY`, `LITELLM_API_BASE`, `LITELLM_API_VERSION` and `LITELLM_DEFAULT_EMBEDDING_MODEL`, so `kon.add_litellm()` alone also works. See `.env.example`. These variables apply to every `add_litellm()` call that doesn't pass that argument, so leave `LITELLM_API_BASE` unset when you call a provider directly.

**Deprecated provider-specific methods.** `add_openai()`, `add_azure()`, `add_gemini()` and `add_openrouter()` still work but will be removed in a future major version. Prefer `add_litellm`. Their environment variables are listed in [Environment variables](../reference/environment-variables.md).

**Web search.** Pass `search=True` to `add_litellm` to turn on the provider's native web search for plain prompts:

```python
    kon.add_litellm(model="gemini/gemini-2.5-flash", api_key="...", search=True)
```

Whether a search happens depends on litellm, the provider and, if you use one, your gateway. Not every model supports it, so check your provider's documentation (for Platform.AI, the [supported models and endpoints](https://platform.ai.gov.sg/models#models-api-reference--supported-models-and-endpoints) section). After each call the response is checked for evidence that a search ran. If there is none, a warning is logged once per model saying the answer may not be search-augmented. Native search lets the model decide whether to search, so a warning does not always mean something is wrong. Add `search_required=True` to raise `SearchNotPerformedError` instead of warning. Search applies to plain prompts only, not to structured-output calls.

**Several clients: a target and a judge.** Give each `add_litellm` client a `name`. Without one, the client is registered as `"LITELLM"`, and a second unnamed call replaces the first. Settings such as `search` belong to a single client, so a judge that must search and a target that must not need separate clients:

```python
    kon.add_litellm(name="target", model="openai/gpt-4o", api_key="...")
    kon.add_litellm(
        name="judge",
        model="gemini/gemini-2.5-flash",
        api_key="...",
        search=True,
        make_default=False,
    )

    # The model under test:
    experiment_input = kon.create_experiment_input(
        ...,
        alternative_llm_client=kon.get_client("target"),
    )

    # The judge, chosen by name when you define the evaluation:
    spec = kon.create_evaluation_spec(
        ...,
        recommended_llm_client_enum="judge",
    )
```

The name is saved in experiment and evaluation files and used to find the client again when they run, so renaming or removing a client between runs changes which client an old file uses. If a file names a client that isn't registered, you get an error saying which name to register. Files saved before this feature hold `"OPENAI"`, `"GEMINI"`, `"AZURE_OPENAI"`, `"OPENROUTER"` or `"LITELLM"`, which are still valid names and keep working. The model that ran is saved separately.

The embedding model you configure is used for every provider. If you cached embeddings made with a different model, regenerate them.

The first client added becomes the default, used for operations unless a specific client is explicitly requested.
