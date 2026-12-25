---
id: environment-variables
title: Environment variables
---

Any argument you leave out of a client method is read from the environment, or from `.env` once `load_dotenv()` has run. See `.env.example` in the repository for a template.

## `add_litellm()`

| Variable | Used for |
|---|---|
| `LITELLM_DEFAULT_MODEL` | The default model for every step |
| `LITELLM_API_KEY` | API key. Optional for providers that need none, such as a local Ollama server |
| `LITELLM_API_BASE` | Base URL of your own OpenAI-compatible gateway |
| `LITELLM_API_VERSION` | API version, for providers that need one |
| `LITELLM_DEFAULT_EMBEDDING_MODEL` | The embedding model. Only needed if you use embeddings |

These variables apply to every `add_litellm()` call that doesn't pass that argument, so leave `LITELLM_API_BASE` unset when you call a provider directly.

## Deprecated provider-specific methods

These still work but will be removed in a future major version. Prefer `add_litellm`.

| Method | Environment variables |
|---|---|
| `add_openai()` | `OPENAI_API_KEY`, `OPENAI_DEFAULT_MODEL`, `OPENAI_DEFAULT_EMBEDDING_MODEL` |
| `add_azure()` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_DEFAULT_MODEL`, `AZURE_OPENAI_DEFAULT_EMBEDDING_MODEL` |
| `add_gemini()` | `GEMINI_API_KEY`, `GEMINI_DEFAULT_MODEL`, `GEMINI_DEFAULT_EMBEDDING_MODEL` |
| `add_openrouter()` | `OPENROUTER_API_KEY`, `OPENROUTER_DEFAULT_MODEL` |
