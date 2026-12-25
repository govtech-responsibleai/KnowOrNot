---
id: quickstart
title: Quickstart
---

This page gets the sample pipeline running end to end. It takes two small text files as a knowledge base, generates questions from them, runs experiments against an LLM, evaluates the responses and compares the judge with human labels.

## Run the sample

1. [Install KnowOrNot](./installation.md).
2. Create a `.env` file with a model, an API key and an embedding model. For `add_litellm()` these are `LITELLM_DEFAULT_MODEL`, `LITELLM_API_KEY` and `LITELLM_DEFAULT_EMBEDDING_MODEL`, plus `LITELLM_API_BASE` if you use your own gateway. See [Environment variables](./reference/environment-variables.md).
3. Run the script:

   ```bash
   uv run python example/quickstart_pipeline.py
   ```

Results are written to `kon_outputs/`: the generated questions, the experiment inputs and outputs, and the evaluated documents.

## What the script does

The script is in [`example/quickstart_pipeline.py`](https://github.com/govtech-responsibleai/KnowOrNot/blob/main/example/quickstart_pipeline.py). Everything goes through the `KnowOrNot` class:

```python
from dotenv import load_dotenv
from knowornot import KnowOrNot

load_dotenv()          # load API keys and model names from .env
kon = KnowOrNot()
kon.add_litellm()      # register an LLM client from the environment
```

It then runs these stages, each of which has its own guide:

| Stage | What happens | Guide |
|---|---|---|
| Register a client | Choose the models used for every step | [LLM clients](./guides/llm-clients.md) |
| Generate questions | Extract facts and build diverse question-answer pairs | [Questions and experiments](./guides/questions-and-experiments.md) |
| Run experiments | Vary prompts and retrieval strategies, with the relevant fact removed | [Questions and experiments](./guides/questions-and-experiments.md) |
| Evaluate | Judge each response, for example whether the model abstained | [Evaluation](./guides/evaluation.md) |
| Validate | Compare the LLM judge with human labels | [Human validation](./guides/human-validation.md) |

## Next steps

Replace the sample files with your own documents, then read the guides to change the models, prompts, retrieval strategies and evaluation criteria.
