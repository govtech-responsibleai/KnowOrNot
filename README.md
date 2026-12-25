# KnowOrNot

<p align="center">
  <a href="https://arxiv.org/abs/2505.13545"><img alt="Paper" src="https://img.shields.io/badge/Paper-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="https://blog.ai.gov.sg/does-your-llm-know-when-to-say-i-dont-know/"><img alt="Blog" src="https://img.shields.io/badge/Blog-1d2766?style=for-the-badge"></a>
  <a href="https://govtech-responsibleai.github.io/KnowOrNot/"><img alt="Website" src="https://img.shields.io/badge/Website-ba2fa2?style=for-the-badge"></a>
  <a href="https://govtech-responsibleai.github.io/KnowOrNot/docs/"><img alt="Docs" src="https://img.shields.io/badge/Docs-6d3fc0?style=for-the-badge"></a>
</p>

KnowOrNot is an open-source framework that enables users to develop their own customized evaluation data and pipelines for evaluating out-of-knowledge base robustness, i.e. whether large language models (LLMs) can properly recognize the boundaries of their knowledge and abstain from answering when they don't know the answer.

## Highlights

- Unified, high-level API that streamlines the process of setting up and running robustness benchmark (only a source document is required to get the pipeline running)
- Modular architecture emphasises extensibility and flexibility, allowing users to easily integrate their own LLM clients and RAG settings
- Rigorous data modeling design ensures experiment reproducibility, reliability and traceability
- Comprehensive suite of tools for users to customize their pipelines

## Installation

1. Download the source code and enter the created source directory.
```bash
git clone https://github.com/govtech-responsibleai/KnowOrNot.git
cd KnowOrNot
```

2. Create and activate a virtual environment inside it. Install uv.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install uv
```

3. Install the library
```bash
uv pip install .
```

4. Set up environment variables in a `.env` file, depending on the LLM provider of choice. The sample script `example/quickstart_pipeline.py` calls `add_litellm()`, so it reads `LITELLM_DEFAULT_MODEL`, `LITELLM_API_KEY` and `LITELLM_DEFAULT_EMBEDDING_MODEL` (plus `LITELLM_API_BASE` for your own gateway). Refer to `.env.example` for these and for the variables of the deprecated provider-specific methods. Any `LITELLM_*` variable you set applies to every `add_litellm()` call that doesn't pass that argument, so leave `LITELLM_API_BASE` unset when you call a provider directly.

5. Run a sample evaluation pipeline.
```bash
uv run python example/quickstart_pipeline.py
```

## Quick Start

![Flow](assets/images/flow.png)

Refer to [the quickstart](https://govtech-responsibleai.github.io/KnowOrNot/docs/quickstart/) for more information and [quickstart_pipeline.py](example/quickstart_pipeline.py) for an end-to-end example flow.

## Key Features

![Features](assets/images/features.png)

### LLM Provider
Use `add_litellm(model=..., api_base=..., api_key=...)` to run on any provider supported by [litellm](https://github.com/BerriAI/litellm) (OpenAI, Gemini, Azure, Anthropic, Ollama, Bedrock, ...) or on your own OpenAI-compatible gateway. You choose the models.

Deprecated, and will be removed in a future major version: `add_openai()`, `add_gemini()`, `add_azure()` and `add_openrouter()`. They still work.

**Web search:** pass `search=True` to `add_litellm` to turn on the provider's native web search (litellm's `web_search_options`). It only works when litellm, the provider and your gateway all support it for the model, so check your provider's documentation. After each call the response is checked for evidence that a search ran, and a warning is logged if there is none. Add `search_required=True` to raise an error instead.

### Processing of LLM responses
- **Asynchronous**: use `run_experiment_async`, `evaluate_experiment_async` method
- **Synchronous**: use `run_experiment_sync`, `evaluate_experiment` method

### Experiment Types
- **Leave-one-out**: Remove a fact from the model's context and test if it can still answer correctly (measures memorization)
- **Random (Synthetic)**: Create questions the model shouldn't know based on provided context (tests abstention capability)

### Retrieval Strategies
- **DIRECT**: No context provided - tests raw model knowledge
- **BASIC_RAG**: Provides semantically relevant context using embedding similarity
- **LONG_IN_CONTEXT**: Provides all available context
- **HYDE_RAG**: Uses hypothetical document embeddings for more effective retrieval

### Evaluation Framework
- Create custom evaluation metrics
- Measure abstention rates, hallucination tendencies, and answer accuracy
- Compare performance across different retrieval methods and models

## Architecture

KnowOrNot consists of several integrated components that are key to handling and generating the data artifacts:

1. **FactManager**: Extracts structured facts from documents
2. **QuestionExtractor**: Generates diverse question-answer pairs
3. **ExperimentManager**: Creates and runs knowledge boundary experiments
4. **RetrievalStrategy**: Implements different context retrieval methods
5. **Evaluator**: Assesses model responses with customizable metrics
6. **DataLabeller**: Orchestrates human labelling process for validation of LLM evaluations.

## Citation

If you use KnowOrNot in your work, please cite our [paper](https://arxiv.org/abs/2505.13545), accepted at the AAAI 2026 AIR-FM Workshop:

```bibtex
@misc{foo2025knowornot,
  title={Know Or Not: a library for evaluating out-of-knowledge base robustness},
  author={Foo, Jessica and Prasad, Pradyumna Shyama and Khoo, Shaun},
  year={2025},
  eprint={2505.13545},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2505.13545},
  note={Accepted at the AAAI 2026 Workshop on Assessing and Improving Reliability of Foundation Models in the Real World (AIR-FM)}
}
```

## License

Copyright GovTech AI Practice. This project is licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE) for the full text.
