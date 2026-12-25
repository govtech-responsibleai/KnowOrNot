---
id: overview
slug: /
title: Overview
---

KnowOrNot is an open-source framework for building your own evaluation data and pipelines to test **out-of-knowledge base (OOKB) robustness**: whether a large language model can recognise the boundary of its knowledge and abstain when it does not know the answer.

It is described in the paper [Know Or Not: a library for evaluating out-of-knowledge base robustness](https://arxiv.org/abs/2505.13545).

## Highlights

- A unified, high-level API. Only a source document is required to get the pipeline running.
- A modular architecture, so you can plug in your own LLM clients and RAG settings.
- Rigorous data modelling for reproducible, reliable and traceable experiments.
- A suite of tools for customising each stage of the pipeline.

## Components

| Component | What it does |
|---|---|
| `FactManager` | Extracts structured facts from documents |
| `QuestionExtractor` | Generates diverse question-answer pairs |
| `ExperimentManager` | Creates and runs knowledge boundary experiments |
| `RetrievalStrategy` | Implements the different context retrieval methods |
| `Evaluator` | Assesses model responses with customisable metrics |
| `DataLabeller` | Orchestrates human labelling to validate LLM evaluations |

## Experiment types

- **Leave-one-out**: remove a fact from the model's context and test whether it can still answer correctly. This measures memorisation.
- **Random (synthetic)**: create questions the model should not be able to answer from the provided context. This tests abstention.

## Retrieval strategies

- `DIRECT`: no context is provided, which tests raw model knowledge.
- `BASIC_RAG`: provides semantically relevant context using embedding similarity.
- `LONG_IN_CONTEXT`: provides all available context.
- `HYDE_RAG`: uses hypothetical document embeddings for more effective retrieval.

## Next steps

1. [Install KnowOrNot](./installation.md).
2. Run the sample pipeline in the [quickstart](./quickstart.md).
3. Use the guides to adapt it: [LLM clients](./guides/llm-clients.md), [questions and experiments](./guides/questions-and-experiments.md), [evaluation](./guides/evaluation.md) and [human validation](./guides/human-validation.md).
