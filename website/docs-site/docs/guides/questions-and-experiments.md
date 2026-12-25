---
id: questions-and-experiments
title: Questions and experiments
---

This guide takes you from a set of source documents to experiment outputs: prepare the data, generate diverse questions, define the experiments and run them against your target LLM. You need a [registered LLM client](./llm-clients.md) first.

The snippets are fragments of [`example/quickstart_pipeline.py`](https://github.com/govtech-responsibleai/KnowOrNot/blob/main/example/quickstart_pipeline.py). They sit inside an async function, so they are indented and use variables defined earlier in the script, such as `kon`.

## Preparing source data

The starting point is a set of text documents that represent your knowledge base.

```python
    # Example usage:
    # Replace with your actual text files.
    # Example files space_1.txt and space_2.txt can be found in the 'example/' directory
    # of the KnowOrNot GitHub repository: https://github.com/govtech-responsibleai/KnowOrNot
    my_text_files = [
        Path("example/space_1.txt"),
        Path("example/space_2.txt"),
        # Add more paths as needed
    ]

    # Ensure example files exist for the quickstart
    for f_path in my_text_files:
        if not f_path.exists():
            logger.error(f"Error: Example file not found at {f_path}. Please clone the repository.")
            return # Exit if files are missing

    # Create a unique identifier for this knowledge base
    kb_identifier = "quickstart_knowledge_base"
    logger.info(f"Using Knowledge Base Identifier: {kb_identifier}")

    # Set up paths for outputs
    base_dir = Path("kon_outputs")
    base_dir.mkdir(exist_ok=True, parents=True)
    questions_path = base_dir / f"{kb_identifier}_questions.json" # Include KB ID in filename
```

`my_text_files` is a list of `Path` objects pointing to your source `.txt` files. These files are the knowledge base that the test questions are derived from. The snippet also sets a unique identifier for the knowledge base and an output directory, so results stay organised.

## Generating diverse questions

Turn the raw text into structured, verifiable question-answer pairs.

```python
    # Create questions from the text files.
    # This involves LLM-assisted fact extraction and Q&A generation,
    # followed by diversity filtering.
    logger.info(f"Creating questions from source documents: {text_files}")
    context_prompt = "Answer questions based solely on the provided information." # A prompt used during Q&A generation
    question_doc = kon.create_questions(
        source_paths=text_files,
        knowledge_base_identifier=kb_identifier,
        context_prompt=context_prompt,
        path_to_save_questions=questions_path,
        filter_method="both",  # Apply both keyword and semantic diversity filtering
    )

    logger.info(f"Created {len(question_doc.questions)} diverse questions. Saved to {questions_path}")
```

`kon.create_questions()` processes the source files. It first uses an LLM (through the registered client) to break the text into atomic facts. For each fact it then generates a question and answer, so that the answer is *directly grounded* in that single fact. Finally it applies diversity filters (`filter_method="both"`), so the question-answer pairs are informationally distinct from one another. The result is a `QuestionDocument` of curated pairs, saved to the path you give.

## Designing the out-of-knowledge base experiments

With the questions ready, define the experiments to run.

```python
    # Set up experiment directories
    experiment_dir = base_dir / "experiments"
    experiment_dir.mkdir(exist_ok=True, parents=True)

    # Create all experiment variations.
    # This defines the experiment configurations (prompt, retrieval strategy, target LLM model)
    # for each generated question. The "removal" type implements the
    # leave-one-out setup.
    logger.info("Creating all experiment configurations (varying prompts, retrieval types)...")
    experiment_inputs = kon.create_all_inputs_for_experiment(
        question_document=question_doc,
        experiment_type="removal",  # Specifies the OOKB "removal" setup
        base_path=experiment_dir, # Directory for saving input/output files
        # Optional: specify alternative client/model for the target LLM if not using the default
        # alternative_llm_client=kon.get_client(SyncLLMClientEnum.AZURE_OPENAI),
        # ai_model_to_use="gpt-4o-mini",
    )

    logger.info(f"Created {len(experiment_inputs)} experiment configurations. Input specs saved.")
```

`kon.create_all_inputs_for_experiment()` generates one `ExperimentInputDocument` for each combination of system prompt (basic, conservative, opinion-based) and retrieval strategy (`DIRECT`, `BASIC_RAG`, `LONG_IN_CONTEXT`, `HYDE_RAG`). Each document specifies how to run the experiment for all the questions in `question_document`. With `experiment_type="removal"`, each question's context is configured so that its original source fact is removed. The input documents are also saved as JSON files in `experiment_dir`.

## Running the experiments

Run the experiments by sending the configured prompts and context to the target LLM.

```python
    # Run experiments asynchronously
    # This executes each configured experiment, sending questions to the target LLM
    # with the specified context (or lack thereof) and prompt.
    experiment_outputs = []
    logger.info("Running experiments asynchronously...")
    # Using asyncio.gather to run all experiments concurrently
    experiment_outputs = await asyncio.gather(*[
        kon.run_experiment_async(experiment_input)
        for experiment_input in experiment_inputs
    ])
    logger.info("All experiments completed.")
```

`kon.run_experiment_async()` runs one `ExperimentInputDocument`. For each question in the `QuestionDocument`, it prompts the *target* LLM (the one you're evaluating) with the system prompt and context from that experiment's configuration. `asyncio.gather` runs all the experiments concurrently, which is much faster than running them one by one when there are many questions and configurations. Each run returns an `ExperimentOutputDocument`, which records the exact prompts sent, the context provided and the responses received.

Next, [evaluate the responses](./evaluation.md).
