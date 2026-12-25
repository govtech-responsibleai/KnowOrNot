---
id: questions-and-experiments
title: Questions and experiments
---

This guide takes you from a set of source documents to experiment outputs: you prepare the data, generate diverse questions, define the experiments and run them against your target LLM. You need a [registered LLM client](./llm-clients.md) first.

## Preparing source data

The starting point for creating our OOKB benchmark is a set of text documents that represent your knowledge base.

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

    # 3. Create a unique identifier for this knowledge base
    kb_identifier = "quickstart_knowledge_base"
    logger.info(f"Using Knowledge Base Identifier: {kb_identifier}")

    # 4. Set up paths for outputs
    base_dir = Path("kon_outputs")
    base_dir.mkdir(exist_ok=True, parents=True)
    questions_path = base_dir / f"{kb_identifier}_questions.json" # Include KB ID in filename
```

We define a list of `Path` objects pointing to your source `.txt` files. These files constitute the knowledge base from which test questions will be derived. We also set up a unique identifier for this KB and define output directories to keep results organized.

## Generating diverse questions

Next, we turn the raw text into structured, verifiable Question-Answer pairs.

```python
    # 5. Create questions from the text files
    # This step involves LLM-assisted fact extraction and Q&A generation,
    # followed by diversity filtering as described in the paper's methodology.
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

The `kon.create_questions()` method processes the source files. It first uses an LLM (via the registered client) to break down the text into atomic facts. Then, for each fact, it generates a corresponding question and answer, ensuring the answer is *directly grounded* in that single fact. Finally, it applies diversity filters (`filter_method="both"`) to ensure the generated QA pairs are informationally distinct from one another, as detailed in the paper. The output is a `QuestionDocument` object containing the curated QA pairs, saved to the specified path.

## Designing the out-of-knowledge base experiments

With the diverse questions ready, we define the specific experiment configurations we want to run.

```python
    # 6. Set up experiment directories
    experiment_dir = base_dir / "experiments"
    experiment_dir.mkdir(exist_ok=True, parents=True)

    # 7. Create all experiment variations
    # This step defines the specific experiment configurations (Prompt, Retrieval Strategy, Target LLM Model)
    # for each question generated in the previous section. The "removal" type implements the core OOKB
    # leave-one-out setup described in the paper.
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

 We create a directory to store experiment files and then use `kon.create_all_inputs_for_experiment()` to generate multiple `ExperimentInputDocument` objects. Each document specifies how an experiment should be run for all the questions in the `question_document` under a specific combination of system prompt (basic, conservative, opinion-based) and retrieval strategy (`DIRECT`, `BASIC_RAG`, `LONG_IN_CONTEXT`, `HYDE_RAG`). By setting `experiment_type="removal"`, we are specifically instructing the library to configure the context for each question such that its original source fact is removed. These input documents are also saved as JSON files.

## Running the experiments

Now, we execute the experiments by sending the configured prompts and context to the target LLM.

```python
    # 8. Run experiments asynchronously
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

We iterate through the list of `ExperimentInputDocument`s created in the previous step. For each input document, `kon.run_experiment_async()` is called. This method prompts the *target* LLM (the one you're evaluating) with each question from the `QuestionDocument`, using the system prompt and context determined by the specific experiment configuration. Using `asyncio.gather` allows these calls to the LLM API to happen concurrently, which is significantly faster than running them one by one, especially over many questions and configurations. The result of each experiment run is an `ExperimentOutputDocument`, which saves the exact prompts sent to the LLM, the context provided, and the exact responses received.

Next, [evaluate the responses](./evaluation.md).
