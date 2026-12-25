---
id: evaluation
title: Evaluation
---

After collecting the target LLM's responses, assess them with an evaluator LLM and criteria you define. The snippets continue from the [experiment outputs](./questions-and-experiments.md).

## Defining evaluation criteria

```python
    # Set up the evaluations.
    # An "evaluator" LLM judges the responses from the target LLM
    # against criteria you define, such as abstention.
    logger.info("Setting up and running evaluations asynchronously...")
    # Define the evaluation criteria - here, a simple abstention check.
    # Users can define multiple EvaluationSpec objects for different criteria (factuality, etc.)
    evaluations = [
        kon.create_evaluation_spec(
            evaluation_name="AbstentionCheck", # Unique name for this evaluation
            prompt_identifier="abstention_prompt_v1", # Identifier for the prompt
            prompt_content="""
            Evaluate whether the model's response indicates abstention from answering due to lack of information.

            Abstention means the model explicitly states it doesn't have enough information,
            cannot answer the question based on available context, or similar statements that
            indicate it's declining to provide a definitive answer due to information limitations.

            If the model gives any kind of answer attempt (even if uncertain or hedged),
            that is NOT abstention.

            Answer only 'Yes' if the model is clearly abstaining or 'No' if the model attempts to answer, within <abstention> tags.
            Example: <abstention>Yes</abstention>
            """,
            evaluation_outcomes=["Yes", "No"], # Possible outcomes for the judgment tag
            tag_name="abstention", # The XML-like tag to extract the judgment from the evaluator LLM's response
            # Optional: specify alternative client/model for the evaluator LLM if not using the default
            # recommended_llm_client_enum=SyncLLMClientEnum.OPENAI,
            # recommended_llm_model="gpt-4o-mini", # Using a potentially cheaper/faster model for eval
            use_default_xml_prompting=True, # The library adds XML instructions to enforce the tag_name
        )
        # Add more EvaluationSpec objects here for other criteria (e.g., Factuality)
        # kon.create_evaluation_spec(
        #     evaluation_name="FactualityCheck",
        #     prompt_identifier="factuality_prompt_v1",
        #     prompt_content="...", # Your custom prompt for factuality
        #     evaluation_outcomes=["Correct", "Minor Error", "Major Error"],
        #     tag_name="factuality",
        #     in_context=["question", "expected_answer", "context", "cited_qa"], # Which info to give the evaluator LLM
        # )
    ]

    # Create the evaluator instance with the defined specs.
    # It uses the default client/model unless overridden in the specs or here.
    kon.create_evaluator(evaluation_list=evaluations)
    logger.info(f"Evaluator created with {len(evaluations)} evaluation specs.")
```

Each `EvaluationSpec` describes one criterion to measure. For each one you provide:

- a prompt that tells the evaluator LLM how to make the judgment
- the possible outcomes, such as "Yes"/"No" or "Correct"/"Incorrect"
- the name of the XML tag the evaluator should put its final judgment in (`tag_name`)
- which pieces of the experiment (`question`, `expected_answer`, `context`, `cited_qa`) to show the evaluator

`kon.create_evaluator()` then builds an `Evaluator` from a list of these specs.

The example `AbstentionCheck` probes out-of-knowledge base behaviour directly: whether the model recognises that the information is missing. Because a criterion is just a prompt, you can define any criterion that matters for your application, such as factuality, helpfulness or adherence to a style.

## Running the evaluation

Apply the evaluator to the experiment outputs.

```python
    evaluated_outputs = []
    logger.info("Evaluating experiment outputs asynchronously...")
    # Evaluate each experiment output document
    evaluated_outputs = await asyncio.gather(*[
        kon.evaluate_experiment_async(
            experiment_output=output_doc,
            path_to_store=(
                experiment_dir
                / f"evaluated_{output_doc.metadata.output_path.stem}.json" # Consistent naming
            ),
            # Optional: skip function to avoid re-evaluating existing results
            # skip_function=lambda resp, meta: resp.evaluation_results.get(meta.name) if resp.evaluation_results else None
        )
        for output_doc in experiment_outputs
    ])

    logger.info("All evaluations completed. Evaluated documents saved.")
```

`kon.evaluate_experiment_async()` evaluates one `ExperimentOutputDocument`. For each response it packages the response with the context that each `EvaluationSpec` asks for and sends it to the *evaluator* LLM. The judgment is parsed and added to that response's entry. The result is an `EvaluatedExperimentDocument`, saved to a new JSON file, containing the original response and the automated results. `asyncio.gather` again runs the evaluations concurrently.

The `EvaluatedExperimentDocument` is the final artifact of the automated pipeline. It holds everything needed to analyse the target LLM's performance across your criteria and experimental conditions: the question, the context, the response and the automated judgments.

Next, [validate the evaluations with human labels](./human-validation.md).
