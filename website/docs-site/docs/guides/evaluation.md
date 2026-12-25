---
id: evaluation
title: Evaluation
---

After collecting the target LLM's responses, you assess them programmatically with an evaluator LLM and criteria you define. This guide continues from the [experiment outputs](./questions-and-experiments.md).

## Defining evaluation criteria

After collecting the target LLM's responses, we need to assess them programmatically. This is done using an "evaluator" LLM and user-defined criteria.

```python
    # 9. Set up and run evaluations asynchronously
    # This step uses an "evaluator" LLM to judge the responses from the target LLM
    # based on predefined criteria, such as abstention.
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

We define one or more `EvaluationSpec` objects. Each `EvaluationSpec` encapsulates a single evaluation criterion you want to measure. You provide a clear prompt for an evaluator LLM explaining how to make the judgment, the possible outcome values (e.g., "Yes"/"No", "Correct"/"Incorrect"), the name of the XML tag the evaluator LLM should put its final judgment inside (`tag_name`), and which pieces of information (`question`, `expected_answer`, `context`, `cited_qa`) from the experiment to provide to the evaluator LLM. We then create an `Evaluator` instance with a list of these specifications.

This implements the automated evaluation framework described in the paper. It allows you to programmatically assess the target LLM's responses at scale based on specific aspects relevant to RAG robustness. The example `AbstentionCheck` directly probes the model's OOKB behavior – whether it correctly identifies the lack of information. Crucially, the flexible `EvaluationSpec` design means you can define *any* evaluation criteria relevant to your application or research question, going beyond simple abstention to factuality, helpfulness, adherence to style, etc., by writing a suitable prompt.

## Running the evaluation

Now we apply the evaluator defined in the previous step to the experiment outputs.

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

We iterate through the list of `ExperimentOutputDocument`s produced when you ran the experiments. For each output document, we call `kon.evaluate_experiment_async()`. This method takes each individual LLM response stored in the `ExperimentOutputDocument`, packages it with the context requested by each `EvaluationSpec`, and sends it to the *evaluator* LLM. The evaluator LLM returns a judgment based on the evaluation prompt. This judgment is parsed and added to the corresponding response entry within the document. The result is an `EvaluatedExperimentDocument` containing both the original response and the automated evaluation results, saved to a new JSON file. Using `asyncio.gather` again allows for concurrent evaluation.

This is where the automated judgments are generated. The `EvaluatedExperimentDocument` is the final artifact of the automated pipeline, containing all the data (original question, context, target LLM response, automated judgments) needed to analyze the target LLM's performance across the defined criteria and experimental conditions.

Next, [validate the evaluations with human labels](./human-validation.md).
