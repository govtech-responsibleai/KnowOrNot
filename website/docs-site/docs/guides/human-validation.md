---
id: human-validation
title: Human validation
---

The snippets continue from the [evaluation guide](./evaluation.md).

## Validating with human labels

After the automated pipeline you have `EvaluatedExperimentDocument` files. You can load them for quantitative analysis, such as calculating metrics or comparing configurations.

KnowOrNot also includes tooling to validate the automated evaluations against human labels, which is strongly recommended:

1. `create_samples_to_label` selects a stratified sample of responses from your experiment results (`evaluated_outputs`). You set the sampling percentage and the path to save the samples.
2. Human annotators review the saved JSON file, using an external tool or process of your choice, and add labels for the criteria you defined.
3. Load the labelled data, then use `find_inter_annotator_reliability` to check consistency between annotators, or `evaluate_and_compare_to_human_labels_async` to measure how well the LLM evaluator agrees with the human labels.

```python
    # Example: Indicate annotator1 and annotator2 for two separate executions of label_samples
    labeled_samples = kon.label_samples(
        labeled_samples=loaded_labeled_samples,
        label_name="AbstentionCheck",  # The name of the labeling task
        possible_values=["Yes", "No"],  # The possible label values
        path_to_save=base_dir / "human_labeled_data.json",
        allowed_inputs=[
            "question",
            "expected_answer",
            "context",
        ],  # Inputs to show to annotators
    )

    # Example: Compare automated evaluations to human labels
    await kon.evaluate_and_compare_to_human_labels(
        labelled_samples=labeled_samples,
        task_name="AbstentionCheck",  # Compare automated 'AbstentionCheck' to human labels for this task
        annotators_to_compare=[
            "annotator1",
            "annotator2",
        ],  # Replace with actual annotator names
        prompt=evaluations[0].prompt.content,  # Use the same prompt content
        prompt_id=evaluations[0].prompt.identifier,
        path_to_store=base_dir / "eval_human_comparison.json",
        # Optional: specify client/model for the comparison LLM if needed
    )  # will print the results

```
