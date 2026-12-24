---
id: installation
title: Installation
sidebar_position: 2
---

1. Download the source code and enter the created source directory.

   ```bash
   git clone git@github.com:govtech-responsibleai/KnowOrNot.git
   cd KnowOrNot
   ```

2. Create and activate a virtual environment, then install uv.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install uv
   ```

3. Install the library.

   ```bash
   uv pip install .
   ```

4. Set up environment variables in a `.env` file. The sample script `example/quickstart_pipeline.py` calls `add_litellm()`, so it reads `LITELLM_DEFAULT_MODEL`, `LITELLM_API_KEY` and `LITELLM_DEFAULT_EMBEDDING_MODEL`, plus `LITELLM_API_BASE` if you use your own gateway. Refer to `.env.example` for these and for the variables of the deprecated provider-specific methods.

   Any `LITELLM_*` variable you set applies to every `add_litellm()` call that does not pass that argument, so leave `LITELLM_API_BASE` unset when you call a provider directly.

5. Run a sample evaluation pipeline.

   ```bash
   uv run python example/quickstart_pipeline.py
   ```

Continue with the [quickstart](./quickstart.md) for a step-by-step walkthrough.
