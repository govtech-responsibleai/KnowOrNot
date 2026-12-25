---
id: installation
title: Installation
---

KnowOrNot is installed from source.

## Requirements

Python 3.10 or later.

## Install from source

1. Clone the repository.

   ```bash
   git clone https://github.com/govtech-responsibleai/KnowOrNot.git
   cd KnowOrNot
   ```

2. Create a virtual environment and install the library.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install uv
   uv pip install .
   ```

3. Check that it worked.

   ```bash
   python -c "from knowornot import KnowOrNot; print('ok')"
   ```

## Next

Set your model and API key in a `.env` file (see [Environment variables](./reference/environment-variables.md)), then run the [quickstart](./quickstart.md).
