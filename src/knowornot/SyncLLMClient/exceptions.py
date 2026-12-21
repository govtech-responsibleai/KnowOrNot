from typing import Optional


class InitialCallFailedException(Exception):
    def __init__(self, model_name: str, error_message: Optional[str] = None):
        super().__init__(
            f"Unable to use model {model_name} with error: {error_message if error_message else 'No error message provided'}"
        )


class SearchNotPerformedError(Exception):
    """Raised in strict mode when a search-enabled call shows no sign of a search."""

    def __init__(self, model_name: str):
        super().__init__(
            f"Search was requested for model {model_name} but the response shows no "
            "sign that a search ran. Check that your provider or gateway supports web "
            "search for this model."
        )
