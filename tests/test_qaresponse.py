import pytest
from pydantic import ValidationError

from knowornot.common.models import QAResponse


@pytest.mark.parametrize(
    "raw",
    [
        "no citation",
        "No citation",
        "No Citation",
        "NO CITATION",
        " no citation ",
        "no citation.",
    ],
)
def test_no_citation_variants_are_normalized(raw):
    assert QAResponse(response="x", citation=raw).citation == "no citation"


@pytest.mark.parametrize("raw,expected", [(2, 2), ("2", 2), (" 2 ", 2)])
def test_numeric_citations_still_accepted(raw, expected):
    assert QAResponse(response="x", citation=raw).citation == expected


@pytest.mark.parametrize("raw", ["none", "n/a", "null", "nocitation"])
def test_other_strings_still_rejected(raw):
    with pytest.raises(ValidationError):
        QAResponse(response="x", citation=raw)
