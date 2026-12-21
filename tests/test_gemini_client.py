import logging
from unittest.mock import MagicMock, patch

import pytest

from src.knowornot.config import GeminiConfig
from src.knowornot.SyncLLMClient.gemini_client import SyncGeminiClient


def _make_client(mock_genai):
    config = GeminiConfig(
        api_key="key",
        default_model="gemini-2.5-flash",
        default_embedding_model="gemini-embedding-001",
        logger=logging.getLogger("test"),
    )
    with patch.object(SyncGeminiClient, "prompt", return_value="Hello"), patch(
        "src.knowornot.SyncLLMClient.gemini_client.instructor"
    ):
        return SyncGeminiClient(config)


@patch("src.knowornot.SyncLLMClient.gemini_client.genai.Client")
def test_get_embedding_returns_float_lists(mock_client_cls):
    client = _make_client(mock_client_cls)
    response = MagicMock()
    response.embeddings = [MagicMock(values=[0.1, 0.2, 0.3])]
    mock_genai_client = MagicMock()
    mock_genai_client.models.embed_content.return_value = response
    client.client = mock_genai_client

    result = client.get_embedding(["a", "b"])

    assert result == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]


@patch("src.knowornot.SyncLLMClient.gemini_client.genai.Client")
def test_get_embedding_raises_when_empty(mock_client_cls):
    client = _make_client(mock_client_cls)
    response = MagicMock()
    response.embeddings = None
    mock_genai_client = MagicMock()
    mock_genai_client.models.embed_content.return_value = response
    client.client = mock_genai_client

    with pytest.raises(ValueError):
        client.get_embedding(["a"])
