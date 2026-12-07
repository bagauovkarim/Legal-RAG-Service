import pytest
from qdrant_client import QdrantClient


class WordTokenizer:
    """Count words as tokens in tests without loading an embedding model."""

    def encode(self, text):
        return text.split()


@pytest.fixture
def tokenizer():
    return WordTokenizer()


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    yield client
    client.close()
