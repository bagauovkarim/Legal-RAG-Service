from unittest.mock import Mock

import numpy as np
import pytest

from legal_rag_service.search.tools import make_search_tool
from legal_rag_service.search.vector_store import build_point, create_collection_if_missing


@pytest.mark.parametrize("limit", [1, 2])
def test_search_tool_ranks_by_cosine_and_returns_source_metadata(qdrant, limit):
    create_collection_if_missing(qdrant, "laws", vector_size=2)
    qdrant.upsert(
        "laws",
        points=[
            build_point(
                {
                    "source_id": "law",
                    "chunk_index": 3,
                    "title": "Закон",
                    "url": "https://example.test/law",
                    "text": "Правило о возврате товара.",
                    "article_heading": "Статья 18. Права потребителя",
                },
                [0.2, 0.0],
            ),
            build_point(
                {
                    "source_id": "guide",
                    "chunk_index": 0,
                    "title": "Памятка",
                    "url": "https://example.test/guide",
                    "text": "Советы по покупке.",
                },
                [40.0, 60.0],
            ),
        ],
        wait=True,
    )
    model = Mock()
    model.encode.return_value = np.array([1.0, 0.0])
    search = make_search_tool(model, qdrant, "laws", limit)

    documents = search.invoke({"question": "Как вернуть товар?"})["documents"]

    assert [doc["source_id"] for doc in documents] == ["law", "guide"][:limit]
    assert documents[0] == {
        "source_id": "law",
        "chunk_index": 3,
        "title": "Закон",
        "url": "https://example.test/law",
        "text": "Правило о возврате товара.",
        "article_heading": "Статья 18. Права потребителя",
        "score": pytest.approx(1.0),
    }
    if limit == 2:
        assert documents[1]["score"] < documents[0]["score"]
        assert documents[1]["article_heading"] is None
    model.encode.assert_called_once_with("query: Как вернуть товар?", normalize_embeddings=True)
