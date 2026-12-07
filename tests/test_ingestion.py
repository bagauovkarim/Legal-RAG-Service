import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from docx import Document
from qdrant_client import models

from legal_rag_service import ingest


def test_ingestion_indexes_docx_and_html_and_can_be_repeated(
    tmp_path, monkeypatch, qdrant, tokenizer
):
    law_heading = "Статья 18. Права потребителя"
    law_body = "Отсутствие чека описано в этом пункте."
    guidance_body = "Памятка о возврате товара."

    docx = Document()
    docx.add_paragraph(law_heading)
    docx.add_paragraph(law_body)
    docx.save(tmp_path / "law.docx")

    (tmp_path / "guide.html").write_text(
        f"<div class='content-one'><div class='content'><p>{guidance_body}</p></div></div>",
        encoding="utf-8",
    )
    sources = [
        {"id": "law", "title": "Закон", "kind": "legal_act", "path": "law.docx"},
        {"id": "guide", "title": "Памятка", "kind": "agency_explanation", "path": "guide.html"},
    ]
    for source in sources:
        source["url"] = f"https://example.test/{source['id']}"
    (tmp_path / "sources.json").write_text(
        json.dumps({"documents": sources}, ensure_ascii=False), encoding="utf-8"
    )

    settings = SimpleNamespace(
        raw_data_dir=tmp_path,
        embedding_model_name="test-model",
        qdrant_url=":memory:",
        qdrant_collection="audit",
        qdrant_batch_size=1,
        chunk_max_tokens=100,
    )
    model = Mock(tokenizer=tokenizer)
    model.get_embedding_dimension.return_value = 2
    model.encode.return_value = np.array([1.0, 0.0])
    monkeypatch.setattr(ingest, "Settings", lambda: settings)
    monkeypatch.setattr(ingest, "QdrantClient", lambda **kwargs: qdrant)
    monkeypatch.setattr(ingest, "load_embedding_model", lambda name: model)

    ingest.main()

    collection = qdrant.get_collection("audit")
    assert collection.config.params.vectors.distance == models.Distance.COSINE
    assert collection.config.params.vectors.size == 2

    points, _ = qdrant.scroll("audit", with_payload=True, with_vectors=True)
    by_source = {point.payload["source_id"]: point for point in points}
    assert set(by_source) == {"law", "guide"}
    assert by_source["law"].payload["article_heading"] == law_heading
    assert law_body in by_source["law"].payload["text"]
    assert by_source["guide"].payload["text"] == guidance_body
    assert by_source["guide"].payload.get("article_heading") is None
    assert all(point.vector == [1.0, 0.0] for point in points)
    assert model.encode.call_count == 2
    assert all(call.args[0].startswith("passage: ") for call in model.encode.call_args_list)

    ingest.main()

    updated, _ = qdrant.scroll("audit")
    assert {point.id for point in updated} == {point.id for point in points}
    assert qdrant.count("audit", exact=True).count == 2
