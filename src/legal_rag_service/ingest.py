from qdrant_client import QdrantClient
from .core.settings import Settings
from .documents.corpus import load_corpus
from .documents.chunking import make_document_chunks
from .search.embeddings import load_embedding_model, embed_passage
from .search.vector_store import build_point, create_collection_if_missing
import logging

logger = logging.getLogger(__name__)

def main():

    logging.basicConfig(level=logging.INFO)

    settings = Settings()
    model = load_embedding_model(settings.embedding_model_name)
    client = QdrantClient(url=settings.qdrant_url)

    create_collection_if_missing(client, settings.qdrant_collection, model.get_embedding_dimension())

    documents = load_corpus(settings.raw_data_dir)
    logger.info(f"Прочитано {len(documents)} документов")
    points = []

    for document in documents:
        chunks = make_document_chunks(document, model.tokenizer, settings.chunk_max_tokens)

        for chunk in chunks:
            
            embedding_text = ""
            
            if chunk["article_heading"]:
                embedding_text = "\n".join([chunk["title"], chunk["article_heading"], chunk["text"]])
            else:
                embedding_text = "\n".join([chunk["title"], chunk["text"]])
            vector = embed_passage(embedding_text, model)
            point = build_point(chunk, vector)
            points.append(point)

    for start in range(0, len(points), settings.qdrant_batch_size):
        batch = points[start:start + settings.qdrant_batch_size]
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=batch, wait=True)

    logger.info(f"Было загружено {len(points)} точек")

if __name__ == "__main__":
    main()