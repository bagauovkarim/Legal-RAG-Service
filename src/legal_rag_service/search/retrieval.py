from .embeddings import embed_query
from .vector_store import search_similar

def retrieve_documents(question, model, client, collection_name, limit):

    query_vector = embed_query(question, model)

    hits = search_similar(client, collection_name, query_vector, limit)

    documents = []

    for hit in hits:
        
        document = {"score": hit.score,
               "text": hit.payload["text"],
               "title": hit.payload["title"],
               "article_heading": hit.payload.get("article_heading"),
               "url": hit.payload["url"],
               "source_id": hit.payload["source_id"],
               "chunk_index": hit.payload["chunk_index"]}
        
        documents.append(document)
    
    
    return documents