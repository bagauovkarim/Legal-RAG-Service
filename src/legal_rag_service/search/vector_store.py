from qdrant_client import models
from uuid import uuid5, NAMESPACE_URL


def create_collection_if_missing(client, collection_name, vector_size):
    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(collection_name=collection_name, 
                                 vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE))


def build_point(chunk, vector):
    fragment_key = f"{chunk['source_id']}:{chunk['chunk_index']}"
    point_id = str(uuid5(NAMESPACE_URL, fragment_key))

    return models.PointStruct(
        id=point_id, 
        vector=vector,
        payload=chunk
    )

def search_similar(client, collection_name, query_vector, limit):
    
    result = client.query_points(
        collection_name=collection_name,
        query=query_vector, 
        limit=limit, 
        with_payload=True)

    return result.points