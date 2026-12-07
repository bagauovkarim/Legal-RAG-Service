from sentence_transformers import SentenceTransformer




def embed_passage(text, model):

    text = "passage: " + text
    vector = model.encode(text, normalize_embeddings=True)
    result = vector.tolist()

    return result

def load_embedding_model(model_name):
    transformer = SentenceTransformer(model_name)

    return transformer

def embed_query(question, model):
    
    text = "query: " + question
    vector = model.encode(text, normalize_embeddings=True)
    result = vector.tolist()
    
    return result

    