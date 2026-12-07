from ..core.settings import Settings
from ..core.llm import create_llm
from qdrant_client import QdrantClient
from ..search.tools import make_search_tool 
from ..search.embeddings import load_embedding_model
from ..agents.moderation import make_moderation_node 
from ..agents.rag import make_rag_node
from ..agents.writer import make_writer_node
from .graph import build_graph


def load_prompts(settings: Settings, filename: str) -> str:
    file = settings.prompts_dir / filename
    result = file.read_text(encoding="utf-8")

    return result


def create_service_graph(settings: Settings):
    
    llm = create_llm(settings)

    moderation_prompt = load_prompts(settings, "moderation.txt")
    rag_prompt = load_prompts(settings, "rag.txt")
    writer_prompt = load_prompts(settings, "writer.txt")

    embedding_model = load_embedding_model(settings.embedding_model_name)
    client = QdrantClient(url=settings.qdrant_url)
    search_tool = make_search_tool(embedding_model, client, 
                                   settings.qdrant_collection, settings.search_limit)

    moderation_node = make_moderation_node(llm, moderation_prompt)
    rag_node = make_rag_node(llm, search_tool ,rag_prompt)
    writer_node = make_writer_node(llm, writer_prompt)

    return build_graph(moderation_node, rag_node, 
                       writer_node, search_tool)

                         