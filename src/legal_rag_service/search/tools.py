from langchain_core.tools import tool
from .retrieval import retrieve_documents


def make_search_tool(model, client, collection_name, limit):

    @tool
    def search_legal_documents(question: str) -> dict:
        """Ищет в базе документы о правах потребителей по вопросу пользователя"""

        documents = retrieve_documents(question, model, client, collection_name, limit)

        return {"documents": documents}

    return search_legal_documents