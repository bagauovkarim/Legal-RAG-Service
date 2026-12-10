from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

class RAGState(TypedDict):
    question: str
    is_relevant: bool | None
    documents: list[dict]
    answer: str
    messages: Annotated[list[AnyMessage], add_messages]
    moderation_reason: str | None


def make_initial_state(question: str) -> RAGState:

    return {
        "question": question,
        "is_relevant": None, 
        "documents": [],
        "answer": "", 
        "messages": [HumanMessage(content=question)],
        "moderation_reason": None
    }