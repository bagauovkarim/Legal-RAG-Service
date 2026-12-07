from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from .state import RAGState
from langchain_core.messages import ToolMessage
import json 

def reject_node(state: RAGState):

    return {"answer": "Я могу помочь с вопросами о правах потребителей при покупке товаров"}


def route_after_moderation(state: RAGState):
    if state["is_relevant"] is True:
        return "rag"
    elif state["is_relevant"] is False:
        return "reject"
    else:
        raise ValueError("Moderation did not return a decision")


def route_after_rag(state: RAGState):
    if state["messages"][-1].tool_calls:
        return "search"
    else:
        return "writer"


def collect_documents_node(state: RAGState):

    tool_messages = []
    for message in reversed(state["messages"]):
        if isinstance(message, ToolMessage):
            tool_messages.append(message)
        else:
            break

    documents = []
    for message in reversed(tool_messages):
        data = json.loads(message.content)
        documents.extend(data["documents"])
    
    return {"documents": documents}


def build_graph(moderation_node, rag_node, writer_node, search_tool):

    builder = StateGraph(RAGState)

    builder.add_node("moderation", moderation_node)
    builder.add_node("rag", rag_node)
    builder.add_node("writer", writer_node)
    builder.add_node("search", ToolNode([search_tool]))
    builder.add_node("reject", reject_node)
    builder.add_node("collect_documents", collect_documents_node)



    builder.add_edge(START, "moderation")
    builder.add_conditional_edges("moderation", route_after_moderation)
    builder.add_edge("reject", END)
    builder.add_conditional_edges("rag", route_after_rag)
    builder.add_edge("search", "collect_documents")
    builder.add_edge("collect_documents", "writer")
    builder.add_edge("writer", END)
    
    

    return builder.compile()