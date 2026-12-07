from ..workflow.state import RAGState

def make_rag_node(llm, search_tool, prompt):
    
    llm_with_tools = llm.bind_tools([search_tool])

    def rag_node(state: RAGState):
        response = llm_with_tools.invoke([("system", prompt), 
                                          *state["messages"]])

        return {
            "messages": [response]
        }

    return rag_node