from ..workflow.state import RAGState
from ..core.llm import invoke_llm

def make_rag_node(llm, search_tool, prompt):
    
    llm_with_tools = llm.bind_tools([search_tool])

    def rag_node(state: RAGState):
        response = invoke_llm(llm_with_tools, [("system", prompt), 
                                          *state["messages"]])

        return {
            "messages": [response]
        }

    return rag_node