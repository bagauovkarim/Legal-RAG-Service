from ..core.schemas import ModerationDecision
from ..workflow.state import RAGState

def make_moderation_node(llm, prompt):

    structured_llm = llm.with_structured_output(ModerationDecision)

    def moderation_node(state: RAGState):
        decision = structured_llm.invoke([("system", prompt), 
                               ("human", state["question"])])
        
        return {
            "is_relevant": decision.is_relevant
        }
    
    return moderation_node