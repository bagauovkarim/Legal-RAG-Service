from ..core.schemas import ModerationDecision
from ..workflow.state import RAGState
from ..core.llm import LLMError, invoke_llm


def make_moderation_node(llm, prompt):

    structured_llm = llm.with_structured_output(ModerationDecision)


    def moderation_node(state: RAGState):
        decision = invoke_llm(structured_llm, [("system", prompt), 
                               ("human", state["question"])])

        if decision is None:
            raise LLMError("Модель не вернула решение модерации")
        
        return {
            "is_relevant": decision.is_relevant,
            "moderation_reason": decision.reason
        }
    
    return moderation_node