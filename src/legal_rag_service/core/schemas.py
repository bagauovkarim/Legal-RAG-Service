from pydantic import BaseModel, Field


class ModerationDecision(BaseModel):
    is_relevant: bool 
    reason: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, pattern=r"\S")

class RetrievedDocument(BaseModel):
    score: float
    text: str
    title: str
    url: str
    source_id: str
    chunk_index: int

class ChatResponse(BaseModel):
    answer: str
    documents: list[RetrievedDocument]