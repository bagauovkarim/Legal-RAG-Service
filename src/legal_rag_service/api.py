from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from .core.settings import Settings
from .workflow.runtime import create_service_graph
from .core.schemas import ChatRequest, ChatResponse
from .workflow.state import make_initial_state

@asynccontextmanager
async def lifespan(app: FastAPI):

    settings = Settings()
    app.state.graph = create_service_graph(settings)

    yield 


app = FastAPI(lifespan=lifespan)

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest, request: Request):
    question = payload.question
    result = request.app.state.graph.invoke(make_initial_state(question))
    return ChatResponse(answer=result["answer"], 
                        documents=result["documents"])
