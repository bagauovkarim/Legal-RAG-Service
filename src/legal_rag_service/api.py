from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager
from .core.settings import Settings
from .workflow.runtime import create_service_graph
from .core.schemas import ChatRequest, ChatResponse
from .workflow.state import make_initial_state
from .workflow.graph import SearchToolError
from .core.llm import LLMError
import logging

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):

    settings = Settings()
    app.state.graph = create_service_graph(settings)

    yield 


app = FastAPI(lifespan=lifespan)

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest, request: Request):
    question = payload.question
    try:
        result = request.app.state.graph.invoke(make_initial_state(question))
    except SearchToolError as exc:
        raise HTTPException(status_code=502, detail="Не удалось выполнить поиск по документам") from exc
    except LLMError as exc:
        logger.exception("Ошибка языковой модели")
        raise HTTPException(status_code=502, detail="Не удалось получить ответ от языковой модели") from exc
    return ChatResponse(answer=result["answer"], 
                        documents=result["documents"])
