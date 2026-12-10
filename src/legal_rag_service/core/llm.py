from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek

class LLMError(RuntimeError):
    pass

def invoke_llm(model, messages):
    try:
        response = model.invoke(messages)
        return response
    except Exception as exc:
        raise LLMError("Ошибка при вызове языковой модели") from exc

def create_llm(settings):
    
    if settings.llm_provider == "ollama":
        return ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url)
    elif settings.llm_provider == "openai":
        key = settings.openai_api_key
        if not key or not key.get_secret_value():
            raise ValueError("Для OpenAI нужен OPENAI_API_KEY")
        else:
            return ChatOpenAI(model=settings.llm_model, 
                              api_key=key.get_secret_value())
    elif settings.llm_provider == "deepseek":
        key = settings.deepseek_api_key
        if not key or not key.get_secret_value():
            raise ValueError("Для Deepseek нужен DEEPSEEK_API_KEY")
        else:
            return ChatDeepSeek(model=settings.llm_model, 
                                api_key=key.get_secret_value(),
                                base_url=settings.deepseek_base_url, 
                                reasoning_effort=settings.deepseek_reasoning_effort)
        