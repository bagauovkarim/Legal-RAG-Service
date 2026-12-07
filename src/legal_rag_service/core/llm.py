from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek

def create_llm(settings):
    
    if settings.llm_provider == "ollama":
        return ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url)
    elif settings.llm_provider == "openai":
        if settings.openai_api_key is None:
            raise ValueError("Для OpenAI нужен OPENAI_API_KEY")
        else:
            return ChatOpenAI(model=settings.llm_model, 
                              api_key=settings.openai_api_key.get_secret_value())
    elif settings.llm_provider == "deepseek":
        if settings.deepseek_api_key is None:
            raise ValueError("Для Deepseek нужен DEEPSEEK_API_KEY")
        else:
            return ChatDeepSeek(model=settings.llm_model, 
                                api_key=settings.deepseek_api_key.get_secret_value(),
                                base_url=settings.deepseek_base_url, 
                                reasoning_effort=settings.deepseek_reasoning_effort)
        