from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal
from pydantic import SecretStr
from pathlib import Path


class Settings(BaseSettings):

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embedding_model_name: str 
    chunk_max_tokens: int
    qdrant_url: str 
    qdrant_collection: str
    qdrant_batch_size: int
    llm_provider: Literal["ollama", "openai", "deepseek"]
    llm_model: str
    ollama_base_url: str
    openai_api_key: SecretStr | None = None
    prompts_dir: Path
    search_limit: int
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str | None = None
    deepseek_reasoning_effort: Literal["none", "low", "high", "max"]
    raw_data_dir: Path