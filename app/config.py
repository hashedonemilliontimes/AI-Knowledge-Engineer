from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str = ""
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "rag-lab"

    # Chroma vector store
    chroma_mode: Literal["http", "persistent"] = "http"  # http = `chroma run` server
    chroma_host: str = "localhost"
    chroma_port: int = 8001                             # 8000 is taken by uvicorn
    chroma_dir: str = "./app/DB"                        # used by persistent mode
    chroma_collection: str = "naga_rules"
    embedding_model: str = "text-embedding-3-small"

    top_k: int = 5

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
