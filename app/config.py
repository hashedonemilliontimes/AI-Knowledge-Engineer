from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Claude (generation). Optional: if empty, the Anthropic SDK falls back to the
    # credentials from `ant auth login`.
    anthropic_api_key: str = ""
    claude_model: str = "claude-opus-5-5"

    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "rag-lab"

    # Chroma vector store
    chroma_mode: Literal["http", "persistent"] = "http"  # http = `chroma run` server
    chroma_host: str = "localhost"
    chroma_port: int = 8001                             # 8000 is taken by uvicorn
    chroma_dir: str = "./app/DB"                        # used by persistent mode
    chroma_collection: str = "naga_rules"

    # Local embeddings (sentence-transformers). Changing the model requires a new
    # collection name (or deleting the old one): vectors from different models don't mix.
    embedding_model: str = "Alibaba-NLP/gte-modernbert-base"
    embedding_device: str = "cpu"                       # "mps" for Apple GPU, "cuda" for NVIDIA

    top_k: int = 5

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
