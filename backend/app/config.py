from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://raguser:ragpass@localhost:5432/rag_chatbot"
    anthropic_api_key: str = ""
    voyage_api_key: str = ""
    watch_directory: str = "./watched_docs"
    watch_interval: int = 30
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 100
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.7

    class Config:
        env_file = ".env"


settings = Settings()
