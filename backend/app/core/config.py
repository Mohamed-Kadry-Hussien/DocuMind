from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from backend/.env."""

    app_name: str = "Study Assistant RAG API"
    vector_store_dir: str = "data/vector_store"
    collection_name: str = "study_assistant"
    embedding_model: str = "all-MiniLM-L6-v2"
    ollama_model: str = "llama3.2"
    ollama_host: str = "http://localhost:11434"
    top_k: int = 5
    temperature: float = 0.1
    cors_origins: str = "http://localhost:8501,http://localhost:7860,http://localhost:3000"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def vector_store_path(self) -> Path:
        path = Path(self.vector_store_dir)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parents[2]
            path = backend_root / path
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
