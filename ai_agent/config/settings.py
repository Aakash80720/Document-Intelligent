"""
Application settings and environment configuration.
"""

from functools import lru_cache
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Document Intelligence", description="Application name")
    app_env: str = Field(default="development", description="Environment (development/staging/production)")
    debug: bool = Field(default=True, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    # LLM Configuration
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API Key")
    openai_model: str = Field(default="gpt-4o", description="OpenAI model name")
    openai_embedding_model: str = Field(default="text-embedding-3-small", description="OpenAI embedding model")
    anthropic_api_key: Optional[str] = Field(default=None, description="Anthropic API Key")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")

    # Vector Database
    vector_db_type: str = Field(default="chromadb", description="Vector database type")
    chroma_persist_dir: str = Field(default="./data/chroma", description="ChromaDB persistence directory")
    chroma_collection_name: str = Field(default="documents", description="ChromaDB collection name")
    pinecone_api_key: Optional[str] = Field(default=None, description="Pinecone API Key")
    pinecone_environment: Optional[str] = Field(default=None, description="Pinecone environment")

    # RAG Configuration
    chunk_size: int = Field(default=1000, description="Document chunk size")
    chunk_overlap: int = Field(default=200, description="Document chunk overlap")
    retrieval_top_k: int = Field(default=5, description="Number of documents to retrieve")
    rerank_top_k: int = Field(default=3, description="Number of documents after reranking")

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    cors_origins_str: str = Field(default="http://localhost:3000", description="CORS origins (comma-separated)", alias="CORS_ORIGINS")

    @property
    def cors_origins(self) -> List[str]:
        """Parse CORS origins from string."""
        if not self.cors_origins_str:
            return ["http://localhost:3000"]
        return [origin.strip() for origin in self.cors_origins_str.split(',') if origin.strip()]

    # Storage
    storage_type: str = Field(default="local", description="Storage type")
    upload_dir: str = Field(default="./data/uploads", description="Upload directory")
    documents_dir: str = Field(default="./data/documents", description="Documents directory")


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
