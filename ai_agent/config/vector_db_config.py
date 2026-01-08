"""
Vector database configuration - embeddings, indexing settings.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class VectorDBType(str, Enum):
    """Supported vector database types."""
    CHROMADB = "chromadb"
    PINECONE = "pinecone"
    QDRANT = "qdrant"
    FAISS = "faiss"


class DistanceMetric(str, Enum):
    """Distance metrics for similarity search."""
    COSINE = "cosine"
    EUCLIDEAN = "l2"
    DOT_PRODUCT = "ip"


@dataclass
class ChromaDBConfig:
    """ChromaDB specific configuration."""
    
    persist_directory: str = "./data/chroma"
    collection_name: str = "documents"
    distance_metric: DistanceMetric = DistanceMetric.COSINE
    anonymized_telemetry: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "persist_directory": self.persist_directory,
            "collection_name": self.collection_name,
            "collection_metadata": {"hnsw:space": self.distance_metric.value},
            "anonymized_telemetry": self.anonymized_telemetry,
        }


@dataclass
class PineconeConfig:
    """Pinecone specific configuration."""
    
    api_key: Optional[str] = None
    environment: Optional[str] = None
    index_name: str = "document-intelligence"
    namespace: str = "default"
    dimension: int = 1536
    metric: DistanceMetric = DistanceMetric.COSINE
    pod_type: str = "p1.x1"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "api_key": self.api_key,
            "environment": self.environment,
            "index_name": self.index_name,
            "namespace": self.namespace,
            "dimension": self.dimension,
            "metric": self.metric.value,
        }


@dataclass
class VectorDBConfig:
    """Main vector database configuration."""
    
    db_type: VectorDBType = VectorDBType.CHROMADB
    chroma_config: ChromaDBConfig = field(default_factory=ChromaDBConfig)
    pinecone_config: PineconeConfig = field(default_factory=PineconeConfig)
    
    # Search settings
    search_top_k: int = 10
    similarity_threshold: float = 0.7
    
    # Indexing settings
    batch_size: int = 100
    
    def get_active_config(self) -> Dict[str, Any]:
        """Get configuration for the active database type."""
        if self.db_type == VectorDBType.CHROMADB:
            return self.chroma_config.to_dict()
        elif self.db_type == VectorDBType.PINECONE:
            return self.pinecone_config.to_dict()
        else:
            raise ValueError(f"Unsupported vector database type: {self.db_type}")


# Default configuration
DEFAULT_VECTOR_DB_CONFIG = VectorDBConfig()
