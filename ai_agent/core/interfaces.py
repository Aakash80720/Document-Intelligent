"""
Abstract base classes and protocols for the application.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, List, Optional, TypeVar

from pydantic import BaseModel

# Type variables for generic interfaces
T = TypeVar("T")
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class IAgent(ABC):
    """Interface for all agents."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Agent name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Agent description."""
        pass

    @abstractmethod
    async def execute(self, input_data: Any) -> Any:
        """Execute the agent's main task."""
        pass

    @abstractmethod
    async def validate_input(self, input_data: Any) -> bool:
        """Validate input data."""
        pass


class IOrchestrator(ABC):
    """Interface for orchestrators."""

    @abstractmethod
    async def route(self, query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Route query to appropriate agent."""
        pass

    @abstractmethod
    async def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> Any:
        """Execute the orchestration workflow."""
        pass


class IDocumentLoader(ABC):
    """Interface for document loaders."""

    @abstractmethod
    async def load(self, file_path: str) -> List[Any]:
        """Load documents from file."""
        pass

    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        pass


class IChunker(ABC):
    """Interface for document chunkers."""

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Any]:
        """Chunk text into smaller pieces."""
        pass


class IEmbedding(ABC):
    """Interface for embedding models."""

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        pass

    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding dimension."""
        pass


class IVectorStore(ABC):
    """Interface for vector stores."""

    @abstractmethod
    async def add(self, texts: List[str], embeddings: List[List[float]], metadatas: Optional[List[Dict]] = None) -> List[str]:
        """Add documents to the store."""
        pass

    @abstractmethod
    async def search(self, query_embedding: List[float], top_k: int = 5) -> List[Any]:
        """Search for similar documents."""
        pass

    @abstractmethod
    async def delete(self, ids: List[str]) -> bool:
        """Delete documents by IDs."""
        pass


class IRetriever(ABC):
    """Interface for document retrievers."""

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 5) -> List[Any]:
        """Retrieve relevant documents for a query."""
        pass


class IReranker(ABC):
    """Interface for document rerankers."""

    @abstractmethod
    async def rerank(self, query: str, documents: List[Any], top_k: int = 3) -> List[Any]:
        """Rerank documents based on relevance to query."""
        pass


class IMemory(ABC):
    """Interface for memory components."""

    @abstractmethod
    async def save(self, key: str, value: Any) -> None:
        """Save value to memory."""
        pass

    @abstractmethod
    async def load(self, key: str) -> Optional[Any]:
        """Load value from memory."""
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete value from memory."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all memory."""
        pass


class ITool(ABC):
    """Interface for agent tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description."""
        pass

    @abstractmethod
    async def execute(self, **kwargs) -> Any:
        """Execute the tool."""
        pass


class ICallback(ABC):
    """Interface for callbacks."""

    @abstractmethod
    async def on_start(self, data: Dict[str, Any]) -> None:
        """Called when operation starts."""
        pass

    @abstractmethod
    async def on_end(self, data: Dict[str, Any]) -> None:
        """Called when operation ends."""
        pass

    @abstractmethod
    async def on_error(self, error: Exception, data: Dict[str, Any]) -> None:
        """Called when error occurs."""
        pass


class IStorage(ABC):
    """Interface for storage backends."""

    @abstractmethod
    async def save(self, key: str, data: bytes) -> str:
        """Save data and return storage path/URL."""
        pass

    @abstractmethod
    async def load(self, key: str) -> bytes:
        """Load data from storage."""
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete data from storage."""
        pass

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if key exists in storage."""
        pass


class IEvaluator(ABC):
    """Interface for evaluators."""

    @abstractmethod
    async def evaluate(self, prediction: str, reference: str, context: Optional[str] = None) -> Dict[str, float]:
        """Evaluate prediction against reference."""
        pass
