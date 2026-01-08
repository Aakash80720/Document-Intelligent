"""
API response models.
"""

from datetime import datetime
from typing import Any, Dict, Generic, List, Optional, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field

T = TypeVar("T")


class BaseResponse(BaseModel, Generic[T]):
    """Base response wrapper."""

    success: bool = Field(default=True, description="Whether the request succeeded")
    data: Optional[T] = Field(None, description="Response data")
    error: Optional[str] = Field(None, description="Error message if failed")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SourceDocument(BaseModel):
    """Source document referenced in response."""

    document_id: str = Field(..., description="Document ID")
    content: str = Field(..., description="Relevant content snippet")
    score: float = Field(..., description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Response to a chat request."""

    message_id: UUID = Field(..., description="Unique message ID")
    session_id: UUID = Field(..., description="Session ID")
    response: str = Field(..., description="AI response")
    sources: List[SourceDocument] = Field(default_factory=list, description="Source documents")
    agents_used: List[str] = Field(default_factory=list, description="Agents that contributed")
    confidence: Optional[float] = Field(None, description="Confidence score")
    tokens_used: int = Field(default=0, description="Tokens used")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class ChatStreamChunk(BaseModel):
    """Chunk for streaming chat response."""

    chunk_id: int = Field(..., description="Chunk sequence number")
    content: str = Field(..., description="Content chunk")
    is_final: bool = Field(default=False, description="Whether this is the final chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    """Response for document operations."""

    document_id: UUID = Field(..., description="Document ID")
    filename: str = Field(..., description="Filename")
    status: str = Field(..., description="Processing status")
    chunks_count: int = Field(default=0, description="Number of chunks")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    """Response for document list."""

    documents: List[DocumentResponse] = Field(default_factory=list)
    total: int = Field(default=0, description="Total number of documents")
    page: int = Field(default=1, description="Current page")
    page_size: int = Field(default=20, description="Page size")


class SearchResult(BaseModel):
    """Search result item."""

    document_id: str = Field(..., description="Document ID")
    chunk_id: str = Field(..., description="Chunk ID")
    content: str = Field(..., description="Content")
    score: float = Field(..., description="Similarity score")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Response for search requests."""

    query: str = Field(..., description="Original query")
    results: List[SearchResult] = Field(default_factory=list)
    total_results: int = Field(default=0)
    search_time_ms: float = Field(..., description="Search time in milliseconds")


class CollectionResponse(BaseModel):
    """Response for collection operations."""

    collection_id: UUID = Field(..., description="Collection ID")
    name: str = Field(..., description="Collection name")
    description: Optional[str] = Field(None)
    document_count: int = Field(default=0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy", description="Health status")
    version: str = Field(..., description="Application version")
    uptime_seconds: float = Field(..., description="Uptime in seconds")
    components: Dict[str, str] = Field(default_factory=dict, description="Component statuses")


class ErrorResponse(BaseModel):
    """Error response."""

    error_code: str = Field(..., description="Error code")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
