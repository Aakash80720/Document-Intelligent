"""
Document data models.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata for a document."""

    source: str = Field(..., description="Source path or URL of the document")
    filename: Optional[str] = Field(None, description="Original filename")
    file_type: Optional[str] = Field(None, description="File type/extension")
    file_size: Optional[int] = Field(None, description="File size in bytes")
    page_number: Optional[int] = Field(None, description="Page number (for multi-page docs)")
    total_pages: Optional[int] = Field(None, description="Total number of pages")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None
    custom_metadata: Dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """Represents a document in the system."""

    id: UUID = Field(default_factory=uuid4, description="Unique document ID")
    content: str = Field(..., description="Document text content")
    metadata: DocumentMetadata = Field(..., description="Document metadata")
    embedding: Optional[List[float]] = Field(None, description="Document embedding vector")


class DocumentChunk(BaseModel):
    """Represents a chunk of a document."""

    id: UUID = Field(default_factory=uuid4, description="Unique chunk ID")
    document_id: UUID = Field(..., description="Parent document ID")
    content: str = Field(..., description="Chunk text content")
    chunk_index: int = Field(..., description="Index of chunk in document")
    start_char: Optional[int] = Field(None, description="Start character position")
    end_char: Optional[int] = Field(None, description="End character position")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = Field(None, description="Chunk embedding vector")


class RetrievedDocument(BaseModel):
    """Represents a retrieved document with relevance score."""

    document: DocumentChunk = Field(..., description="Retrieved document chunk")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score")
    rank: int = Field(..., ge=1, description="Rank in retrieval results")


class DocumentCollection(BaseModel):
    """Collection of documents."""

    id: UUID = Field(default_factory=uuid4, description="Collection ID")
    name: str = Field(..., description="Collection name")
    description: Optional[str] = Field(None, description="Collection description")
    document_count: int = Field(default=0, description="Number of documents")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentUpload(BaseModel):
    """Document upload request."""

    filename: str = Field(..., description="Filename")
    content_type: str = Field(..., description="MIME content type")
    collection_id: Optional[UUID] = Field(None, description="Target collection ID")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentProcessingResult(BaseModel):
    """Result of document processing."""

    document_id: UUID = Field(..., description="Processed document ID")
    chunks_created: int = Field(..., description="Number of chunks created")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    success: bool = Field(default=True, description="Whether processing succeeded")
    error_message: Optional[str] = Field(None, description="Error message if failed")
