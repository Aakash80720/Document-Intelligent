"""
API request models.
"""

from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Chat request from user."""

    message: str = Field(..., min_length=1, max_length=10000, description="User message")
    session_id: Optional[UUID] = Field(None, description="Session ID for conversation continuity")
    user_id: Optional[str] = Field(None, description="User identifier")
    stream: bool = Field(default=False, description="Whether to stream the response")
    include_sources: bool = Field(default=True, description="Whether to include source documents")
    max_tokens: Optional[int] = Field(None, ge=1, le=4096, description="Maximum tokens in response")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="Temperature for generation")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentUploadRequest(BaseModel):
    """Request to upload a document."""

    collection_id: Optional[UUID] = Field(None, description="Target collection")
    chunk_size: Optional[int] = Field(None, ge=100, le=4000, description="Chunk size")
    chunk_overlap: Optional[int] = Field(None, ge=0, le=500, description="Chunk overlap")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentQueryRequest(BaseModel):
    """Request to query documents."""

    query: str = Field(..., min_length=1, max_length=1000, description="Search query")
    collection_id: Optional[UUID] = Field(None, description="Collection to search")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Minimum similarity")
    filters: Dict[str, Any] = Field(default_factory=dict, description="Metadata filters")


class AgentInvokeRequest(BaseModel):
    """Request to invoke a specific agent."""

    agent_name: str = Field(..., description="Name of the agent to invoke")
    query: str = Field(..., min_length=1, description="Query for the agent")
    context: Dict[str, Any] = Field(default_factory=dict, description="Additional context")
    options: Dict[str, Any] = Field(default_factory=dict, description="Agent-specific options")


class CollectionCreateRequest(BaseModel):
    """Request to create a document collection."""

    name: str = Field(..., min_length=1, max_length=100, description="Collection name")
    description: Optional[str] = Field(None, max_length=500, description="Collection description")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """User feedback on a response."""

    session_id: UUID = Field(..., description="Session ID")
    message_id: UUID = Field(..., description="Message ID being rated")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 to 5")
    feedback_text: Optional[str] = Field(None, max_length=1000, description="Optional feedback text")
    feedback_type: str = Field(default="general", description="Type of feedback")
