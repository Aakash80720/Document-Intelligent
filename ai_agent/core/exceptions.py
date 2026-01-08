"""
Custom exceptions for the Document Intelligence application.
"""

from typing import Any, Dict, Optional


class DocumentIntelligenceError(Exception):
    """Base exception for Document Intelligence application."""

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code or "UNKNOWN_ERROR"
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary."""
        return {
            "error": self.error_code,
            "message": self.message,
            "details": self.details,
        }


# Configuration Errors
class ConfigurationError(DocumentIntelligenceError):
    """Error in configuration."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "CONFIG_ERROR", details)


class MissingAPIKeyError(ConfigurationError):
    """Missing required API key."""

    def __init__(self, provider: str):
        super().__init__(
            f"Missing API key for provider: {provider}",
            {"provider": provider},
        )


# LLM Errors
class LLMError(DocumentIntelligenceError):
    """Base error for LLM operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "LLM_ERROR", details)


class LLMConnectionError(LLMError):
    """Error connecting to LLM provider."""

    def __init__(self, provider: str, original_error: Optional[str] = None):
        super().__init__(
            f"Failed to connect to LLM provider: {provider}",
            {"provider": provider, "original_error": original_error},
        )


class LLMResponseError(LLMError):
    """Error in LLM response."""

    def __init__(self, message: str, response: Optional[str] = None):
        super().__init__(message, {"response": response})


class LLMRateLimitError(LLMError):
    """Rate limit exceeded for LLM provider."""

    def __init__(self, provider: str, retry_after: Optional[int] = None):
        super().__init__(
            f"Rate limit exceeded for provider: {provider}",
            {"provider": provider, "retry_after": retry_after},
        )


# RAG Errors
class RAGError(DocumentIntelligenceError):
    """Base error for RAG operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "RAG_ERROR", details)


class DocumentLoadError(RAGError):
    """Error loading document."""

    def __init__(self, filepath: str, original_error: Optional[str] = None):
        super().__init__(
            f"Failed to load document: {filepath}",
            {"filepath": filepath, "original_error": original_error},
        )


class DocumentChunkingError(RAGError):
    """Error chunking document."""

    def __init__(self, document_id: str, original_error: Optional[str] = None):
        super().__init__(
            f"Failed to chunk document: {document_id}",
            {"document_id": document_id, "original_error": original_error},
        )


class EmbeddingError(RAGError):
    """Error generating embeddings."""

    def __init__(self, message: str, original_error: Optional[str] = None):
        super().__init__(message, {"original_error": original_error})


class VectorStoreError(RAGError):
    """Error with vector store operations."""

    def __init__(self, operation: str, original_error: Optional[str] = None):
        super().__init__(
            f"Vector store operation failed: {operation}",
            {"operation": operation, "original_error": original_error},
        )


class RetrievalError(RAGError):
    """Error during document retrieval."""

    def __init__(self, query: str, original_error: Optional[str] = None):
        super().__init__(
            "Document retrieval failed",
            {"query": query[:100], "original_error": original_error},
        )


# Agent Errors
class AgentError(DocumentIntelligenceError):
    """Base error for agent operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "AGENT_ERROR", details)


class AgentExecutionError(AgentError):
    """Error during agent execution."""

    def __init__(self, agent_name: str, step: str, original_error: Optional[str] = None):
        super().__init__(
            f"Agent execution failed: {agent_name} at step: {step}",
            {"agent_name": agent_name, "step": step, "original_error": original_error},
        )


class AgentTimeoutError(AgentError):
    """Agent execution timed out."""

    def __init__(self, agent_name: str, timeout: int):
        super().__init__(
            f"Agent timed out: {agent_name}",
            {"agent_name": agent_name, "timeout": timeout},
        )


class AgentNotFoundError(AgentError):
    """Agent not found in registry."""

    def __init__(self, agent_name: str):
        super().__init__(
            f"Agent not found: {agent_name}",
            {"agent_name": agent_name},
        )


# Orchestrator Errors
class OrchestratorError(DocumentIntelligenceError):
    """Base error for orchestrator operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "ORCHESTRATOR_ERROR", details)


class TaskPlanningError(OrchestratorError):
    """Error during task planning."""

    def __init__(self, task: str, original_error: Optional[str] = None):
        super().__init__(
            f"Task planning failed",
            {"task": task[:100], "original_error": original_error},
        )


class WorkflowExecutionError(OrchestratorError):
    """Error during workflow execution."""

    def __init__(self, workflow_id: str, step: str, original_error: Optional[str] = None):
        super().__init__(
            f"Workflow execution failed at step: {step}",
            {"workflow_id": workflow_id, "step": step, "original_error": original_error},
        )


# Storage Errors
class StorageError(DocumentIntelligenceError):
    """Base error for storage operations."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "STORAGE_ERROR", details)


class FileNotFoundError(StorageError):
    """File not found in storage."""

    def __init__(self, filepath: str):
        super().__init__(
            f"File not found: {filepath}",
            {"filepath": filepath},
        )


class FileUploadError(StorageError):
    """Error uploading file."""

    def __init__(self, filename: str, original_error: Optional[str] = None):
        super().__init__(
            f"Failed to upload file: {filename}",
            {"filename": filename, "original_error": original_error},
        )
