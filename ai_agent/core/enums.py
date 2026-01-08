"""
Enumeration types for the application.
"""

from enum import Enum, auto


class TaskStatus(str, Enum):
    """Status of a task in the workflow."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING = "waiting"


class TaskPriority(str, Enum):
    """Priority levels for tasks."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DocumentStatus(str, Enum):
    """Status of document processing."""
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentType(str, Enum):
    """Types of documents supported."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"
    HTML = "html"
    CSV = "csv"
    EXCEL = "excel"
    JSON = "json"
    XML = "xml"


class ChunkingStrategy(str, Enum):
    """Document chunking strategies."""
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"


class RetrievalStrategy(str, Enum):
    """Document retrieval strategies."""
    SIMILARITY = "similarity"
    MMR = "mmr"  # Maximum Marginal Relevance
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"


class SearchType(str, Enum):
    """Types of search operations."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class MessageRole(str, Enum):
    """Roles in a conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class AgentAction(str, Enum):
    """Actions an agent can take."""
    RETRIEVE = "retrieve"
    SEARCH_WEB = "search_web"
    ANALYZE = "analyze"
    SUMMARIZE = "summarize"
    ANSWER = "answer"
    DELEGATE = "delegate"
    WAIT = "wait"
    COMPLETE = "complete"


class OrchestratorDecision(str, Enum):
    """Decisions the orchestrator can make."""
    ROUTE_TO_RETRIEVAL = "route_to_retrieval"
    ROUTE_TO_WEB_RESEARCH = "route_to_web_research"
    ROUTE_TO_ANALYSIS = "route_to_analysis"
    COMBINE_RESULTS = "combine_results"
    REQUEST_CLARIFICATION = "request_clarification"
    COMPLETE = "complete"


class EvaluationMetric(str, Enum):
    """Metrics for evaluation."""
    RELEVANCE = "relevance"
    FAITHFULNESS = "faithfulness"
    ANSWER_CORRECTNESS = "answer_correctness"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
