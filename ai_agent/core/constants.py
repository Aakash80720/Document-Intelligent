"""
Application-wide constants.
"""

from typing import Final

# Application
APP_NAME: Final[str] = "Document Intelligence"
APP_VERSION: Final[str] = "0.1.0"

# File Types
SUPPORTED_DOCUMENT_TYPES: Final[tuple] = (
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".md",
    ".html",
    ".htm",
    ".csv",
    ".xlsx",
    ".xls",
    ".json",
    ".xml",
)

SUPPORTED_IMAGE_TYPES: Final[tuple] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tiff",
)

# Chunking
DEFAULT_CHUNK_SIZE: Final[int] = 1000
DEFAULT_CHUNK_OVERLAP: Final[int] = 200
MIN_CHUNK_SIZE: Final[int] = 100
MAX_CHUNK_SIZE: Final[int] = 4000

# Retrieval
DEFAULT_TOP_K: Final[int] = 5
MAX_TOP_K: Final[int] = 20
DEFAULT_SIMILARITY_THRESHOLD: Final[float] = 0.7

# LLM
DEFAULT_MAX_TOKENS: Final[int] = 4096
DEFAULT_TEMPERATURE: Final[float] = 0.0
MAX_CONTEXT_LENGTH: Final[int] = 128000  # GPT-4o context length

# Agent
MAX_AGENT_ITERATIONS: Final[int] = 10
AGENT_TIMEOUT_SECONDS: Final[int] = 300

# API
API_V1_PREFIX: Final[str] = "/api/v1"
DEFAULT_PAGE_SIZE: Final[int] = 20
MAX_PAGE_SIZE: Final[int] = 100

# Cache
CACHE_TTL_SECONDS: Final[int] = 3600  # 1 hour
EMBEDDING_CACHE_SIZE: Final[int] = 10000

# Rate Limiting
RATE_LIMIT_REQUESTS: Final[int] = 100
RATE_LIMIT_PERIOD_SECONDS: Final[int] = 60

# Retry
DEFAULT_MAX_RETRIES: Final[int] = 3
DEFAULT_RETRY_DELAY: Final[float] = 1.0
RETRY_MULTIPLIER: Final[float] = 2.0

# LangGraph States
LANGGRAPH_RECURSION_LIMIT: Final[int] = 25
