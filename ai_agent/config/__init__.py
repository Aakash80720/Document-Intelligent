"""
Configuration module for Document Intelligence AI Agent.
"""

from ai_agent.config.settings import Settings, get_settings
from ai_agent.config.llm_config import (
    LLMProvider,
    OpenAIModel,
    EmbeddingModel,
    LLMConfig,
    EmbeddingConfig,
    DEFAULT_LLM_CONFIG,
    DEFAULT_EMBEDDING_CONFIG,
)
from ai_agent.config.vector_db_config import (
    VectorDBType,
    DistanceMetric,
    ChromaDBConfig,
    PineconeConfig,
    VectorDBConfig,
    DEFAULT_VECTOR_DB_CONFIG,
)
from ai_agent.config.agent_config import (
    AgentType,
    AgentStatus,
    AgentConfig,
    RetrievalAgentConfig,
    WebResearchAgentConfig,
    AnalysisAgentConfig,
    OrchestratorConfig,
)

__all__ = [
    # Settings
    "Settings",
    "get_settings",
    # LLM Config
    "LLMProvider",
    "OpenAIModel",
    "EmbeddingModel",
    "LLMConfig",
    "EmbeddingConfig",
    "DEFAULT_LLM_CONFIG",
    "DEFAULT_EMBEDDING_CONFIG",
    # Vector DB Config
    "VectorDBType",
    "DistanceMetric",
    "ChromaDBConfig",
    "PineconeConfig",
    "VectorDBConfig",
    "DEFAULT_VECTOR_DB_CONFIG",
    # Agent Config
    "AgentType",
    "AgentStatus",
    "AgentConfig",
    "RetrievalAgentConfig",
    "WebResearchAgentConfig",
    "AnalysisAgentConfig",
    "OrchestratorConfig",
]
