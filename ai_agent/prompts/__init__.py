"""
Prompts module for all agent prompts.
"""

from ai_agent.prompts.system_prompts import (
    SystemPrompts,
    PromptTemplate,
    ORCHESTRATOR_ROUTING_PROMPT,
    RAG_GENERATION_PROMPT,
    SUMMARIZATION_PROMPT,
)
from ai_agent.prompts.retrieval_prompts import (
    RetrievalPrompts,
    MULTI_HOP_REASONING_PROMPT,
    COMPARATIVE_ANALYSIS_PROMPT,
    DOCUMENT_QA_PROMPT,
    CITATION_EXTRACTION_PROMPT,
)

__all__ = [
    # System Prompts
    "SystemPrompts",
    "PromptTemplate",
    "ORCHESTRATOR_ROUTING_PROMPT",
    "RAG_GENERATION_PROMPT",
    "SUMMARIZATION_PROMPT",
    # Retrieval Prompts
    "RetrievalPrompts",
    "MULTI_HOP_REASONING_PROMPT",
    "COMPARATIVE_ANALYSIS_PROMPT",
    "DOCUMENT_QA_PROMPT",
    "CITATION_EXTRACTION_PROMPT",
]
