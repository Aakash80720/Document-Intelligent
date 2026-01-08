"""
Agent-specific configuration and parameters.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from ai_agent.config.llm_config import (
    ANALYSIS_AGENT_LLM_CONFIG,
    ORCHESTRATOR_LLM_CONFIG,
    RETRIEVAL_AGENT_LLM_CONFIG,
    WEB_RESEARCH_AGENT_LLM_CONFIG,
    LLMConfig,
)


class AgentType(str, Enum):
    """Types of agents in the system."""
    RETRIEVAL = "retrieval"
    WEB_RESEARCH = "web_research"
    ANALYSIS = "analysis"
    ORCHESTRATOR = "orchestrator"


class AgentStatus(str, Enum):
    """Agent execution status."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING = "waiting"


@dataclass
class AgentConfig:
    """Base configuration for agents."""
    
    agent_type: AgentType
    name: str
    description: str
    llm_config: LLMConfig
    max_iterations: int = 10
    timeout: int = 300
    retry_count: int = 3
    tools: List[str] = field(default_factory=list)
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalAgentConfig(AgentConfig):
    """Configuration for Retrieval Agent."""
    
    agent_type: AgentType = AgentType.RETRIEVAL
    name: str = "Retrieval Agent"
    description: str = "Retrieves relevant documents using advanced RAG techniques"
    llm_config: LLMConfig = field(default_factory=lambda: RETRIEVAL_AGENT_LLM_CONFIG)
    
    # RAG specific settings
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    use_hybrid_search: bool = True
    use_query_expansion: bool = True
    use_reranking: bool = True
    context_window: int = 4000


@dataclass
class WebResearchAgentConfig(AgentConfig):
    """Configuration for Web Research Agent."""
    
    agent_type: AgentType = AgentType.WEB_RESEARCH
    name: str = "Web Research Agent"
    description: str = "Searches the web for additional information"
    llm_config: LLMConfig = field(default_factory=lambda: WEB_RESEARCH_AGENT_LLM_CONFIG)
    
    # Web research specific settings
    max_search_results: int = 10
    max_pages_to_scrape: int = 5
    search_engines: List[str] = field(default_factory=lambda: ["google", "bing"])
    timeout_per_page: int = 30


@dataclass
class AnalysisAgentConfig(AgentConfig):
    """Configuration for Analysis Agent."""
    
    agent_type: AgentType = AgentType.ANALYSIS
    name: str = "Analysis Agent"
    description: str = "Analyzes documents and generates insights"
    llm_config: LLMConfig = field(default_factory=lambda: ANALYSIS_AGENT_LLM_CONFIG)
    
    # Analysis specific settings
    analysis_types: List[str] = field(default_factory=lambda: [
        "summary", "key_points", "sentiment", "entities", "themes"
    ])
    max_document_length: int = 100000


@dataclass
class OrchestratorConfig(AgentConfig):
    """Configuration for the Orchestrator."""
    
    agent_type: AgentType = AgentType.ORCHESTRATOR
    name: str = "Multi-Agent Orchestrator"
    description: str = "Coordinates multiple agents to complete complex tasks"
    llm_config: LLMConfig = field(default_factory=lambda: ORCHESTRATOR_LLM_CONFIG)
    
    # Orchestration settings
    max_parallel_agents: int = 3
    agent_timeout: int = 120
    enable_fallback: bool = True
    planning_strategy: str = "adaptive"  # "sequential", "parallel", "adaptive"


# Default configurations
DEFAULT_RETRIEVAL_AGENT_CONFIG = RetrievalAgentConfig()
DEFAULT_WEB_RESEARCH_AGENT_CONFIG = WebResearchAgentConfig()
DEFAULT_ANALYSIS_AGENT_CONFIG = AnalysisAgentConfig()
DEFAULT_ORCHESTRATOR_CONFIG = OrchestratorConfig()
