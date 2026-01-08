"""
Agents module - Base and specialized agent implementations.
"""

from ai_agent.agents.base_agent import (
    AgentConfig,
    AgentInput,
    AgentOutput,
    AgentStep,
    BaseAgent,
    ToolCapableAgent,
)
from ai_agent.agents.retrieval_agent import (
    RetrievalAgent,
    RetrievalAgentConfig,
    RetrievalAgentState,
)
from ai_agent.agents.analysis_agent import (
    AnalysisAgent,
    AnalysisAgentConfig,
    AnalysisAgentState,
)
from ai_agent.agents.web_research_agent import (
    WebResearchAgent,
    WebResearchAgentConfig,
    WebResearchAgentState,
)
from ai_agent.agents.agent_factory import (
    AgentFactory,
    create_agent,
    create_retrieval_agent,
    create_analysis_agent,
    register_default_agents,
)
from ai_agent.agents.agent_registry import (
    AgentInfo,
    AgentRegistry,
    get_registry,
    register_agent,
    get_agent,
    invoke_agent,
)

__all__ = [
    # Base classes
    "AgentConfig",
    "AgentInput",
    "AgentOutput",
    "AgentStep",
    "BaseAgent",
    "ToolCapableAgent",
    # Retrieval Agent
    "RetrievalAgent",
    "RetrievalAgentConfig",
    "RetrievalAgentState",
    # Analysis Agent
    "AnalysisAgent",
    "AnalysisAgentConfig",
    "AnalysisAgentState",
    # Web Research Agent
    "WebResearchAgent",
    "WebResearchAgentConfig",
    "WebResearchAgentState",
    # Factory
    "AgentFactory",
    "create_agent",
    "create_retrieval_agent",
    "create_analysis_agent",
    "register_default_agents",
    # Registry
    "AgentInfo",
    "AgentRegistry",
    "get_registry",
    "register_agent",
    "get_agent",
    "invoke_agent",
]
