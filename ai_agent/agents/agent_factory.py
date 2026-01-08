"""
Agent Factory - Factory pattern for creating agents.
"""

from typing import Any, Dict, Optional, Type

from ai_agent.agents.base_agent import AgentConfig, BaseAgent
from ai_agent.core.exceptions import AgentError
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


class AgentFactory:
    """
    Factory for creating agent instances.
    
    Supports dynamic registration and creation of agents.
    """

    _registry: Dict[str, Type[BaseAgent]] = {}

    @classmethod
    def register(cls, agent_type: str, agent_class: Type[BaseAgent]) -> None:
        """
        Register an agent class with a type name.
        
        Args:
            agent_type: The type identifier for the agent
            agent_class: The agent class to register
        """
        if not issubclass(agent_class, BaseAgent):
            raise ValueError(f"{agent_class} is not a subclass of BaseAgent")
        
        cls._registry[agent_type] = agent_class
        logger.info(f"Registered agent type: {agent_type}")

    @classmethod
    def unregister(cls, agent_type: str) -> bool:
        """
        Unregister an agent type.
        
        Args:
            agent_type: The type identifier to remove
            
        Returns:
            True if removed, False if not found
        """
        if agent_type in cls._registry:
            del cls._registry[agent_type]
            logger.info(f"Unregistered agent type: {agent_type}")
            return True
        return False

    @classmethod
    def create(
        cls,
        agent_type: str,
        config: Optional[Any] = None,
        **kwargs,
    ) -> BaseAgent:
        """
        Create an agent instance.
        
        Args:
            agent_type: The type of agent to create
            config: Optional agent configuration
            **kwargs: Additional arguments passed to the agent constructor
            
        Returns:
            An instance of the requested agent
            
        Raises:
            AgentError: If the agent type is not registered
        """
        if agent_type not in cls._registry:
            available = list(cls._registry.keys())
            raise AgentError(
                agent_type,
                f"Unknown agent type. Available types: {available}"
            )
        
        agent_class = cls._registry[agent_type]
        
        try:
            if config is not None:
                agent = agent_class(config=config, **kwargs)
            else:
                agent = agent_class(**kwargs)
            
            logger.info(f"Created agent: {agent_type}")
            return agent
            
        except Exception as e:
            logger.error(f"Failed to create agent {agent_type}: {e}")
            raise AgentError(agent_type, f"Agent creation failed: {str(e)}")

    @classmethod
    def get_registered_types(cls) -> list:
        """Get list of registered agent types."""
        return list(cls._registry.keys())

    @classmethod
    def is_registered(cls, agent_type: str) -> bool:
        """Check if an agent type is registered."""
        return agent_type in cls._registry

    @classmethod
    def get_agent_class(cls, agent_type: str) -> Optional[Type[BaseAgent]]:
        """Get the agent class for a type."""
        return cls._registry.get(agent_type)


def register_default_agents() -> None:
    """Register all default agents with the factory."""
    from ai_agent.agents.retrieval_agent import RetrievalAgent
    from ai_agent.agents.analysis_agent import AnalysisAgent
    from ai_agent.agents.web_research_agent import WebResearchAgent

    AgentFactory.register("retrieval", RetrievalAgent)
    AgentFactory.register("analysis", AnalysisAgent)
    AgentFactory.register("web_research", WebResearchAgent)
    
    logger.info("Registered default agents")


def create_retrieval_agent(**kwargs) -> "RetrievalAgent":
    """Convenience function to create a retrieval agent."""
    from ai_agent.agents.retrieval_agent import RetrievalAgent, RetrievalAgentConfig
    
    config = RetrievalAgentConfig(**kwargs) if kwargs else None
    return RetrievalAgent(config=config)


def create_analysis_agent(**kwargs) -> "AnalysisAgent":
    """Convenience function to create an analysis agent."""
    from ai_agent.agents.analysis_agent import AnalysisAgent, AnalysisAgentConfig
    
    config = AnalysisAgentConfig(**kwargs) if kwargs else None
    return AnalysisAgent(config=config)


def create_agent(agent_type: str, **kwargs) -> BaseAgent:
    """
    Create an agent of the specified type.
    
    This is a convenience wrapper around AgentFactory.create().
    
    Args:
        agent_type: The type of agent to create
        **kwargs: Configuration options for the agent
        
    Returns:
        An instance of the requested agent
    """
    # Ensure default agents are registered
    if not AgentFactory.get_registered_types():
        try:
            register_default_agents()
        except ImportError:
            pass
    
    return AgentFactory.create(agent_type, **kwargs)
