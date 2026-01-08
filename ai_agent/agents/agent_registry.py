"""
Agent Registry - Central registry for managing agents.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Type

from ai_agent.agents.base_agent import AgentConfig, AgentOutput, BaseAgent
from ai_agent.core.enums import TaskStatus
from ai_agent.core.exceptions import AgentError
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AgentInfo:
    """Information about a registered agent."""
    
    name: str
    description: str
    agent_type: str
    capabilities: List[str] = field(default_factory=list)
    is_active: bool = True
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_used: Optional[datetime] = None
    invocation_count: int = 0
    average_response_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentRegistry:
    """
    Central registry for managing agent instances.
    
    Provides:
    - Agent registration and lookup
    - Agent lifecycle management
    - Usage statistics tracking
    - Agent discovery
    """

    _instance: Optional["AgentRegistry"] = None
    _agents: Dict[str, BaseAgent]
    _agent_info: Dict[str, AgentInfo]

    def __new__(cls) -> "AgentRegistry":
        """Singleton pattern for registry."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._agents = {}
            cls._instance._agent_info = {}
        return cls._instance

    @classmethod
    def get_instance(cls) -> "AgentRegistry":
        """Get the singleton instance."""
        return cls()

    def register(
        self,
        agent: BaseAgent,
        capabilities: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Register an agent with the registry.
        
        Args:
            agent: The agent instance to register
            capabilities: List of agent capabilities
            metadata: Additional metadata
        """
        name = agent.name
        
        if name in self._agents:
            logger.warning(f"Agent {name} is already registered. Replacing.")
        
        self._agents[name] = agent
        self._agent_info[name] = AgentInfo(
            name=name,
            description=agent.description,
            agent_type=type(agent).__name__,
            capabilities=capabilities or [],
            metadata=metadata or {},
        )
        
        logger.info(f"Registered agent: {name}")

    def unregister(self, name: str) -> bool:
        """
        Unregister an agent.
        
        Args:
            name: The name of the agent to unregister
            
        Returns:
            True if removed, False if not found
        """
        if name in self._agents:
            del self._agents[name]
            del self._agent_info[name]
            logger.info(f"Unregistered agent: {name}")
            return True
        return False

    def get(self, name: str) -> Optional[BaseAgent]:
        """
        Get an agent by name.
        
        Args:
            name: The agent name
            
        Returns:
            The agent instance or None
        """
        return self._agents.get(name)

    def get_info(self, name: str) -> Optional[AgentInfo]:
        """
        Get agent info by name.
        
        Args:
            name: The agent name
            
        Returns:
            The agent info or None
        """
        return self._agent_info.get(name)

    def list_agents(self, active_only: bool = True) -> List[AgentInfo]:
        """
        List all registered agents.
        
        Args:
            active_only: Only return active agents
            
        Returns:
            List of agent info objects
        """
        agents = list(self._agent_info.values())
        if active_only:
            agents = [a for a in agents if a.is_active]
        return agents

    def list_agent_names(self, active_only: bool = True) -> List[str]:
        """
        List all registered agent names.
        
        Args:
            active_only: Only return active agents
            
        Returns:
            List of agent names
        """
        return [a.name for a in self.list_agents(active_only)]

    def get_agents_by_capability(self, capability: str) -> List[BaseAgent]:
        """
        Find agents with a specific capability.
        
        Args:
            capability: The capability to search for
            
        Returns:
            List of agents with the capability
        """
        results = []
        for name, info in self._agent_info.items():
            if capability in info.capabilities:
                agent = self._agents.get(name)
                if agent:
                    results.append(agent)
        return results

    def get_agent_descriptions(self) -> str:
        """
        Get formatted descriptions of all agents.
        
        Returns:
            Formatted string of agent descriptions
        """
        descriptions = []
        for info in self.list_agents():
            caps = ", ".join(info.capabilities) if info.capabilities else "general"
            descriptions.append(
                f"- {info.name}: {info.description} (Capabilities: {caps})"
            )
        return "\n".join(descriptions)

    async def invoke(
        self,
        agent_name: str,
        query: str,
        **kwargs,
    ) -> AgentOutput:
        """
        Invoke an agent by name.
        
        Args:
            agent_name: The name of the agent to invoke
            query: The query to send to the agent
            **kwargs: Additional arguments for the agent
            
        Returns:
            The agent's output
            
        Raises:
            AgentError: If the agent is not found
        """
        agent = self.get(agent_name)
        if not agent:
            raise AgentError(agent_name, "Agent not found in registry")
        
        info = self._agent_info[agent_name]
        
        # Track invocation
        start_time = datetime.utcnow()
        
        try:
            result = await agent.execute(query, **kwargs)
            
            # Update statistics
            info.last_used = datetime.utcnow()
            info.invocation_count += 1
            
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            # Rolling average
            info.average_response_time = (
                (info.average_response_time * (info.invocation_count - 1) + elapsed)
                / info.invocation_count
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Agent {agent_name} invocation failed: {e}")
            raise

    def set_active(self, name: str, active: bool) -> bool:
        """
        Set an agent's active status.
        
        Args:
            name: The agent name
            active: Whether the agent should be active
            
        Returns:
            True if updated, False if not found
        """
        info = self._agent_info.get(name)
        if info:
            info.is_active = active
            return True
        return False

    def clear(self) -> None:
        """Clear all registered agents."""
        self._agents.clear()
        self._agent_info.clear()
        logger.info("Cleared all registered agents")

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get registry statistics.
        
        Returns:
            Dict with registry statistics
        """
        total = len(self._agents)
        active = sum(1 for a in self._agent_info.values() if a.is_active)
        total_invocations = sum(a.invocation_count for a in self._agent_info.values())
        
        return {
            "total_agents": total,
            "active_agents": active,
            "total_invocations": total_invocations,
            "agents": [
                {
                    "name": info.name,
                    "type": info.agent_type,
                    "invocations": info.invocation_count,
                    "avg_response_time": info.average_response_time,
                    "is_active": info.is_active,
                }
                for info in self._agent_info.values()
            ],
        }


# Global registry instance
registry = AgentRegistry.get_instance()


def get_registry() -> AgentRegistry:
    """Get the global agent registry."""
    return registry


def register_agent(
    agent: BaseAgent,
    capabilities: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Register an agent with the global registry."""
    registry.register(agent, capabilities, metadata)


def get_agent(name: str) -> Optional[BaseAgent]:
    """Get an agent from the global registry."""
    return registry.get(name)


async def invoke_agent(agent_name: str, query: str, **kwargs) -> AgentOutput:
    """Invoke an agent from the global registry."""
    return await registry.invoke(agent_name, query, **kwargs)
