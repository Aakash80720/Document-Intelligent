"""
Base Orchestrator - Abstract orchestration logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict

from ai_agent.agents.agent_registry import AgentRegistry, get_registry
from ai_agent.agents.base_agent import AgentOutput
from ai_agent.config.settings import get_settings
from ai_agent.core.enums import OrchestratorDecision
from ai_agent.core.exceptions import OrchestratorError
from ai_agent.core.interfaces import IOrchestrator
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OrchestratorConfig:
    """Configuration for an orchestrator."""
    
    name: str = "default_orchestrator"
    description: str = "Multi-agent orchestrator"
    max_iterations: int = 10
    timeout_seconds: float = 300.0
    verbose: bool = False
    default_agent: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class OrchestratorContext:
    """
    Context passed through orchestration workflow.
    Maintains state across agent invocations.
    """

    def __init__(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ):
        self.query = query
        self.session_id = session_id or datetime.utcnow().strftime("%Y%m%d%H%M%S")
        self.user_context = user_context or {}
        self.history: List[Dict[str, Any]] = []
        self.intermediate_results: Dict[str, Any] = {}
        self.final_result: Optional[AgentOutput] = None
        self.created_at = datetime.utcnow()
        self.completed_at: Optional[datetime] = None

    def add_to_history(
        self,
        action: str,
        agent_name: Optional[str] = None,
        result: Optional[Any] = None,
    ) -> None:
        """Add an action to the history."""
        self.history.append({
            "action": action,
            "agent": agent_name,
            "result": result,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def set_intermediate_result(self, key: str, value: Any) -> None:
        """Store an intermediate result."""
        self.intermediate_results[key] = value

    def get_intermediate_result(self, key: str) -> Optional[Any]:
        """Get an intermediate result."""
        return self.intermediate_results.get(key)

    def complete(self, result: AgentOutput) -> None:
        """Mark the orchestration as complete."""
        self.final_result = result
        self.completed_at = datetime.utcnow()

    @property
    def is_complete(self) -> bool:
        """Check if orchestration is complete."""
        return self.final_result is not None

    @property
    def duration_seconds(self) -> float:
        """Get the duration of orchestration."""
        end_time = self.completed_at or datetime.utcnow()
        return (end_time - self.created_at).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary."""
        return {
            "query": self.query,
            "session_id": self.session_id,
            "history": self.history,
            "intermediate_results": self.intermediate_results,
            "is_complete": self.is_complete,
            "duration_seconds": self.duration_seconds,
        }


class BaseOrchestrator(IOrchestrator, ABC):
    """
    Abstract base class for orchestrators.
    
    Orchestrators coordinate multiple agents to handle complex queries.
    They decide which agent(s) to invoke and how to combine results.
    """

    def __init__(self, config: Optional[OrchestratorConfig] = None):
        self.config = config or OrchestratorConfig()
        self.settings = get_settings()
        self.logger = get_logger(f"orchestrator.{self.config.name}")
        self.registry = get_registry()

    @property
    def name(self) -> str:
        """Orchestrator name."""
        return self.config.name

    @abstractmethod
    async def route(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Route a query to the appropriate agent.
        
        Args:
            query: The user query
            context: Optional context information
            
        Returns:
            The name of the agent to handle the query
        """
        pass

    @abstractmethod
    async def execute(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentOutput:
        """
        Execute the orchestration workflow.
        
        Args:
            query: The user query
            context: Optional context information
            
        Returns:
            The final agent output
        """
        pass

    def get_available_agents(self) -> List[str]:
        """Get list of available agent names."""
        return self.registry.list_agent_names()

    def get_agent_descriptions(self) -> str:
        """Get formatted descriptions of available agents."""
        return self.registry.get_agent_descriptions()

    async def invoke_agent(
        self,
        agent_name: str,
        query: str,
        context: Optional[OrchestratorContext] = None,
        **kwargs,
    ) -> AgentOutput:
        """
        Invoke a specific agent.
        
        Args:
            agent_name: Name of the agent to invoke
            query: The query for the agent
            context: Optional orchestrator context
            **kwargs: Additional arguments for the agent
            
        Returns:
            The agent's output
        """
        self.logger.debug(f"Invoking agent: {agent_name}")
        
        try:
            result = await self.registry.invoke(agent_name, query, **kwargs)
            
            if context:
                context.add_to_history("invoke_agent", agent_name, result.response[:100])
            
            return result
            
        except Exception as e:
            self.logger.error(f"Agent invocation failed: {e}")
            raise OrchestratorError(
                self.name,
                f"Failed to invoke agent {agent_name}: {str(e)}"
            )

    async def combine_results(
        self,
        results: List[AgentOutput],
        query: str,
    ) -> AgentOutput:
        """
        Combine results from multiple agents.
        
        Default implementation concatenates responses.
        Override for more sophisticated combination strategies.
        
        Args:
            results: List of agent outputs
            query: The original query
            
        Returns:
            Combined agent output
        """
        if not results:
            return AgentOutput(
                response="No results available.",
                success=False,
                error="No agent results to combine",
            )
        
        if len(results) == 1:
            return results[0]
        
        # Combine responses
        combined_response = "\n\n---\n\n".join([
            r.response for r in results if r.success
        ])
        
        # Combine sources
        all_sources = []
        for r in results:
            all_sources.extend(r.sources)
        
        # Combine metadata
        combined_metadata = {
            "num_agents": len(results),
            "agent_metadata": [r.metadata for r in results],
        }
        
        return AgentOutput(
            response=combined_response,
            sources=all_sources,
            metadata=combined_metadata,
            success=all(r.success for r in results),
        )
