"""
Base Agent class - Abstract base for all agents.
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Generic, List, Optional, TypeVar
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.enums import AgentAction, TaskStatus
from ai_agent.core.exceptions import AgentError
from ai_agent.core.interfaces import IAgent
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)

# Type variables for generic state handling
StateT = TypeVar("StateT")
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass
class AgentConfig:
    """Configuration for an agent."""
    
    name: str
    description: str
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    max_iterations: int = 10
    verbose: bool = False
    timeout_seconds: float = 300.0
    retry_attempts: int = 3
    metadata: Dict[str, Any] = field(default_factory=dict)


class AgentInput(BaseModel):
    """Base input model for agents."""
    
    query: str
    session_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


class AgentOutput(BaseModel):
    """Base output model for agents."""
    
    response: str
    sources: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {}
    execution_time: float = 0.0
    success: bool = True
    error: Optional[str] = None


class AgentStep(BaseModel):
    """Represents a single step in agent execution."""
    
    step_id: str = ""
    action: str
    input_data: Dict[str, Any] = {}
    output_data: Optional[Dict[str, Any]] = None
    status: TaskStatus = TaskStatus.PENDING
    timestamp: datetime = None
    duration_ms: float = 0.0

    def __init__(self, **data):
        super().__init__(**data)
        if not self.step_id:
            self.step_id = str(uuid4())
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


class BaseAgent(IAgent, ABC, Generic[StateT]):
    """
    Abstract base class for all agents using LangGraph.
    
    This provides a common structure for agent implementation including:
    - State management via LangGraph
    - LLM integration
    - Error handling and retry logic
    - Logging and monitoring
    - Common utilities
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        self.settings = get_settings()
        self.logger = get_logger(f"agent.{config.name}")
        
        # Initialize LLM
        self._llm = self._create_llm()
        
        # Track execution history
        self._execution_history: List[AgentStep] = []
        
        # Build the agent graph
        self._graph: Optional[CompiledStateGraph] = None
        self._initialize()

    @property
    def name(self) -> str:
        """Agent name."""
        return self.config.name

    @property
    def description(self) -> str:
        """Agent description."""
        return self.config.description

    @property
    def llm(self) -> ChatOpenAI:
        """Get the configured LLM."""
        return self._llm

    @property
    def graph(self) -> CompiledStateGraph:
        """Get the compiled graph."""
        if self._graph is None:
            raise AgentError(self.name, "Graph not initialized")
        return self._graph

    def _create_llm(self) -> ChatOpenAI:
        """Create the LLM instance."""
        return ChatOpenAI(
            model=self.config.llm_config.model,
            temperature=self.config.llm_config.temperature,
            max_tokens=self.config.llm_config.max_tokens,
            api_key=self.settings.openai_api_key,
        )

    def _initialize(self) -> None:
        """Initialize the agent. Override to add custom initialization."""
        self._graph = self._build_graph()

    @abstractmethod
    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph state machine. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _create_initial_state(self, input_data: AgentInput) -> StateT:
        """Create the initial state for the agent. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _extract_output(self, final_state: StateT) -> AgentOutput:
        """Extract the output from the final state. Must be implemented by subclasses."""
        pass

    async def validate_input(self, input_data: Any) -> bool:
        """Validate input data. Override for custom validation."""
        if isinstance(input_data, AgentInput):
            return bool(input_data.query and input_data.query.strip())
        return False

    async def execute(self, input_data: Any) -> AgentOutput:
        """
        Execute the agent's main task.
        
        Args:
            input_data: The input to process
            
        Returns:
            AgentOutput with the result
        """
        start_time = datetime.utcnow()
        
        # Normalize input
        if isinstance(input_data, str):
            input_data = AgentInput(query=input_data)
        elif isinstance(input_data, dict):
            input_data = AgentInput(**input_data)
        
        # Validate input
        if not await self.validate_input(input_data):
            return AgentOutput(
                response="Invalid input provided",
                success=False,
                error="Input validation failed",
            )
        
        self.logger.info(f"Executing agent: {self.name}")
        self.logger.debug(f"Input: {input_data.query[:100]}...")
        
        try:
            # Create initial state
            initial_state = self._create_initial_state(input_data)
            
            # Execute with retry logic
            final_state = await self._execute_with_retry(initial_state)
            
            # Extract output
            output = self._extract_output(final_state)
            
            # Calculate execution time
            execution_time = (datetime.utcnow() - start_time).total_seconds()
            output.execution_time = execution_time
            
            self.logger.info(f"Agent {self.name} completed in {execution_time:.2f}s")
            return output
            
        except Exception as e:
            self.logger.error(f"Agent execution failed: {e}", exc_info=True)
            return AgentOutput(
                response="An error occurred during processing",
                success=False,
                error=str(e),
                execution_time=(datetime.utcnow() - start_time).total_seconds(),
            )

    async def _execute_with_retry(self, initial_state: StateT) -> StateT:
        """Execute the graph with retry logic."""
        last_exception = None
        
        for attempt in range(self.config.retry_attempts):
            try:
                result = await asyncio.wait_for(
                    self.graph.ainvoke(initial_state),
                    timeout=self.config.timeout_seconds,
                )
                return result
            except asyncio.TimeoutError:
                self.logger.warning(f"Attempt {attempt + 1} timed out")
                last_exception = TimeoutError(f"Agent timed out after {self.config.timeout_seconds}s")
            except Exception as e:
                self.logger.warning(f"Attempt {attempt + 1} failed: {e}")
                last_exception = e
                
            if attempt < self.config.retry_attempts - 1:
                await asyncio.sleep(2 ** attempt)  # Exponential backoff
        
        raise AgentError(self.name, f"All retry attempts failed: {last_exception}")

    def _log_step(self, step: AgentStep) -> None:
        """Log and record an execution step."""
        self._execution_history.append(step)
        if self.config.verbose:
            self.logger.debug(f"Step: {step.action} - {step.status}")

    def get_execution_history(self) -> List[AgentStep]:
        """Get the execution history."""
        return self._execution_history.copy()

    def clear_history(self) -> None:
        """Clear the execution history."""
        self._execution_history.clear()

    async def invoke_llm(
        self,
        messages: List[BaseMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Invoke the LLM with messages.
        
        Args:
            messages: List of messages to send
            temperature: Override temperature (optional)
            max_tokens: Override max tokens (optional)
            
        Returns:
            The LLM response content
        """
        try:
            # Create LLM with overrides if provided
            if temperature is not None or max_tokens is not None:
                llm = ChatOpenAI(
                    model=self.config.llm_config.model,
                    temperature=temperature or self.config.llm_config.temperature,
                    max_tokens=max_tokens or self.config.llm_config.max_tokens,
                    api_key=self.settings.openai_api_key,
                )
            else:
                llm = self._llm
            
            response = await llm.ainvoke(messages)
            return response.content
            
        except Exception as e:
            self.logger.error(f"LLM invocation failed: {e}")
            raise AgentError(self.name, f"LLM error: {str(e)}")

    def create_system_message(self, content: str) -> SystemMessage:
        """Create a system message."""
        return SystemMessage(content=content)

    def create_human_message(self, content: str) -> HumanMessage:
        """Create a human message."""
        return HumanMessage(content=content)

    def create_ai_message(self, content: str) -> AIMessage:
        """Create an AI message."""
        return AIMessage(content=content)


class ToolCapableAgent(BaseAgent[StateT]):
    """
    Base class for agents that can use tools.
    Extends BaseAgent with tool calling capabilities.
    """

    def __init__(self, config: AgentConfig, tools: Optional[List[Any]] = None):
        self._tools = tools or []
        super().__init__(config)

    @property
    def tools(self) -> List[Any]:
        """Get the available tools."""
        return self._tools

    def add_tool(self, tool: Any) -> None:
        """Add a tool to the agent."""
        self._tools.append(tool)

    def remove_tool(self, tool_name: str) -> bool:
        """Remove a tool by name."""
        for i, tool in enumerate(self._tools):
            if getattr(tool, "name", None) == tool_name:
                del self._tools[i]
                return True
        return False

    def get_tool(self, tool_name: str) -> Optional[Any]:
        """Get a tool by name."""
        for tool in self._tools:
            if getattr(tool, "name", None) == tool_name:
                return tool
        return None

    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of all tools."""
        descriptions = []
        for tool in self._tools:
            name = getattr(tool, "name", "unknown")
            desc = getattr(tool, "description", "No description")
            descriptions.append(f"- {name}: {desc}")
        return "\n".join(descriptions) if descriptions else "No tools available"
