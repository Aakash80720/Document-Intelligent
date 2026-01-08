"""
Agent input/output models.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from ai_agent.core.enums import AgentAction, TaskStatus


class AgentInput(BaseModel):
    """Input to an agent."""

    query: str = Field(..., description="User query or task description")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context")
    session_id: Optional[UUID] = Field(None, description="Session ID for conversation tracking")
    user_id: Optional[str] = Field(None, description="User identifier")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentOutput(BaseModel):
    """Output from an agent."""

    agent_name: str = Field(..., description="Name of the agent that produced this output")
    result: str = Field(..., description="Agent's response or result")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence score")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Sources used")
    reasoning: Optional[str] = Field(None, description="Agent's reasoning process")
    actions_taken: List[AgentAction] = Field(default_factory=list, description="Actions taken")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    execution_time_ms: float = Field(default=0.0, description="Execution time in milliseconds")


class AgentState(BaseModel):
    """State of an agent during execution."""

    agent_name: str = Field(..., description="Agent name")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current status")
    current_step: int = Field(default=0, description="Current step in execution")
    max_steps: int = Field(default=10, description="Maximum steps allowed")
    messages: List[Dict[str, Any]] = Field(default_factory=list, description="Message history")
    intermediate_results: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = Field(None, description="Error message if failed")
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class AgentThought(BaseModel):
    """Represents a thought/reasoning step from an agent."""

    step: int = Field(..., description="Step number")
    thought: str = Field(..., description="Agent's thought")
    action: Optional[AgentAction] = Field(None, description="Action to take")
    action_input: Optional[Dict[str, Any]] = Field(None, description="Input for the action")
    observation: Optional[str] = Field(None, description="Result of the action")


class AgentToolCall(BaseModel):
    """Represents a tool call by an agent."""

    tool_name: str = Field(..., description="Name of the tool")
    tool_input: Dict[str, Any] = Field(..., description="Input to the tool")
    tool_output: Optional[Any] = Field(None, description="Output from the tool")
    success: bool = Field(default=True, description="Whether the call succeeded")
    error: Optional[str] = Field(None, description="Error message if failed")
    duration_ms: float = Field(default=0.0, description="Duration in milliseconds")


class AgentExecutionTrace(BaseModel):
    """Full execution trace of an agent."""

    trace_id: UUID = Field(default_factory=uuid4, description="Trace ID")
    agent_name: str = Field(..., description="Agent name")
    input: AgentInput = Field(..., description="Original input")
    output: Optional[AgentOutput] = Field(None, description="Final output")
    thoughts: List[AgentThought] = Field(default_factory=list, description="Thought process")
    tool_calls: List[AgentToolCall] = Field(default_factory=list, description="Tool calls made")
    total_tokens: int = Field(default=0, description="Total tokens used")
    total_cost: float = Field(default=0.0, description="Total cost in USD")
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
