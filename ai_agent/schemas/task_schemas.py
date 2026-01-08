"""
Task and workflow models.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from ai_agent.core.enums import TaskPriority, TaskStatus, OrchestratorDecision


class Task(BaseModel):
    """Represents a task in the system."""

    id: UUID = Field(default_factory=uuid4, description="Task ID")
    name: str = Field(..., description="Task name")
    description: str = Field(..., description="Task description")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Task status")
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM, description="Task priority")
    assigned_agent: Optional[str] = Field(None, description="Agent assigned to this task")
    parent_task_id: Optional[UUID] = Field(None, description="Parent task ID for subtasks")
    dependencies: List[UUID] = Field(default_factory=list, description="Task dependencies")
    input_data: Dict[str, Any] = Field(default_factory=dict, description="Input data")
    output_data: Optional[Dict[str, Any]] = Field(None, description="Output data")
    error: Optional[str] = Field(None, description="Error message if failed")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SubTask(BaseModel):
    """Represents a subtask broken down from a main task."""

    id: UUID = Field(default_factory=uuid4, description="Subtask ID")
    parent_task_id: UUID = Field(..., description="Parent task ID")
    sequence: int = Field(..., description="Execution sequence")
    agent_type: str = Field(..., description="Type of agent to handle this subtask")
    instruction: str = Field(..., description="Instruction for the agent")
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    result: Optional[str] = Field(None, description="Result from execution")


class TaskPlan(BaseModel):
    """Plan for executing a complex task."""

    id: UUID = Field(default_factory=uuid4, description="Plan ID")
    original_query: str = Field(..., description="Original user query")
    goal: str = Field(..., description="High-level goal")
    subtasks: List[SubTask] = Field(default_factory=list, description="List of subtasks")
    execution_strategy: str = Field(default="sequential", description="Execution strategy")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class WorkflowStep(BaseModel):
    """Represents a step in a workflow."""

    step_id: str = Field(..., description="Step identifier")
    step_name: str = Field(..., description="Step name")
    agent_name: str = Field(..., description="Agent to execute this step")
    input_mapping: Dict[str, str] = Field(default_factory=dict, description="Input mapping from previous steps")
    condition: Optional[str] = Field(None, description="Condition for executing this step")
    on_success: Optional[str] = Field(None, description="Next step on success")
    on_failure: Optional[str] = Field(None, description="Next step on failure")


class Workflow(BaseModel):
    """Represents a complete workflow."""

    id: UUID = Field(default_factory=uuid4, description="Workflow ID")
    name: str = Field(..., description="Workflow name")
    description: Optional[str] = Field(None, description="Workflow description")
    steps: List[WorkflowStep] = Field(default_factory=list, description="Workflow steps")
    entry_point: str = Field(..., description="First step to execute")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class WorkflowExecution(BaseModel):
    """Tracks execution of a workflow."""

    id: UUID = Field(default_factory=uuid4, description="Execution ID")
    workflow_id: UUID = Field(..., description="Workflow being executed")
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    current_step: Optional[str] = Field(None, description="Current step being executed")
    step_results: Dict[str, Any] = Field(default_factory=dict, description="Results from each step")
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class OrchestratorState(BaseModel):
    """State maintained by the orchestrator during execution."""

    session_id: UUID = Field(default_factory=uuid4)
    original_query: str = Field(..., description="Original user query")
    current_decision: Optional[OrchestratorDecision] = None
    agents_invoked: List[str] = Field(default_factory=list)
    agent_results: Dict[str, Any] = Field(default_factory=dict)
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    iteration: int = Field(default=0)
    final_response: Optional[str] = None
    status: TaskStatus = Field(default=TaskStatus.PENDING)
