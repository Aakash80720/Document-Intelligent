"""
Workflow Engine - Manages agent workflow execution.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

from ai_agent.agents.agent_registry import get_registry
from ai_agent.agents.base_agent import AgentOutput
from ai_agent.core.enums import TaskStatus
from ai_agent.core.logger import get_logger
from ai_agent.orchestrator.task_planner import Task, TaskPlan, TaskPlanner
from ai_agent.schemas.task_schemas import (
    WorkflowStep as WorkflowStepSchema,
    Workflow as WorkflowSchema,
    WorkflowExecution as WorkflowExecutionSchema,
)

logger = get_logger(__name__)


@dataclass
class WorkflowStep:
    """A step in a workflow."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    agent: str = ""
    input_transform: Optional[Callable] = None
    output_transform: Optional[Callable] = None
    condition: Optional[Callable] = None
    on_success: Optional[str] = None
    on_failure: Optional[str] = None
    timeout: float = 60.0
    retry_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowDefinition:
    """Definition of a complete workflow."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    description: str = ""
    steps: List[WorkflowStep] = field(default_factory=list)
    entry_point: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_step(self, step_id: str) -> Optional[WorkflowStep]:
        """Get a step by ID or name."""
        for step in self.steps:
            if step.id == step_id or step.name == step_id:
                return step
        return None

    def get_entry_step(self) -> Optional[WorkflowStep]:
        """Get the entry point step."""
        if self.entry_point:
            return self.get_step(self.entry_point)
        return self.steps[0] if self.steps else None


@dataclass
class WorkflowExecution:
    """Execution state of a workflow."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    workflow: WorkflowDefinition = None
    query: str = ""
    status: TaskStatus = TaskStatus.PENDING
    current_step: Optional[str] = None
    step_results: Dict[str, AgentOutput] = field(default_factory=dict)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


@dataclass
class WorkflowEngineConfig:
    """Configuration for the workflow engine."""
    
    max_concurrent_steps: int = 3
    default_timeout: float = 60.0
    retry_on_failure: bool = True
    max_retries: int = 2


class WorkflowEngine:
    """
    Engine for executing agent workflows.
    
    Supports:
    - Sequential execution
    - Parallel execution
    - Conditional branching
    - Error handling and retries
    """

    def __init__(self, config: Optional[WorkflowEngineConfig] = None):
        self.config = config or WorkflowEngineConfig()
        self.registry = get_registry()
        self.logger = get_logger(__name__)
        
        # Store workflow definitions
        self._workflows: Dict[str, WorkflowDefinition] = {}
        
        # Store active executions
        self._executions: Dict[str, WorkflowExecution] = {}

    def register_workflow(self, workflow: WorkflowDefinition) -> None:
        """
        Register a workflow definition.
        
        Args:
            workflow: The workflow to register
        """
        self._workflows[workflow.id] = workflow
        self._workflows[workflow.name] = workflow
        self.logger.info(f"Registered workflow: {workflow.name}")

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowDefinition]:
        """
        Get a workflow by ID or name.
        
        Args:
            workflow_id: The workflow ID or name
            
        Returns:
            The workflow definition or None
        """
        return self._workflows.get(workflow_id)

    def list_workflows(self) -> List[str]:
        """List all registered workflow names."""
        return [w.name for w in set(self._workflows.values())]

    async def execute(
        self,
        workflow_id: str,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> WorkflowExecution:
        """
        Execute a workflow.
        
        Args:
            workflow_id: The workflow ID or name
            query: The input query
            context: Optional context data
            
        Returns:
            The workflow execution result
        """
        workflow = self.get_workflow(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")
        
        execution = WorkflowExecution(
            workflow=workflow,
            query=query,
            status=TaskStatus.IN_PROGRESS,
            started_at=datetime.utcnow(),
        )
        
        self._executions[execution.id] = execution
        self.logger.info(f"Starting workflow execution: {workflow.name}")
        
        try:
            # Get entry step
            current_step = workflow.get_entry_step()
            
            while current_step:
                execution.current_step = current_step.id
                
                # Check condition
                if current_step.condition:
                    should_execute = current_step.condition(
                        query, execution.step_results, context
                    )
                    if not should_execute:
                        # Skip to next step
                        current_step = self._get_next_step(
                            workflow, current_step, True
                        )
                        continue
                
                # Execute the step
                result = await self._execute_step(
                    current_step, query, execution.step_results, context
                )
                
                execution.step_results[current_step.id] = result
                
                # Determine next step
                if result.success:
                    current_step = self._get_next_step(
                        workflow, current_step, True
                    )
                else:
                    if self.config.retry_on_failure and current_step.retry_count < self.config.max_retries:
                        current_step.retry_count += 1
                        continue
                    current_step = self._get_next_step(
                        workflow, current_step, False
                    )
            
            execution.status = TaskStatus.COMPLETED
            execution.completed_at = datetime.utcnow()
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            execution.status = TaskStatus.FAILED
            execution.error = str(e)
            execution.completed_at = datetime.utcnow()
        
        return execution

    async def _execute_step(
        self,
        step: WorkflowStep,
        query: str,
        previous_results: Dict[str, AgentOutput],
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentOutput:
        """Execute a single workflow step."""
        self.logger.debug(f"Executing step: {step.name}")
        
        # Transform input if needed
        step_query = query
        if step.input_transform:
            step_query = step.input_transform(query, previous_results, context)
        
        # Execute the agent
        try:
            result = await asyncio.wait_for(
                self.registry.invoke(step.agent, step_query),
                timeout=step.timeout or self.config.default_timeout,
            )
            
            # Transform output if needed
            if step.output_transform:
                result = step.output_transform(result, context)
            
            return result
            
        except asyncio.TimeoutError:
            return AgentOutput(
                response="Step timed out",
                success=False,
                error="Timeout",
            )
        except Exception as e:
            return AgentOutput(
                response=f"Step failed: {str(e)}",
                success=False,
                error=str(e),
            )

    def _get_next_step(
        self,
        workflow: WorkflowDefinition,
        current_step: WorkflowStep,
        success: bool,
    ) -> Optional[WorkflowStep]:
        """Get the next step based on success/failure."""
        next_step_id = current_step.on_success if success else current_step.on_failure
        
        if next_step_id:
            return workflow.get_step(next_step_id)
        
        # If no explicit next step, try to find the next in sequence
        if success:
            try:
                idx = workflow.steps.index(current_step)
                if idx < len(workflow.steps) - 1:
                    return workflow.steps[idx + 1]
            except ValueError:
                pass
        
        return None

    def get_execution(self, execution_id: str) -> Optional[WorkflowExecution]:
        """Get an execution by ID."""
        return self._executions.get(execution_id)

    def get_execution_result(self, execution_id: str) -> Optional[AgentOutput]:
        """Get the final result of an execution."""
        execution = self.get_execution(execution_id)
        if not execution or not execution.step_results:
            return None
        
        # Return the last successful result
        results = list(execution.step_results.values())
        for result in reversed(results):
            if result.success:
                return result
        
        return results[-1] if results else None


def create_simple_workflow(
    name: str,
    agent_sequence: List[str],
) -> WorkflowDefinition:
    """
    Create a simple sequential workflow.
    
    Args:
        name: Workflow name
        agent_sequence: List of agents to execute in order
        
    Returns:
        A workflow definition
    """
    steps = []
    for i, agent in enumerate(agent_sequence):
        step = WorkflowStep(
            name=f"Step {i + 1}: {agent}",
            agent=agent,
        )
        steps.append(step)
    
    if len(steps) > 1:
        for i in range(len(steps) - 1):
            steps[i].on_success = steps[i + 1].id
    
    return WorkflowDefinition(
        name=name,
        steps=steps,
        entry_point=steps[0].id if steps else None,
    )


def create_rag_workflow() -> WorkflowDefinition:
    """
    Create a standard RAG workflow.
    
    Returns:
        A workflow for RAG processing
    """
    return create_simple_workflow(
        name="rag_workflow",
        agent_sequence=["retrieval_agent"],
    )


def create_research_workflow() -> WorkflowDefinition:
    """
    Create a research workflow combining retrieval and web research.
    
    Returns:
        A workflow for comprehensive research
    """
    return create_simple_workflow(
        name="research_workflow",
        agent_sequence=["retrieval_agent", "web_research_agent", "analysis_agent"],
    )
