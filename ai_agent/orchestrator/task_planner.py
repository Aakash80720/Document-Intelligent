"""
Task Planner - Plans and decomposes complex tasks.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai_agent.config.llm_config import DEFAULT_LLM_CONFIG, LLMConfig
from ai_agent.config.settings import get_settings
from ai_agent.core.enums import TaskPriority, TaskStatus
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Task:
    """Represents a task in the plan."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    description: str = ""
    agent: Optional[str] = None
    priority: TaskPriority = TaskPriority.MEDIUM
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Optional[Dict[str, Any]] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_ready(self, completed_tasks: List[str]) -> bool:
        """Check if all dependencies are satisfied."""
        return all(dep in completed_tasks for dep in self.dependencies)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "agent": self.agent,
            "priority": self.priority.value,
            "status": self.status.value,
            "dependencies": self.dependencies,
        }


@dataclass
class TaskPlan:
    """A plan consisting of multiple tasks."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    query: str = ""
    tasks: List[Task] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    status: TaskStatus = TaskStatus.PENDING

    def get_ready_tasks(self, completed_tasks: List[str]) -> List[Task]:
        """Get tasks that are ready to execute."""
        return [
            task for task in self.tasks
            if task.status == TaskStatus.PENDING and task.is_ready(completed_tasks)
        ]

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        for task in self.tasks:
            if task.id == task_id:
                return task
        return None

    def update_task_status(self, task_id: str, status: TaskStatus) -> bool:
        """Update a task's status."""
        task = self.get_task(task_id)
        if task:
            task.status = status
            if status == TaskStatus.COMPLETED:
                task.completed_at = datetime.utcnow()
            return True
        return False

    def is_complete(self) -> bool:
        """Check if all tasks are complete."""
        return all(
            task.status in [TaskStatus.COMPLETED, TaskStatus.CANCELLED]
            for task in self.tasks
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query": self.query,
            "tasks": [task.to_dict() for task in self.tasks],
            "status": self.status.value,
        }


@dataclass
class TaskPlannerConfig:
    """Configuration for the task planner."""
    
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    max_tasks: int = 10
    use_llm_planning: bool = True


class TaskPlanner:
    """
    Plans and decomposes complex queries into executable tasks.
    
    Capabilities:
    - Query analysis
    - Task decomposition
    - Dependency identification
    - Agent assignment
    """

    PLANNING_PROMPT = """You are a task planning assistant. Given a complex query, break it down 
into smaller, manageable tasks that can be executed by specialized agents.

Available agents:
{agents}

Query: {query}

Create a plan with the following structure for each task:
- Task name
- Description
- Suggested agent
- Dependencies (list of task names this depends on)

Output as a JSON array of tasks:
[
    {{
        "name": "task name",
        "description": "what this task does",
        "agent": "agent_name",
        "dependencies": ["dependent_task_name"]
    }}
]

Plan:"""

    def __init__(self, config: Optional[TaskPlannerConfig] = None):
        self.config = config or TaskPlannerConfig()
        self.settings = get_settings()
        self.logger = get_logger(__name__)
        
        if self.config.use_llm_planning:
            self._llm = ChatOpenAI(
                model=self.config.llm_config.model,
                temperature=0.0,
                api_key=self.settings.openai_api_key,
            )
        else:
            self._llm = None

    async def create_plan(
        self,
        query: str,
        available_agents: List[str],
    ) -> TaskPlan:
        """
        Create a task plan for the query.
        
        Args:
            query: The user's query
            available_agents: List of available agent names
            
        Returns:
            A TaskPlan with decomposed tasks
        """
        self.logger.debug(f"Creating plan for: {query[:50]}...")
        
        plan = TaskPlan(query=query)
        
        if self.config.use_llm_planning and self._llm:
            try:
                tasks = await self._llm_plan(query, available_agents)
                plan.tasks = tasks
            except Exception as e:
                self.logger.warning(f"LLM planning failed, using simple plan: {e}")
                plan.tasks = self._simple_plan(query, available_agents)
        else:
            plan.tasks = self._simple_plan(query, available_agents)
        
        return plan

    async def _llm_plan(
        self,
        query: str,
        available_agents: List[str],
    ) -> List[Task]:
        """Use LLM to create a plan."""
        import json
        
        agents_text = "\n".join([f"- {agent}" for agent in available_agents])
        
        prompt = self.PLANNING_PROMPT.format(
            agents=agents_text,
            query=query,
        )
        
        messages = [
            SystemMessage(content="You are a task planning assistant. Output only valid JSON."),
            HumanMessage(content=prompt),
        ]
        
        response = await self._llm.ainvoke(messages)
        
        # Parse JSON response
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        
        task_dicts = json.loads(content)
        
        # Create Task objects
        tasks = []
        task_name_to_id: Dict[str, str] = {}
        
        for td in task_dicts[:self.config.max_tasks]:
            task = Task(
                name=td.get("name", "Unnamed task"),
                description=td.get("description", ""),
                agent=td.get("agent"),
            )
            tasks.append(task)
            task_name_to_id[task.name] = task.id
        
        # Resolve dependencies
        for i, td in enumerate(task_dicts[:len(tasks)]):
            dep_names = td.get("dependencies", [])
            tasks[i].dependencies = [
                task_name_to_id[name]
                for name in dep_names
                if name in task_name_to_id
            ]
        
        return tasks

    def _simple_plan(
        self,
        query: str,
        available_agents: List[str],
    ) -> List[Task]:
        """Create a simple single-task plan."""
        agent = available_agents[0] if available_agents else "retrieval_agent"
        
        return [
            Task(
                name="Process query",
                description=f"Process the query: {query}",
                agent=agent,
            )
        ]

    def get_execution_order(self, plan: TaskPlan) -> List[List[Task]]:
        """
        Get tasks in execution order (grouped by level).
        Tasks in the same group can be executed in parallel.
        
        Args:
            plan: The task plan
            
        Returns:
            List of task groups in execution order
        """
        executed: List[str] = []
        order: List[List[Task]] = []
        remaining = list(plan.tasks)
        
        while remaining:
            ready = [t for t in remaining if t.is_ready(executed)]
            if not ready:
                # Circular dependency or other issue
                break
            
            order.append(ready)
            executed.extend([t.id for t in ready])
            remaining = [t for t in remaining if t.id not in executed]
        
        return order
