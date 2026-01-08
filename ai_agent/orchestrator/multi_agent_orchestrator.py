"""
Multi-Agent Orchestrator - Coordinates multiple agents using LangGraph.
"""

import operator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai_agent.agents.agent_registry import get_registry
from ai_agent.agents.base_agent import AgentOutput
from ai_agent.config.llm_config import DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.constants import LANGGRAPH_RECURSION_LIMIT
from ai_agent.core.exceptions import OrchestratorError
from ai_agent.core.logger import get_logger
from ai_agent.orchestrator.agent_router import AgentRouter, RoutingDecision
from ai_agent.orchestrator.base_orchestrator import (
    BaseOrchestrator,
    OrchestratorConfig,
    OrchestratorContext,
)
from ai_agent.prompts.system_prompts import SystemPrompts

logger = get_logger(__name__)


class OrchestratorState(TypedDict):
    """State for the multi-agent orchestrator workflow."""
    
    # Input
    query: str
    session_id: str
    user_context: Dict[str, Any]
    
    # Routing
    routing_decision: Dict[str, Any]
    current_agent: str
    
    # Execution
    agent_results: List[Dict[str, Any]]
    combined_response: str
    
    # Control flow
    iteration: int
    should_continue: bool
    
    # Output
    final_response: str
    sources: List[Dict[str, Any]]
    
    # Metadata
    messages: Annotated[List[BaseMessage], operator.add]
    steps_completed: List[str]
    error: Optional[str]


@dataclass
class MultiAgentOrchestratorConfig(OrchestratorConfig):
    """Configuration for the multi-agent orchestrator."""
    
    name: str = "multi_agent_orchestrator"
    description: str = "LangGraph-based multi-agent orchestrator"
    use_llm_routing: bool = True
    enable_reflection: bool = True
    max_agents_per_query: int = 3


class MultiAgentOrchestrator(BaseOrchestrator):
    """
    Multi-Agent Orchestrator using LangGraph.
    
    Workflow:
    1. Analyze query and determine routing
    2. Route to appropriate agent(s)
    3. Execute agent(s)
    4. Optionally reflect and refine
    5. Combine and return results
    """

    def __init__(self, config: Optional[MultiAgentOrchestratorConfig] = None):
        self.orchestrator_config = config or MultiAgentOrchestratorConfig()
        super().__init__(self.orchestrator_config)
        
        # Initialize router
        self.router = AgentRouter()
        
        # Initialize LLM for orchestration
        self._llm = ChatOpenAI(
            model=DEFAULT_LLM_CONFIG.model,
            temperature=0.0,
            api_key=self.settings.openai_api_key,
        )
        
        # Build the workflow graph
        self._graph = self._build_graph()

    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph orchestration workflow."""
        workflow = StateGraph(OrchestratorState)
        
        # Add nodes
        workflow.add_node("route", self._route_node)
        workflow.add_node("execute_agent", self._execute_agent_node)
        workflow.add_node("check_completion", self._check_completion_node)
        workflow.add_node("combine_results", self._combine_results_node)
        
        # Set entry point
        workflow.set_entry_point("route")
        
        # Add conditional edges
        workflow.add_edge("route", "execute_agent")
        workflow.add_conditional_edges(
            "execute_agent",
            self._should_continue,
            {
                True: "check_completion",
                False: "combine_results",
            },
        )
        workflow.add_conditional_edges(
            "check_completion",
            self._needs_more_agents,
            {
                True: "route",
                False: "combine_results",
            },
        )
        workflow.add_edge("combine_results", END)
        
        return workflow.compile()

    def _should_continue(self, state: OrchestratorState) -> bool:
        """Determine if we should continue processing."""
        routing = state.get("routing_decision", {})
        return routing.get("requires_multiple_agents", False)

    def _needs_more_agents(self, state: OrchestratorState) -> bool:
        """Check if more agents need to be invoked."""
        routing = state.get("routing_decision", {})
        additional_agents = routing.get("additional_agents", [])
        results = state.get("agent_results", [])
        iteration = state.get("iteration", 0)
        
        # Check if there are more agents to invoke
        if len(results) < len(additional_agents) + 1:
            if iteration < self.orchestrator_config.max_agents_per_query:
                return True
        return False

    async def route(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Route a query to the appropriate agent."""
        decision = await self.router.route(query, context)
        return decision.selected_agent

    async def execute(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentOutput:
        """Execute the orchestration workflow."""
        self.logger.info(f"Executing orchestration for: {query[:50]}...")
        
        # Create initial state
        initial_state: OrchestratorState = {
            "query": query,
            "session_id": str(uuid4()),
            "user_context": context or {},
            "routing_decision": {},
            "current_agent": "",
            "agent_results": [],
            "combined_response": "",
            "iteration": 0,
            "should_continue": True,
            "final_response": "",
            "sources": [],
            "messages": [],
            "steps_completed": [],
            "error": None,
        }
        
        try:
            result = await self._graph.ainvoke(
                initial_state,
                config={"recursion_limit": LANGGRAPH_RECURSION_LIMIT},
            )
            
            return AgentOutput(
                response=result["final_response"],
                sources=result["sources"],
                metadata={
                    "session_id": result["session_id"],
                    "steps_completed": result["steps_completed"],
                    "agents_invoked": [r.get("agent") for r in result["agent_results"]],
                    "iterations": result["iteration"],
                },
                success=result["error"] is None,
                error=result["error"],
            )
            
        except Exception as e:
            self.logger.error(f"Orchestration failed: {e}", exc_info=True)
            return AgentOutput(
                response="An error occurred during processing.",
                success=False,
                error=str(e),
            )

    async def _route_node(self, state: OrchestratorState) -> Dict[str, Any]:
        """Route the query to appropriate agent(s)."""
        self.logger.debug("Routing query")
        
        query = state["query"]
        context = state.get("user_context", {})
        
        decision = await self.router.route(query, context)
        
        # Determine additional agents if needed
        additional_agents = []
        if decision.requires_multiple_agents:
            # Could add more sophisticated logic here
            pass
        
        return {
            "routing_decision": {
                "selected_agent": decision.selected_agent,
                "reasoning": decision.reasoning,
                "confidence": decision.confidence,
                "sub_tasks": decision.sub_tasks,
                "requires_multiple_agents": decision.requires_multiple_agents,
                "additional_agents": additional_agents,
            },
            "current_agent": decision.selected_agent,
            "steps_completed": state.get("steps_completed", []) + ["route"],
        }

    async def _execute_agent_node(self, state: OrchestratorState) -> Dict[str, Any]:
        """Execute the selected agent."""
        self.logger.debug(f"Executing agent: {state['current_agent']}")
        
        agent_name = state["current_agent"]
        query = state["query"]
        
        try:
            result = await self.registry.invoke(agent_name, query)
            
            agent_result = {
                "agent": agent_name,
                "response": result.response,
                "sources": result.sources,
                "success": result.success,
                "error": result.error,
            }
            
            existing_results = state.get("agent_results", [])
            
            return {
                "agent_results": existing_results + [agent_result],
                "iteration": state.get("iteration", 0) + 1,
                "steps_completed": state.get("steps_completed", []) + [f"execute_{agent_name}"],
            }
            
        except Exception as e:
            self.logger.error(f"Agent execution failed: {e}")
            return {
                "agent_results": state.get("agent_results", []) + [{
                    "agent": agent_name,
                    "response": "",
                    "sources": [],
                    "success": False,
                    "error": str(e),
                }],
                "error": str(e),
                "steps_completed": state.get("steps_completed", []) + [f"execute_{agent_name}_failed"],
            }

    async def _check_completion_node(self, state: OrchestratorState) -> Dict[str, Any]:
        """Check if orchestration should continue."""
        self.logger.debug("Checking completion")
        
        routing = state.get("routing_decision", {})
        additional_agents = routing.get("additional_agents", [])
        results = state.get("agent_results", [])
        
        # Determine next agent if there are more
        executed_agents = [r.get("agent") for r in results]
        remaining_agents = [a for a in additional_agents if a not in executed_agents]
        
        if remaining_agents:
            return {
                "current_agent": remaining_agents[0],
                "should_continue": True,
                "steps_completed": state.get("steps_completed", []) + ["check_completion"],
            }
        
        return {
            "should_continue": False,
            "steps_completed": state.get("steps_completed", []) + ["check_completion"],
        }

    async def _combine_results_node(self, state: OrchestratorState) -> Dict[str, Any]:
        """Combine results from all agents."""
        self.logger.debug("Combining results")
        
        results = state.get("agent_results", [])
        
        if not results:
            return {
                "final_response": "Unable to process your request.",
                "sources": [],
                "steps_completed": state.get("steps_completed", []) + ["combine_results"],
            }
        
        if len(results) == 1:
            result = results[0]
            return {
                "final_response": result["response"],
                "sources": result.get("sources", []),
                "steps_completed": state.get("steps_completed", []) + ["combine_results"],
            }
        
        # Combine multiple results
        successful_results = [r for r in results if r.get("success", False)]
        
        if not successful_results:
            # All failed
            return {
                "final_response": "All agents failed to process your request.",
                "sources": [],
                "error": "All agents failed",
                "steps_completed": state.get("steps_completed", []) + ["combine_results"],
            }
        
        # Use LLM to synthesize multiple responses
        try:
            combined = await self._synthesize_responses(
                state["query"],
                successful_results,
            )
            
            # Collect all sources
            all_sources = []
            for r in successful_results:
                all_sources.extend(r.get("sources", []))
            
            return {
                "final_response": combined,
                "sources": all_sources,
                "steps_completed": state.get("steps_completed", []) + ["combine_results"],
            }
            
        except Exception as e:
            self.logger.warning(f"Synthesis failed, using concatenation: {e}")
            combined = "\n\n---\n\n".join([r["response"] for r in successful_results])
            return {
                "final_response": combined,
                "sources": [],
                "steps_completed": state.get("steps_completed", []) + ["combine_results"],
            }

    async def _synthesize_responses(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> str:
        """Synthesize multiple agent responses into a coherent answer."""
        responses_text = "\n\n---\n\n".join([
            f"From {r['agent']}:\n{r['response']}"
            for r in results
        ])
        
        prompt = f"""You are synthesizing responses from multiple AI agents to provide a 
comprehensive answer to the user's question.

Question: {query}

Agent Responses:
{responses_text}

Provide a unified, coherent response that:
1. Combines the best information from all agents
2. Resolves any contradictions
3. Maintains a consistent voice
4. Cites which agent provided which information when relevant

Synthesized Response:"""
        
        messages = [
            SystemMessage(content="You are a helpful assistant that synthesizes information."),
            HumanMessage(content=prompt),
        ]
        
        response = await self._llm.ainvoke(messages)
        return response.content
