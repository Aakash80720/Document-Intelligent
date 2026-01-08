"""
Agent Router - Intelligent routing of queries to agents.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai_agent.agents.agent_registry import get_registry
from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.enums import OrchestratorDecision
from ai_agent.core.logger import get_logger
from ai_agent.prompts.system_prompts import SystemPrompts, ORCHESTRATOR_ROUTING_PROMPT

logger = get_logger(__name__)


@dataclass
class RoutingDecision:
    """Result of a routing decision."""
    
    selected_agent: str
    reasoning: str
    confidence: float = 1.0
    sub_tasks: List[str] = field(default_factory=list)
    requires_multiple_agents: bool = False
    additional_agents: List[str] = field(default_factory=list)


@dataclass
class RouterConfig:
    """Configuration for the agent router."""
    
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    default_agent: str = "retrieval_agent"
    use_llm_routing: bool = True
    routing_temperature: float = 0.0


class AgentRouter:
    """
    Intelligent router that determines which agent should handle a query.
    
    Supports:
    - Rule-based routing
    - LLM-based routing
    - Multi-agent routing decisions
    """

    # Keywords for rule-based routing
    ROUTING_RULES = {
        "retrieval_agent": [
            "find", "search", "look up", "retrieve", "document",
            "what is", "who is", "when did", "where is", "how to",
        ],
        "analysis_agent": [
            "analyze", "compare", "contrast", "summarize", "explain",
            "insights", "trends", "patterns", "evaluate",
        ],
        "web_research_agent": [
            "latest", "current", "news", "recent", "today",
            "online", "web", "internet", "browse",
        ],
    }

    def __init__(self, config: Optional[RouterConfig] = None):
        self.config = config or RouterConfig()
        self.settings = get_settings()
        self.registry = get_registry()
        self.logger = get_logger(__name__)
        
        if self.config.use_llm_routing:
            self._llm = ChatOpenAI(
                model=self.config.llm_config.model,
                temperature=self.config.routing_temperature,
                api_key=self.settings.openai_api_key,
            )
        else:
            self._llm = None

    async def route(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> RoutingDecision:
        """
        Route a query to the appropriate agent(s).
        
        Args:
            query: The user query
            context: Optional context information
            
        Returns:
            RoutingDecision with the selected agent and reasoning
        """
        self.logger.debug(f"Routing query: {query[:50]}...")
        
        # Get available agents
        available_agents = self.registry.list_agent_names()
        
        if not available_agents:
            return RoutingDecision(
                selected_agent=self.config.default_agent,
                reasoning="No agents available, using default",
                confidence=0.0,
            )
        
        # Try LLM routing first if enabled
        if self.config.use_llm_routing and self._llm:
            try:
                decision = await self._llm_route(query, available_agents, context)
                return decision
            except Exception as e:
                self.logger.warning(f"LLM routing failed, falling back to rules: {e}")
        
        # Fall back to rule-based routing
        return self._rule_based_route(query, available_agents)

    async def _llm_route(
        self,
        query: str,
        available_agents: List[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> RoutingDecision:
        """Use LLM to determine routing."""
        agent_descriptions = self.registry.get_agent_descriptions()
        context_str = json.dumps(context) if context else "None"
        
        prompt = ORCHESTRATOR_ROUTING_PROMPT.format(
            query=query,
            agent_descriptions=agent_descriptions,
            context=context_str,
        )
        
        messages = [
            SystemMessage(content="You are a routing assistant. Respond only with valid JSON."),
            HumanMessage(content=prompt),
        ]
        
        response = await self._llm.ainvoke(messages)
        
        # Parse the JSON response
        try:
            # Extract JSON from response
            content = response.content.strip()
            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            result = json.loads(content)
            
            selected = result.get("selected_agent", self.config.default_agent)
            
            # Validate the selected agent exists
            if selected not in available_agents:
                selected = self.config.default_agent
            
            return RoutingDecision(
                selected_agent=selected,
                reasoning=result.get("reasoning", "LLM routing decision"),
                sub_tasks=result.get("sub_tasks", []),
                requires_multiple_agents=result.get("requires_multiple_agents", False),
            )
            
        except json.JSONDecodeError:
            self.logger.warning("Failed to parse LLM routing response")
            return self._rule_based_route(query, available_agents)

    def _rule_based_route(
        self,
        query: str,
        available_agents: List[str],
    ) -> RoutingDecision:
        """Use rule-based routing."""
        query_lower = query.lower()
        
        # Score each agent based on keyword matches
        scores: Dict[str, int] = {}
        
        for agent, keywords in self.ROUTING_RULES.items():
            if agent in available_agents:
                score = sum(1 for kw in keywords if kw in query_lower)
                scores[agent] = score
        
        if not scores or max(scores.values()) == 0:
            # No matches, use default
            selected = self.config.default_agent
            reasoning = "No keyword matches, using default agent"
            confidence = 0.5
        else:
            # Select agent with highest score
            selected = max(scores, key=lambda x: scores[x])
            reasoning = f"Matched keywords for {selected}"
            confidence = min(scores[selected] / 5, 1.0)
        
        # Ensure selected agent is available
        if selected not in available_agents:
            selected = available_agents[0] if available_agents else self.config.default_agent
        
        return RoutingDecision(
            selected_agent=selected,
            reasoning=reasoning,
            confidence=confidence,
        )

    def add_routing_rule(self, agent_name: str, keywords: List[str]) -> None:
        """
        Add custom routing rules for an agent.
        
        Args:
            agent_name: The agent to add rules for
            keywords: Keywords that trigger this agent
        """
        if agent_name in self.ROUTING_RULES:
            self.ROUTING_RULES[agent_name].extend(keywords)
        else:
            self.ROUTING_RULES[agent_name] = keywords

    def get_routing_rules(self) -> Dict[str, List[str]]:
        """Get all routing rules."""
        return self.ROUTING_RULES.copy()
