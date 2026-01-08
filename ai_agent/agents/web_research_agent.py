"""
Web Research Agent - Web search and content analysis.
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

from ai_agent.agents.base_agent import (
    AgentConfig,
    AgentInput,
    AgentOutput,
    BaseAgent,
)
from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.logger import get_logger
from ai_agent.prompts.system_prompts import SystemPrompts

logger = get_logger(__name__)


class WebResearchAgentState(TypedDict):
    """State for the Web Research Agent workflow."""
    
    # Input
    query: str
    session_id: str
    
    # Research stages
    search_queries: List[str]
    search_results: List[Dict[str, Any]]
    processed_content: List[Dict[str, Any]]
    
    # Output
    response: str
    sources: List[Dict[str, Any]]
    
    # Metadata
    messages: Annotated[List[BaseMessage], operator.add]
    steps_completed: List[str]
    error: Optional[str]


@dataclass
class WebResearchAgentConfig:
    """Configuration for the Web Research Agent."""
    
    name: str = "web_research_agent"
    description: str = "An agent specialized in web research and information gathering"
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    
    # Research settings
    max_search_results: int = 5
    search_depth: int = 1
    verify_sources: bool = True


class WebResearchAgent(BaseAgent[WebResearchAgentState]):
    """
    Web Research Agent using LangGraph.
    
    Note: This is a template implementation. Actual web search requires
    integration with search APIs (e.g., Tavily, SerpAPI, or Bing Search).
    
    Capabilities:
    - Query formulation for web search
    - Search result processing
    - Content synthesis
    - Source verification
    """

    def __init__(self, config: Optional[WebResearchAgentConfig] = None):
        self.research_config = config or WebResearchAgentConfig()
        
        agent_config = AgentConfig(
            name=self.research_config.name,
            description=self.research_config.description,
            llm_config=self.research_config.llm_config,
        )
        
        super().__init__(agent_config)

    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph state machine."""
        workflow = StateGraph(WebResearchAgentState)
        
        # Add nodes
        workflow.add_node("formulate_queries", self._formulate_queries_node)
        workflow.add_node("search", self._search_node)
        workflow.add_node("process_results", self._process_results_node)
        workflow.add_node("synthesize", self._synthesize_node)
        
        # Set entry point
        workflow.set_entry_point("formulate_queries")
        
        # Add edges
        workflow.add_edge("formulate_queries", "search")
        workflow.add_edge("search", "process_results")
        workflow.add_edge("process_results", "synthesize")
        workflow.add_edge("synthesize", END)
        
        return workflow.compile()

    def _create_initial_state(self, input_data: AgentInput) -> WebResearchAgentState:
        """Create the initial state."""
        return WebResearchAgentState(
            query=input_data.query,
            session_id=input_data.session_id or str(uuid4()),
            search_queries=[],
            search_results=[],
            processed_content=[],
            response="",
            sources=[],
            messages=[],
            steps_completed=[],
            error=None,
        )

    def _extract_output(self, final_state: WebResearchAgentState) -> AgentOutput:
        """Extract the output from the final state."""
        return AgentOutput(
            response=final_state["response"],
            sources=final_state["sources"],
            metadata={
                "session_id": final_state["session_id"],
                "search_queries": final_state["search_queries"],
                "results_count": len(final_state["search_results"]),
            },
            success=final_state["error"] is None,
            error=final_state["error"],
        )

    async def _formulate_queries_node(self, state: WebResearchAgentState) -> Dict[str, Any]:
        """Formulate search queries."""
        self.logger.debug("Formulating search queries")
        
        prompt = f"""Given the following research query, generate 2-3 specific search queries 
that would help find relevant information. Make them diverse to cover different aspects.

Research Query: {state['query']}

Search queries (one per line):"""
        
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            queries = [
                line.strip().strip('"\'')
                for line in response.content.strip().split("\n")
                if line.strip()
            ][:3]
            
            # Always include the original query
            if state['query'] not in queries:
                queries.insert(0, state['query'])
                
        except Exception as e:
            self.logger.warning(f"Query formulation failed: {e}")
            queries = [state['query']]
        
        return {
            "search_queries": queries,
            "steps_completed": ["formulate_queries"],
        }

    async def _search_node(self, state: WebResearchAgentState) -> Dict[str, Any]:
        """Perform web search."""
        self.logger.debug("Performing web search")
        
        # Note: This is a placeholder. In production, integrate with:
        # - Tavily Search API
        # - SerpAPI
        # - Bing Search API
        # - Google Custom Search
        
        # Simulated search results for demonstration
        search_results = []
        
        for query in state["search_queries"]:
            # In production, call actual search API here
            result = {
                "query": query,
                "results": [
                    {
                        "title": f"Search result for: {query}",
                        "url": "https://example.com/result",
                        "snippet": "This is a placeholder search result. Integrate with a real search API for actual results.",
                    }
                ],
                "timestamp": datetime.utcnow().isoformat(),
            }
            search_results.append(result)
        
        return {
            "search_results": search_results,
            "steps_completed": state.get("steps_completed", []) + ["search"],
        }

    async def _process_results_node(self, state: WebResearchAgentState) -> Dict[str, Any]:
        """Process and extract content from search results."""
        self.logger.debug("Processing search results")
        
        processed = []
        sources = []
        
        for result in state["search_results"]:
            for item in result.get("results", []):
                processed.append({
                    "title": item.get("title", ""),
                    "content": item.get("snippet", ""),
                    "url": item.get("url", ""),
                })
                sources.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                })
        
        return {
            "processed_content": processed,
            "sources": sources,
            "steps_completed": state.get("steps_completed", []) + ["process_results"],
        }

    async def _synthesize_node(self, state: WebResearchAgentState) -> Dict[str, Any]:
        """Synthesize research findings."""
        self.logger.debug("Synthesizing findings")
        
        if not state["processed_content"]:
            response = "I was unable to find relevant information for your query. " \
                      "Please try rephrasing your question or providing more context."
        else:
            content_text = "\n\n".join([
                f"Title: {c['title']}\nContent: {c['content']}"
                for c in state["processed_content"]
            ])
            
            prompt = f"""Based on the following search results, provide a comprehensive answer 
to the user's question. Cite sources when possible.

Question: {state['query']}

Search Results:
{content_text}

Answer:"""
            
            try:
                result = await self.llm.ainvoke([
                    SystemMessage(content=SystemPrompts.WEB_RESEARCH_AGENT),
                    HumanMessage(content=prompt),
                ])
                response = result.content
            except Exception as e:
                self.logger.error(f"Synthesis failed: {e}")
                response = "An error occurred while synthesizing the research findings."
        
        return {
            "response": response,
            "steps_completed": state.get("steps_completed", []) + ["synthesize"],
        }
