"""
Analysis Agent - Document analysis and insights extraction.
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
from ai_agent.core.enums import TaskStatus
from ai_agent.core.logger import get_logger
from ai_agent.prompts.system_prompts import SystemPrompts

logger = get_logger(__name__)


class AnalysisAgentState(TypedDict):
    """State for the Analysis Agent workflow."""
    
    # Input
    query: str
    content: str
    session_id: str
    
    # Analysis stages
    content_summary: str
    key_insights: List[str]
    entities: List[Dict[str, Any]]
    themes: List[str]
    sentiment: Dict[str, Any]
    
    # Output
    response: str
    analysis_report: Dict[str, Any]
    
    # Metadata
    messages: Annotated[List[BaseMessage], operator.add]
    steps_completed: List[str]
    error: Optional[str]


@dataclass
class AnalysisAgentConfig:
    """Configuration for the Analysis Agent."""
    
    name: str = "analysis_agent"
    description: str = "An agent specialized in analyzing documents and extracting insights"
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    
    # Analysis settings
    extract_entities: bool = True
    extract_themes: bool = True
    analyze_sentiment: bool = True
    generate_summary: bool = True
    max_summary_length: int = 500


class AnalysisAgent(BaseAgent[AnalysisAgentState]):
    """
    Document Analysis Agent using LangGraph.
    
    Capabilities:
    - Content summarization
    - Key insight extraction
    - Entity recognition
    - Theme identification
    - Sentiment analysis
    """

    def __init__(self, config: Optional[AnalysisAgentConfig] = None):
        self.analysis_config = config or AnalysisAgentConfig()
        
        agent_config = AgentConfig(
            name=self.analysis_config.name,
            description=self.analysis_config.description,
            llm_config=self.analysis_config.llm_config,
        )
        
        super().__init__(agent_config)

    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph state machine."""
        workflow = StateGraph(AnalysisAgentState)
        
        # Add nodes
        workflow.add_node("summarize", self._summarize_node)
        workflow.add_node("extract_insights", self._extract_insights_node)
        workflow.add_node("identify_themes", self._identify_themes_node)
        workflow.add_node("generate_report", self._generate_report_node)
        
        # Set entry point
        workflow.set_entry_point("summarize")
        
        # Add edges
        workflow.add_edge("summarize", "extract_insights")
        workflow.add_edge("extract_insights", "identify_themes")
        workflow.add_edge("identify_themes", "generate_report")
        workflow.add_edge("generate_report", END)
        
        return workflow.compile()

    def _create_initial_state(self, input_data: AgentInput) -> AnalysisAgentState:
        """Create the initial state."""
        content = input_data.context.get("content", "") if input_data.context else ""
        
        return AnalysisAgentState(
            query=input_data.query,
            content=content or input_data.query,
            session_id=input_data.session_id or str(uuid4()),
            content_summary="",
            key_insights=[],
            entities=[],
            themes=[],
            sentiment={},
            response="",
            analysis_report={},
            messages=[],
            steps_completed=[],
            error=None,
        )

    def _extract_output(self, final_state: AnalysisAgentState) -> AgentOutput:
        """Extract the output from the final state."""
        return AgentOutput(
            response=final_state["response"],
            sources=[],
            metadata={
                "session_id": final_state["session_id"],
                "analysis_report": final_state["analysis_report"],
                "summary": final_state["content_summary"],
                "insights": final_state["key_insights"],
                "themes": final_state["themes"],
            },
            success=final_state["error"] is None,
            error=final_state["error"],
        )

    async def _summarize_node(self, state: AnalysisAgentState) -> Dict[str, Any]:
        """Summarize the content."""
        self.logger.debug("Summarizing content")
        
        if not self.analysis_config.generate_summary:
            return {
                "content_summary": "",
                "steps_completed": ["summarize"],
            }
        
        prompt = f"""Summarize the following content concisely in {self.analysis_config.max_summary_length} characters or less:

Content:
{state['content'][:5000]}

Summary:"""
        
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            summary = response.content.strip()
        except Exception as e:
            self.logger.warning(f"Summarization failed: {e}")
            summary = ""
        
        return {
            "content_summary": summary,
            "steps_completed": ["summarize"],
        }

    async def _extract_insights_node(self, state: AnalysisAgentState) -> Dict[str, Any]:
        """Extract key insights."""
        self.logger.debug("Extracting insights")
        
        prompt = f"""Extract 3-5 key insights from the following content. 
Focus on the most important and actionable information.

Content:
{state['content'][:5000]}

List the key insights, one per line:"""
        
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            insights = [
                line.strip().lstrip("0123456789.-) ")
                for line in response.content.strip().split("\n")
                if line.strip()
            ][:5]
        except Exception as e:
            self.logger.warning(f"Insight extraction failed: {e}")
            insights = []
        
        return {
            "key_insights": insights,
            "steps_completed": state.get("steps_completed", []) + ["extract_insights"],
        }

    async def _identify_themes_node(self, state: AnalysisAgentState) -> Dict[str, Any]:
        """Identify main themes."""
        self.logger.debug("Identifying themes")
        
        if not self.analysis_config.extract_themes:
            return {
                "themes": [],
                "steps_completed": state.get("steps_completed", []) + ["identify_themes"],
            }
        
        prompt = f"""Identify the main themes or topics discussed in the following content.
List 3-5 themes, one per line.

Content:
{state['content'][:5000]}

Themes:"""
        
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            themes = [
                line.strip().lstrip("0123456789.-) ")
                for line in response.content.strip().split("\n")
                if line.strip()
            ][:5]
        except Exception as e:
            self.logger.warning(f"Theme identification failed: {e}")
            themes = []
        
        return {
            "themes": themes,
            "steps_completed": state.get("steps_completed", []) + ["identify_themes"],
        }

    async def _generate_report_node(self, state: AnalysisAgentState) -> Dict[str, Any]:
        """Generate the final analysis report."""
        self.logger.debug("Generating report")
        
        report = {
            "summary": state["content_summary"],
            "insights": state["key_insights"],
            "themes": state["themes"],
            "generated_at": datetime.utcnow().isoformat(),
        }
        
        response_parts = []
        
        if state["content_summary"]:
            response_parts.append(f"**Summary:**\n{state['content_summary']}")
        
        if state["key_insights"]:
            insights_text = "\n".join(f"- {i}" for i in state["key_insights"])
            response_parts.append(f"**Key Insights:**\n{insights_text}")
        
        if state["themes"]:
            themes_text = ", ".join(state["themes"])
            response_parts.append(f"**Main Themes:** {themes_text}")
        
        response = "\n\n".join(response_parts) if response_parts else "Analysis complete but no significant findings."
        
        return {
            "response": response,
            "analysis_report": report,
            "steps_completed": state.get("steps_completed", []) + ["generate_report"],
        }
