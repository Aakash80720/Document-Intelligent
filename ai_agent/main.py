"""
Main entry point for Document Intelligence AI Agent.
Multi-Agent Orchestration System with Advanced RAG using LangGraph and OpenAI.
"""

import asyncio
from typing import Any, Dict, List, Optional

from ai_agent.agents import (
    RetrievalAgent,
    RetrievalAgentConfig,
    AnalysisAgent,
    AnalysisAgentConfig,
    AgentRegistry,
    get_registry,
    register_agent,
)
from ai_agent.config.settings import get_settings, Settings
from ai_agent.core.logger import get_logger
from ai_agent.orchestrator import (
    MultiAgentOrchestrator,
    MultiAgentOrchestratorConfig,
    WorkflowEngine,
    create_rag_workflow,
)
from ai_agent.rag import RAGPipeline, RAGPipelineConfig

logger = get_logger(__name__)


class DocumentIntelligenceSystem:
    """
    Main Document Intelligence System.
    
    Provides a unified interface for:
    - Document indexing and retrieval
    - Multi-agent orchestration
    - Advanced RAG queries
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        auto_register_agents: bool = True,
    ):
        """
        Initialize the Document Intelligence System.
        
        Args:
            settings: Optional settings override
            auto_register_agents: Whether to auto-register default agents
        """
        self.settings = settings or get_settings()
        self.logger = get_logger(__name__)
        self.registry = get_registry()
        
        # Initialize components
        self._retrieval_agent: Optional[RetrievalAgent] = None
        self._analysis_agent: Optional[AnalysisAgent] = None
        self._orchestrator: Optional[MultiAgentOrchestrator] = None
        self._rag_pipeline: Optional[RAGPipeline] = None
        self._workflow_engine: Optional[WorkflowEngine] = None
        
        if auto_register_agents:
            self._register_default_agents()
        
        self.logger.info("Document Intelligence System initialized")

    def _register_default_agents(self) -> None:
        """Register default agents with the registry."""
        # Create and register retrieval agent
        self._retrieval_agent = RetrievalAgent(RetrievalAgentConfig(
            name="retrieval_agent",
            description="Retrieves and answers questions from indexed documents",
        ))
        register_agent(
            self._retrieval_agent,
            capabilities=["retrieval", "question_answering", "search"],
        )
        
        # Create and register analysis agent
        self._analysis_agent = AnalysisAgent(AnalysisAgentConfig(
            name="analysis_agent",
            description="Analyzes documents and extracts insights",
        ))
        register_agent(
            self._analysis_agent,
            capabilities=["analysis", "summarization", "insights"],
        )
        
        self.logger.info("Default agents registered")

    @property
    def retrieval_agent(self) -> RetrievalAgent:
        """Get the retrieval agent."""
        if self._retrieval_agent is None:
            self._retrieval_agent = RetrievalAgent()
        return self._retrieval_agent

    @property
    def orchestrator(self) -> MultiAgentOrchestrator:
        """Get the multi-agent orchestrator."""
        if self._orchestrator is None:
            self._orchestrator = MultiAgentOrchestrator()
        return self._orchestrator

    @property
    def rag_pipeline(self) -> RAGPipeline:
        """Get the RAG pipeline."""
        if self._rag_pipeline is None:
            self._rag_pipeline = RAGPipeline()
        return self._rag_pipeline

    @property
    def workflow_engine(self) -> WorkflowEngine:
        """Get the workflow engine."""
        if self._workflow_engine is None:
            self._workflow_engine = WorkflowEngine()
            self._workflow_engine.register_workflow(create_rag_workflow())
        return self._workflow_engine

    async def index_documents(
        self,
        file_paths: List[str],
        collection_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Index documents into the vector store.
        
        Args:
            file_paths: List of file paths to index
            collection_name: Optional collection name
            
        Returns:
            Indexing results
        """
        self.logger.info(f"Indexing {len(file_paths)} documents")
        return await self.retrieval_agent.index_documents(
            file_paths=file_paths,
            collection_name=collection_name,
        )

    async def query(
        self,
        query: str,
        use_orchestrator: bool = False,
    ) -> Dict[str, Any]:
        """
        Query the document intelligence system.
        
        Args:
            query: The user's query
            use_orchestrator: Whether to use multi-agent orchestration
            
        Returns:
            Query response with answer and sources
        """
        self.logger.info(f"Processing query: {query[:50]}...")
        
        if use_orchestrator:
            result = await self.orchestrator.execute(query)
        else:
            result = await self.retrieval_agent.execute(query)
        
        return {
            "response": result.response,
            "sources": result.sources,
            "metadata": result.metadata,
            "success": result.success,
        }

    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search documents without generating an answer.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        return await self.retrieval_agent.search(query, top_k=top_k)

    async def analyze(
        self,
        content: str,
    ) -> Dict[str, Any]:
        """
        Analyze content and extract insights.
        
        Args:
            content: Content to analyze
            
        Returns:
            Analysis results
        """
        result = await self._analysis_agent.execute({
            "query": "Analyze this content",
            "context": {"content": content},
        })
        
        return {
            "summary": result.metadata.get("summary", ""),
            "insights": result.metadata.get("insights", []),
            "themes": result.metadata.get("themes", []),
            "response": result.response,
        }

    def get_system_status(self) -> Dict[str, Any]:
        """Get the system status."""
        return {
            "settings": {
                "app_name": self.settings.app_name,
                "environment": self.settings.app_env,
                "model": self.settings.openai_model,
            },
            "registry": self.registry.get_statistics(),
            "agents": self.registry.list_agent_names(),
        }


async def main():
    """Main entry point for testing."""
    print("=" * 60)
    print("Document Intelligence System - Multi-Agent RAG")
    print("=" * 60)
    
    # Initialize the system
    system = DocumentIntelligenceSystem()
    
    # Print status
    status = system.get_system_status()
    print(f"\nSystem Status:")
    print(f"  App: {status['settings']['app_name']}")
    print(f"  Environment: {status['settings']['environment']}")
    print(f"  Registered Agents: {', '.join(status['agents'])}")
    
    print("\n" + "=" * 60)
    print("System ready! Use the following methods:")
    print("  - system.index_documents(file_paths)")
    print("  - system.query(question)")
    print("  - system.search(query)")
    print("  - system.analyze(content)")
    print("=" * 60)
    
    # Example usage (uncomment to test):
    # await system.index_documents(["./data/documents/sample.txt"])
    # result = await system.query("What is in the document?")
    # print(result)


if __name__ == "__main__":
    asyncio.run(main())
