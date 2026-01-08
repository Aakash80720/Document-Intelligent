"""
Retrieval Agent - Advanced RAG implementation using LangGraph.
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
    AgentStep,
    BaseAgent,
)
from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.constants import LANGGRAPH_RECURSION_LIMIT
from ai_agent.core.enums import ChunkingStrategy, RetrievalStrategy, TaskStatus
from ai_agent.core.exceptions import AgentError, RAGError
from ai_agent.core.logger import get_logger
from ai_agent.prompts.retrieval_prompts import RetrievalPrompts
from ai_agent.prompts.system_prompts import SystemPrompts
from ai_agent.rag.chunker import ChunkerFactory
from ai_agent.rag.context_builder import ContextBuilderFactory
from ai_agent.rag.document_loader import UniversalDocumentLoader
from ai_agent.rag.embeddings import EmbeddingManager
from ai_agent.rag.query_transformer import MultiQueryTransformer
from ai_agent.rag.reranker import RerankerFactory
from ai_agent.rag.retriever import RetrieverFactory
from ai_agent.rag.vector_store import VectorStoreManager
from ai_agent.schemas.document_schemas import DocumentChunk, RetrievedDocument

logger = get_logger(__name__)


# State definition for the Retrieval Agent
class RetrievalAgentState(TypedDict):
    """State for the Retrieval Agent workflow."""
    
    # Input
    query: str
    session_id: str
    
    # Query processing
    analyzed_query: Dict[str, Any]
    transformed_queries: List[str]
    
    # Retrieval
    retrieved_documents: List[Dict[str, Any]]
    reranked_documents: List[Dict[str, Any]]
    context: str
    
    # Generation
    response: str
    sources: List[Dict[str, Any]]
    follow_up_questions: List[str]
    
    # Metadata
    messages: Annotated[List[BaseMessage], operator.add]
    steps_completed: List[str]
    error: Optional[str]
    confidence_score: float


@dataclass
class RetrievalAgentConfig:
    """Configuration for the Retrieval Agent."""
    
    # Agent settings
    name: str = "retrieval_agent"
    description: str = "An agent specialized in retrieving and synthesizing information from documents"
    
    # LLM settings
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    
    # Retrieval settings
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.SIMILARITY
    top_k: int = 5
    rerank_top_k: int = 3
    score_threshold: float = 0.3
    
    # Query transformation
    use_query_transformation: bool = True
    num_query_variations: int = 3
    
    # Reranking
    use_reranking: bool = True
    reranker_type: str = "llm"
    
    # Context building
    context_builder_type: str = "structured"
    max_context_tokens: int = 4000
    
    # Response settings
    generate_follow_ups: bool = True
    include_citations: bool = True
    
    # Collection
    collection_name: Optional[str] = None


class RetrievalAgent(BaseAgent[RetrievalAgentState]):
    """
    Advanced Retrieval Agent using LangGraph for orchestration.
    
    This agent implements a complete RAG workflow:
    1. Query Analysis - Understand user intent
    2. Query Transformation - Generate multiple query variations
    3. Document Retrieval - Retrieve relevant documents
    4. Reranking - Rerank for better relevance
    5. Context Building - Build structured context
    6. Response Generation - Generate answer with citations
    7. Follow-up Generation - Suggest follow-up questions
    """

    def __init__(self, config: Optional[RetrievalAgentConfig] = None):
        self.retrieval_config = config or RetrievalAgentConfig()
        
        # Create AgentConfig from RetrievalAgentConfig
        agent_config = AgentConfig(
            name=self.retrieval_config.name,
            description=self.retrieval_config.description,
            llm_config=self.retrieval_config.llm_config,
        )
        
        # Initialize RAG components before calling parent __init__
        self._init_rag_components()
        
        # Call parent init (this will call _build_graph)
        super().__init__(agent_config)

    def _init_rag_components(self) -> None:
        """Initialize all RAG components."""
        settings = get_settings()
        
        # Embedding manager
        self.embedding_manager = EmbeddingManager()
        
        # Vector store
        self.vector_store = VectorStoreManager()
        
        # Retriever
        self.retriever = RetrieverFactory.create(
            strategy=self.retrieval_config.retrieval_strategy,
            embedding_manager=self.embedding_manager,
            vector_store=self.vector_store,
            top_k=self.retrieval_config.top_k,
        )
        
        # Query transformer
        if self.retrieval_config.use_query_transformation:
            self.query_transformer = MultiQueryTransformer(
                num_queries=self.retrieval_config.num_query_variations,
            )
        else:
            self.query_transformer = None
        
        # Reranker
        if self.retrieval_config.use_reranking:
            self.reranker = RerankerFactory.create(
                reranker_type=self.retrieval_config.reranker_type,
            )
        else:
            self.reranker = None
        
        # Context builder
        self.context_builder = ContextBuilderFactory.create(
            builder_type=self.retrieval_config.context_builder_type,
        )

    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph state machine for retrieval workflow."""
        
        # Create the graph
        workflow = StateGraph(RetrievalAgentState)
        
        # Add nodes
        workflow.add_node("analyze_query", self._analyze_query_node)
        workflow.add_node("transform_query", self._transform_query_node)
        workflow.add_node("retrieve_documents", self._retrieve_node)
        workflow.add_node("rerank_documents", self._rerank_node)
        workflow.add_node("build_context", self._build_context_node)
        workflow.add_node("generate_response", self._generate_node)
        workflow.add_node("generate_followups", self._followup_node)
        
        # Set entry point
        workflow.set_entry_point("analyze_query")
        
        # Add edges
        workflow.add_edge("analyze_query", "transform_query")
        workflow.add_edge("transform_query", "retrieve_documents")
        workflow.add_edge("retrieve_documents", "rerank_documents")
        workflow.add_edge("rerank_documents", "build_context")
        workflow.add_edge("build_context", "generate_response")
        workflow.add_edge("generate_response", "generate_followups")
        workflow.add_edge("generate_followups", END)
        
        # Compile
        return workflow.compile()

    def _create_initial_state(self, input_data: AgentInput) -> RetrievalAgentState:
        """Create the initial state for the retrieval workflow."""
        return RetrievalAgentState(
            query=input_data.query,
            session_id=input_data.session_id or str(uuid4()),
            analyzed_query={},
            transformed_queries=[],
            retrieved_documents=[],
            reranked_documents=[],
            context="",
            response="",
            sources=[],
            follow_up_questions=[],
            messages=[],
            steps_completed=[],
            error=None,
            confidence_score=0.0,
        )

    def _extract_output(self, final_state: RetrievalAgentState) -> AgentOutput:
        """Extract the output from the final state."""
        return AgentOutput(
            response=final_state["response"],
            sources=final_state["sources"],
            metadata={
                "session_id": final_state["session_id"],
                "steps_completed": final_state["steps_completed"],
                "follow_up_questions": final_state["follow_up_questions"],
                "confidence_score": final_state["confidence_score"],
                "analyzed_query": final_state["analyzed_query"],
                "num_documents_retrieved": len(final_state["retrieved_documents"]),
                "num_documents_after_rerank": len(final_state["reranked_documents"]),
            },
            success=final_state["error"] is None,
            error=final_state["error"],
        )

    async def _analyze_query_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Analyze the user query to understand intent."""
        self.logger.debug("Analyzing query")
        
        query = state["query"]
        
        try:
            prompt = RetrievalPrompts.QUERY_ANALYSIS.format(query=query)
            
            messages = [
                SystemMessage(content="You are a query analysis assistant."),
                HumanMessage(content=prompt),
            ]
            
            response = await self.llm.ainvoke(messages)
            
            # Parse the analysis (simplified - could be more structured)
            analyzed = {
                "original_query": query,
                "analysis": response.content,
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            return {
                "analyzed_query": analyzed,
                "steps_completed": ["analyze_query"],
            }
            
        except Exception as e:
            self.logger.warning(f"Query analysis failed: {e}")
            return {
                "analyzed_query": {"original_query": query},
                "steps_completed": ["analyze_query"],
            }

    async def _transform_query_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Transform the query into multiple variations."""
        self.logger.debug("Transforming query")
        
        query = state["query"]
        
        if self.query_transformer:
            try:
                queries = await self.query_transformer.transform(query)
            except Exception as e:
                self.logger.warning(f"Query transformation failed: {e}")
                queries = [query]
        else:
            queries = [query]
        
        return {
            "transformed_queries": queries,
            "steps_completed": state.get("steps_completed", []) + ["transform_query"],
        }

    async def _retrieve_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Retrieve relevant documents."""
        self.logger.debug("Retrieving documents")
        
        queries = state.get("transformed_queries", [state["query"]])
        all_docs: Dict[str, RetrievedDocument] = {}
        
        for query in queries:
            try:
                docs = await self.retriever.retrieve(
                    query=query,
                    top_k=self.retrieval_config.top_k,
                    collection_name=self.retrieval_config.collection_name,
                )
                
                for doc in docs:
                    doc_id = str(doc.document.id)
                    if doc_id not in all_docs or doc.score > all_docs[doc_id].score:
                        all_docs[doc_id] = doc
                        
            except Exception as e:
                self.logger.warning(f"Retrieval failed for query: {e}")
        
        # Sort by score
        sorted_docs = sorted(all_docs.values(), key=lambda x: x.score, reverse=True)
        
        # Convert to dict for state storage
        retrieved = [
            {
                "id": str(doc.document.id),
                "content": doc.document.content,
                "score": doc.score,
                "rank": i + 1,
                "metadata": doc.document.metadata,
            }
            for i, doc in enumerate(sorted_docs[:self.retrieval_config.top_k])
        ]
        
        self.logger.info(f"Retrieved {len(retrieved)} documents")
        
        return {
            "retrieved_documents": retrieved,
            "steps_completed": state.get("steps_completed", []) + ["retrieve_documents"],
        }

    async def _rerank_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Rerank retrieved documents."""
        self.logger.debug("Reranking documents")
        
        retrieved = state.get("retrieved_documents", [])
        
        if not retrieved:
            return {
                "reranked_documents": [],
                "steps_completed": state.get("steps_completed", []) + ["rerank_documents"],
            }
        
        if self.reranker:
            try:
                # Convert back to RetrievedDocument objects
                docs = [
                    RetrievedDocument(
                        document=DocumentChunk(
                            id=doc["id"],
                            document_id=doc.get("metadata", {}).get("document_id", doc["id"]),
                            content=doc["content"],
                            chunk_index=doc.get("metadata", {}).get("chunk_index", 0),
                            metadata=doc.get("metadata", {}),
                        ),
                        score=doc["score"],
                        rank=doc["rank"],
                    )
                    for doc in retrieved
                ]
                
                reranked = await self.reranker.rerank(
                    query=state["query"],
                    documents=docs,
                    top_k=self.retrieval_config.rerank_top_k,
                )
                
                reranked_dicts = [
                    {
                        "id": str(doc.document.id),
                        "content": doc.document.content,
                        "score": doc.score,
                        "rank": doc.rank,
                        "metadata": doc.document.metadata,
                    }
                    for doc in reranked
                ]
                
            except Exception as e:
                self.logger.warning(f"Reranking failed: {e}")
                reranked_dicts = retrieved[:self.retrieval_config.rerank_top_k]
        else:
            reranked_dicts = retrieved[:self.retrieval_config.rerank_top_k]
        
        return {
            "reranked_documents": reranked_dicts,
            "steps_completed": state.get("steps_completed", []) + ["rerank_documents"],
        }

    async def _build_context_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Build context from reranked documents."""
        self.logger.debug("Building context")
        
        reranked = state.get("reranked_documents", [])
        
        if not reranked:
            return {
                "context": "No relevant documents found.",
                "sources": [],
                "confidence_score": 0.0,
                "steps_completed": state.get("steps_completed", []) + ["build_context"],
            }
        
        # Convert to RetrievedDocument objects
        docs = [
            RetrievedDocument(
                document=DocumentChunk(
                    id=doc["id"],
                    document_id=doc.get("metadata", {}).get("document_id", doc["id"]),
                    content=doc["content"],
                    chunk_index=doc.get("metadata", {}).get("chunk_index", 0),
                    metadata=doc.get("metadata", {}),
                ),
                score=doc["score"],
                rank=doc["rank"],
            )
            for doc in reranked
        ]
        
        context = self.context_builder.build(
            query=state["query"],
            documents=docs,
            max_tokens=self.retrieval_config.max_context_tokens,
        )
        
        sources = [
            {
                "id": str(doc.document.id),
                "content": doc.document.content[:200] + "..." if len(doc.document.content) > 200 else doc.document.content,
                "score": doc.score,
                "source": doc.document.metadata.get("source", "Unknown"),
                "filename": doc.document.metadata.get("filename", "Unknown"),
            }
            for doc in docs
        ]
        
        # Calculate confidence score based on average retrieval scores
        avg_score = sum(doc.score for doc in docs) / len(docs) if docs else 0.0
        
        return {
            "context": context,
            "sources": sources,
            "confidence_score": avg_score,
            "steps_completed": state.get("steps_completed", []) + ["build_context"],
        }

    async def _generate_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Generate response using LLM."""
        self.logger.debug("Generating response")
        
        context = state.get("context", "")
        query = state["query"]
        
        # Build the prompt
        system_prompt = SystemPrompts.RETRIEVAL_AGENT
        
        user_prompt = RetrievalPrompts.ANSWER_SYNTHESIS.format(
            question=query,
            documents=context,
        )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        
        try:
            response = await self.llm.ainvoke(messages)
            response_text = response.content
            
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            response_text = "I apologize, but I encountered an error generating a response. Please try again."
        
        return {
            "response": response_text,
            "messages": messages + [AIMessage(content=response_text)],
            "steps_completed": state.get("steps_completed", []) + ["generate_response"],
        }

    async def _followup_node(self, state: RetrievalAgentState) -> Dict[str, Any]:
        """Generate follow-up questions."""
        self.logger.debug("Generating follow-up questions")
        
        if not self.retrieval_config.generate_follow_ups:
            return {
                "follow_up_questions": [],
                "steps_completed": state.get("steps_completed", []) + ["generate_followups"],
            }
        
        try:
            prompt = RetrievalPrompts.FOLLOW_UP_GENERATION.format(
                question=state["query"],
                answer=state["response"],
            )
            
            messages = [
                SystemMessage(content="You are a helpful assistant that generates follow-up questions."),
                HumanMessage(content=prompt),
            ]
            
            response = await self.llm.ainvoke(messages)
            
            # Parse follow-up questions (one per line)
            follow_ups = [
                q.strip().lstrip("0123456789.-) ")
                for q in response.content.strip().split("\n")
                if q.strip()
            ][:3]  # Limit to 3 questions
            
        except Exception as e:
            self.logger.warning(f"Follow-up generation failed: {e}")
            follow_ups = []
        
        return {
            "follow_up_questions": follow_ups,
            "steps_completed": state.get("steps_completed", []) + ["generate_followups"],
        }

    async def index_documents(
        self,
        file_paths: List[str],
        collection_name: Optional[str] = None,
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> Dict[str, Any]:
        """
        Index documents into the vector store.
        
        Args:
            file_paths: List of file paths to index
            collection_name: Optional collection name
            chunking_strategy: Strategy for chunking documents
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            
        Returns:
            Dict with indexing results
        """
        self.logger.info(f"Indexing {len(file_paths)} documents")
        
        loader = UniversalDocumentLoader()
        chunker = ChunkerFactory.create(
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        all_chunks = []
        failed_files = []
        
        for file_path in file_paths:
            try:
                documents = await loader.load(file_path)
                
                for doc in documents:
                    chunks = chunker.chunk_document(doc)
                    all_chunks.extend(chunks)
                    
            except Exception as e:
                self.logger.warning(f"Failed to process {file_path}: {e}")
                failed_files.append({"file": file_path, "error": str(e)})
        
        if not all_chunks:
            return {
                "indexed": 0,
                "error": "No chunks created",
                "failed_files": failed_files,
            }
        
        # Generate embeddings
        chunk_texts = [chunk.content for chunk in all_chunks]
        embeddings = await self.embedding_manager.embed_texts(chunk_texts)
        
        # Store in vector store
        target_collection = collection_name or self.retrieval_config.collection_name
        store = self.vector_store.get_store(target_collection)
        ids = await store.add_chunks(all_chunks, embeddings)
        
        self.logger.info(f"Indexed {len(ids)} chunks")
        
        return {
            "indexed": len(ids),
            "chunk_ids": ids,
            "collection": target_collection or get_settings().chroma_collection_name,
            "failed_files": failed_files,
        }

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform a simple search without full RAG pipeline.
        
        Args:
            query: Search query
            top_k: Number of results
            collection_name: Optional collection name
            
        Returns:
            List of search results
        """
        k = top_k or self.retrieval_config.top_k
        
        docs = await self.retriever.retrieve(
            query=query,
            top_k=k,
            collection_name=collection_name or self.retrieval_config.collection_name,
        )
        
        return [
            {
                "id": str(doc.document.id),
                "content": doc.document.content,
                "score": doc.score,
                "rank": doc.rank,
                "metadata": doc.document.metadata,
            }
            for doc in docs
        ]
