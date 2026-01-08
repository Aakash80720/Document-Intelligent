"""
RAG Pipeline - End-to-end RAG pipeline using LangGraph.
"""

import operator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.constants import LANGGRAPH_RECURSION_LIMIT
from ai_agent.core.enums import ChunkingStrategy, RetrievalStrategy
from ai_agent.core.exceptions import RAGError
from ai_agent.core.logger import get_logger
from ai_agent.rag.chunker import ChunkerFactory
from ai_agent.rag.context_builder import ContextBuilderFactory, BaseContextBuilder
from ai_agent.rag.document_loader import UniversalDocumentLoader
from ai_agent.rag.embeddings import EmbeddingManager
from ai_agent.rag.query_transformer import MultiQueryTransformer
from ai_agent.rag.reranker import RerankerFactory, BaseReranker
from ai_agent.rag.retriever import RetrieverFactory, BaseRetriever
from ai_agent.rag.vector_store import VectorStoreManager
from ai_agent.schemas.document_schemas import Document, DocumentChunk, RetrievedDocument

logger = get_logger(__name__)


# LangGraph State Definition
class RAGState(TypedDict):
    """State for the RAG pipeline."""
    
    # Input
    query: str
    session_id: str
    
    # Processing
    transformed_queries: List[str]
    retrieved_documents: List[Dict[str, Any]]
    reranked_documents: List[Dict[str, Any]]
    context: str
    
    # Output
    response: str
    sources: List[Dict[str, Any]]
    
    # Metadata
    messages: Annotated[List[BaseMessage], operator.add]
    error: Optional[str]
    steps_completed: List[str]


@dataclass
class RAGPipelineConfig:
    """Configuration for the RAG pipeline."""
    
    # Retrieval settings
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.SIMILARITY
    top_k: int = 5
    rerank_top_k: int = 3
    score_threshold: float = 0.5
    
    # Query transformation
    use_query_expansion: bool = True
    num_query_variations: int = 3
    
    # Reranking
    use_reranking: bool = True
    reranker_type: str = "llm"
    
    # Context building
    context_builder_type: str = "structured"
    max_context_tokens: int = 4000
    
    # LLM settings
    llm_config: LLMConfig = field(default_factory=lambda: DEFAULT_LLM_CONFIG)
    
    # Collection
    collection_name: Optional[str] = None


class RAGPipeline:
    """
    Advanced RAG Pipeline using LangGraph for orchestration.
    
    Pipeline stages:
    1. Query Transformation (optional)
    2. Document Retrieval
    3. Reranking (optional)
    4. Context Building
    5. Response Generation
    """

    SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context.

Guidelines:
1. Base your answers primarily on the provided context
2. If the context doesn't contain enough information, acknowledge this
3. Be concise but comprehensive
4. Cite sources when possible
5. If you're uncertain, express your uncertainty

Context:
{context}"""

    def __init__(self, config: Optional[RAGPipelineConfig] = None):
        self.config = config or RAGPipelineConfig()
        self.settings = get_settings()
        self.logger = get_logger(__name__)
        
        # Initialize components
        self._init_components()
        
        # Build the graph
        self.graph = self._build_graph()

    def _init_components(self) -> None:
        """Initialize all RAG components."""
        # Embedding manager
        self.embedding_manager = EmbeddingManager()
        
        # Vector store
        self.vector_store = VectorStoreManager()
        
        # Retriever
        self.retriever = RetrieverFactory.create(
            strategy=self.config.retrieval_strategy,
            embedding_manager=self.embedding_manager,
            vector_store=self.vector_store,
            top_k=self.config.top_k,
        )
        
        # Query transformer
        if self.config.use_query_expansion:
            self.query_transformer = MultiQueryTransformer(
                num_queries=self.config.num_query_variations,
            )
        else:
            self.query_transformer = None
        
        # Reranker
        if self.config.use_reranking:
            self.reranker = RerankerFactory.create(
                reranker_type=self.config.reranker_type,
            )
        else:
            self.reranker = None
        
        # Context builder
        self.context_builder = ContextBuilderFactory.create(
            builder_type=self.config.context_builder_type,
        )
        
        # LLM
        self.llm = ChatOpenAI(
            model=self.config.llm_config.model,
            temperature=self.config.llm_config.temperature,
            max_tokens=self.config.llm_config.max_tokens,
            api_key=self.settings.openai_api_key,
        )

    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph state machine."""
        
        # Create the graph
        workflow = StateGraph(RAGState)
        
        # Add nodes
        workflow.add_node("transform_query", self._transform_query_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("rerank", self._rerank_node)
        workflow.add_node("build_context", self._build_context_node)
        workflow.add_node("generate", self._generate_node)
        
        # Set entry point
        workflow.set_entry_point("transform_query")
        
        # Add edges
        workflow.add_edge("transform_query", "retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "build_context")
        workflow.add_edge("build_context", "generate")
        workflow.add_edge("generate", END)
        
        # Compile
        return workflow.compile()

    async def _transform_query_node(self, state: RAGState) -> Dict[str, Any]:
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
            "steps_completed": ["transform_query"],
        }

    async def _retrieve_node(self, state: RAGState) -> Dict[str, Any]:
        """Retrieve relevant documents."""
        self.logger.debug("Retrieving documents")
        
        queries = state.get("transformed_queries", [state["query"]])
        all_docs: Dict[str, RetrievedDocument] = {}
        
        for query in queries:
            try:
                docs = await self.retriever.retrieve(
                    query=query,
                    top_k=self.config.top_k,
                    collection_name=self.config.collection_name,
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
            for i, doc in enumerate(sorted_docs[:self.config.top_k])
        ]
        
        self.logger.info(f"Retrieved {len(retrieved)} documents")
        
        return {
            "retrieved_documents": retrieved,
            "steps_completed": state.get("steps_completed", []) + ["retrieve"],
        }

    async def _rerank_node(self, state: RAGState) -> Dict[str, Any]:
        """Rerank retrieved documents."""
        self.logger.debug("Reranking documents")
        
        retrieved = state.get("retrieved_documents", [])
        
        if not retrieved:
            return {
                "reranked_documents": [],
                "steps_completed": state.get("steps_completed", []) + ["rerank"],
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
                    top_k=self.config.rerank_top_k,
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
                reranked_dicts = retrieved[:self.config.rerank_top_k]
        else:
            reranked_dicts = retrieved[:self.config.rerank_top_k]
        
        return {
            "reranked_documents": reranked_dicts,
            "steps_completed": state.get("steps_completed", []) + ["rerank"],
        }

    async def _build_context_node(self, state: RAGState) -> Dict[str, Any]:
        """Build context from reranked documents."""
        self.logger.debug("Building context")
        
        reranked = state.get("reranked_documents", [])
        
        if not reranked:
            return {
                "context": "No relevant documents found.",
                "sources": [],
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
            max_tokens=self.config.max_context_tokens,
        )
        
        sources = [
            {
                "id": str(doc.document.id),
                "content": doc.document.content[:200] + "...",
                "score": doc.score,
                "source": doc.document.metadata.get("source", "Unknown"),
            }
            for doc in docs
        ]
        
        return {
            "context": context,
            "sources": sources,
            "steps_completed": state.get("steps_completed", []) + ["build_context"],
        }

    async def _generate_node(self, state: RAGState) -> Dict[str, Any]:
        """Generate response using LLM."""
        self.logger.debug("Generating response")
        
        context = state.get("context", "")
        query = state["query"]
        
        system_prompt = self.SYSTEM_PROMPT.format(context=context)
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ]
        
        try:
            response = await self.llm.ainvoke(messages)
            response_text = response.content
            
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            response_text = "I apologize, but I encountered an error generating a response."
        
        return {
            "response": response_text,
            "messages": messages + [AIMessage(content=response_text)],
            "steps_completed": state.get("steps_completed", []) + ["generate"],
        }

    async def run(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the RAG pipeline."""
        self.logger.info(f"Running RAG pipeline for query: {query[:50]}...")
        
        initial_state: RAGState = {
            "query": query,
            "session_id": session_id or str(uuid4()),
            "transformed_queries": [],
            "retrieved_documents": [],
            "reranked_documents": [],
            "context": "",
            "response": "",
            "sources": [],
            "messages": [],
            "error": None,
            "steps_completed": [],
        }
        
        try:
            result = await self.graph.ainvoke(
                initial_state,
                config={"recursion_limit": LANGGRAPH_RECURSION_LIMIT},
            )
            
            return {
                "response": result["response"],
                "sources": result["sources"],
                "session_id": result["session_id"],
                "steps_completed": result["steps_completed"],
            }
            
        except Exception as e:
            self.logger.error(f"RAG pipeline failed: {e}", exc_info=True)
            raise RAGError(f"Pipeline execution failed: {str(e)}")

    async def index_documents(
        self,
        file_paths: List[str],
        collection_name: Optional[str] = None,
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> Dict[str, Any]:
        """Index documents into the vector store."""
        self.logger.info(f"Indexing {len(file_paths)} documents")
        
        loader = UniversalDocumentLoader()
        chunker = ChunkerFactory.create(
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        all_chunks = []
        
        for file_path in file_paths:
            try:
                documents = await loader.load(file_path)
                
                for doc in documents:
                    chunks = chunker.chunk_document(doc)
                    all_chunks.extend(chunks)
                    
            except Exception as e:
                self.logger.warning(f"Failed to process {file_path}: {e}")
        
        if not all_chunks:
            return {"indexed": 0, "error": "No chunks created"}
        
        # Generate embeddings
        chunk_texts = [chunk.content for chunk in all_chunks]
        embeddings = await self.embedding_manager.embed_texts(chunk_texts)
        
        # Store in vector store
        store = self.vector_store.get_store(collection_name)
        ids = await store.add_chunks(all_chunks, embeddings)
        
        self.logger.info(f"Indexed {len(ids)} chunks")
        
        return {
            "indexed": len(ids),
            "chunk_ids": ids,
            "collection": collection_name or self.settings.chroma_collection_name,
        }
