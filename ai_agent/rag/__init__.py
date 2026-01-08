"""
RAG module - Retrieval Augmented Generation components.
"""

from ai_agent.rag.document_loader import (
    BaseDocumentLoader,
    TextDocumentLoader,
    PDFDocumentLoader,
    DocxDocumentLoader,
    HTMLDocumentLoader,
    CSVDocumentLoader,
    DocumentLoaderFactory,
    UniversalDocumentLoader,
)
from ai_agent.rag.chunker import (
    BaseChunker,
    RecursiveCharacterChunker,
    SentenceChunker,
    SemanticChunker,
    ChunkerFactory,
)
from ai_agent.rag.embeddings import (
    OpenAIEmbedding,
    CachedEmbedding,
    EmbeddingManager,
)
from ai_agent.rag.vector_store import (
    ChromaVectorStore,
    VectorStoreManager,
)
from ai_agent.rag.query_transformer import (
    BaseQueryTransformer,
    MultiQueryTransformer,
    HyDETransformer,
    StepBackTransformer,
    DecompositionTransformer,
    QueryTransformerPipeline,
)
from ai_agent.rag.retriever import (
    BaseRetriever,
    SimpleRetriever,
    MultiQueryRetriever,
    HybridRetriever,
    MMRRetriever,
    RetrieverFactory,
)
from ai_agent.rag.reranker import (
    BaseReranker,
    LLMReranker,
    ListwiseReranker,
    CohereReranker,
    RerankerFactory,
)
from ai_agent.rag.context_builder import (
    BaseContextBuilder,
    SimpleContextBuilder,
    StructuredContextBuilder,
    CompressedContextBuilder,
    ContextBuilderFactory,
)
from ai_agent.rag.rag_pipeline import (
    RAGState,
    RAGPipelineConfig,
    RAGPipeline,
)

__all__ = [
    # Document Loaders
    "BaseDocumentLoader",
    "TextDocumentLoader",
    "PDFDocumentLoader",
    "DocxDocumentLoader",
    "HTMLDocumentLoader",
    "CSVDocumentLoader",
    "DocumentLoaderFactory",
    "UniversalDocumentLoader",
    # Chunkers
    "BaseChunker",
    "RecursiveCharacterChunker",
    "SentenceChunker",
    "SemanticChunker",
    "ChunkerFactory",
    # Embeddings
    "OpenAIEmbedding",
    "CachedEmbedding",
    "EmbeddingManager",
    # Vector Store
    "ChromaVectorStore",
    "VectorStoreManager",
    # Query Transformers
    "BaseQueryTransformer",
    "MultiQueryTransformer",
    "HyDETransformer",
    "StepBackTransformer",
    "DecompositionTransformer",
    "QueryTransformerPipeline",
    # Retrievers
    "BaseRetriever",
    "SimpleRetriever",
    "MultiQueryRetriever",
    "HybridRetriever",
    "MMRRetriever",
    "RetrieverFactory",
    # Rerankers
    "BaseReranker",
    "LLMReranker",
    "ListwiseReranker",
    "CohereReranker",
    "RerankerFactory",
    # Context Builders
    "BaseContextBuilder",
    "SimpleContextBuilder",
    "StructuredContextBuilder",
    "CompressedContextBuilder",
    "ContextBuilderFactory",
    # Pipeline
    "RAGState",
    "RAGPipelineConfig",
    "RAGPipeline",
]
