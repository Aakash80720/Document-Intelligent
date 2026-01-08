"""
Retriever - Base and advanced retrieval strategies.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ai_agent.core.enums import RetrievalStrategy
from ai_agent.core.exceptions import RetrievalError
from ai_agent.core.interfaces import IRetriever
from ai_agent.core.logger import get_logger
from ai_agent.rag.embeddings import EmbeddingManager
from ai_agent.rag.query_transformer import (
    BaseQueryTransformer,
    MultiQueryTransformer,
    QueryTransformerPipeline,
)
from ai_agent.rag.vector_store import VectorStoreManager
from ai_agent.schemas.document_schemas import RetrievedDocument

logger = get_logger(__name__)


class BaseRetriever(IRetriever, ABC):
    """Abstract base class for retrievers."""

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
    ):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store
        self.top_k = top_k
        self.logger = get_logger(__name__)

    @abstractmethod
    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedDocument]:
        """Retrieve relevant documents for a query."""
        pass


class SimpleRetriever(BaseRetriever):
    """Simple similarity-based retriever."""

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection_name: Optional[str] = None,
        score_threshold: float = 0.0,
    ) -> List[RetrievedDocument]:
        """Retrieve documents using simple similarity search."""
        try:
            k = top_k or self.top_k

            # Generate query embedding
            query_embedding = await self.embedding_manager.embed_query(query)

            # Search vector store
            results = await self.vector_store.search(
                query_embedding=query_embedding,
                top_k=k,
                collection_name=collection_name,
                score_threshold=score_threshold,
            )

            self.logger.info(f"Retrieved {len(results)} documents for query")
            return results

        except Exception as e:
            self.logger.error(f"Retrieval failed: {e}", exc_info=True)
            raise RetrievalError(query, str(e))


class MultiQueryRetriever(BaseRetriever):
    """
    Multi-query retriever that generates multiple query versions
    and combines their results.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
        num_queries: int = 3,
    ):
        super().__init__(embedding_manager, vector_store, top_k)
        self.query_transformer = MultiQueryTransformer(num_queries=num_queries)

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection_name: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        """Retrieve using multiple query versions."""
        try:
            k = top_k or self.top_k

            # Generate multiple queries
            queries = await self.query_transformer.transform(query)
            self.logger.debug(f"Generated {len(queries)} query versions")

            # Retrieve for each query
            all_results: Dict[str, RetrievedDocument] = {}

            for q in queries:
                query_embedding = await self.embedding_manager.embed_query(q)
                results = await self.vector_store.search(
                    query_embedding=query_embedding,
                    top_k=k,
                    collection_name=collection_name,
                )

                for doc in results:
                    doc_id = str(doc.document.id)
                    if doc_id not in all_results or doc.score > all_results[doc_id].score:
                        all_results[doc_id] = doc

            # Sort by score and return top k
            sorted_results = sorted(all_results.values(), key=lambda x: x.score, reverse=True)
            final_results = sorted_results[:k]

            # Re-assign ranks
            for i, doc in enumerate(final_results, 1):
                doc.rank = i

            self.logger.info(f"Multi-query retrieved {len(final_results)} unique documents")
            return final_results

        except Exception as e:
            self.logger.error(f"Multi-query retrieval failed: {e}", exc_info=True)
            raise RetrievalError(query, str(e))


class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever combining semantic and keyword search.
    Uses Reciprocal Rank Fusion (RRF) to combine results.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
        rrf_k: int = 60,
        semantic_weight: float = 0.7,
    ):
        super().__init__(embedding_manager, vector_store, top_k)
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.keyword_weight = 1 - semantic_weight

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection_name: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        """Retrieve using hybrid search with RRF."""
        try:
            k = top_k or self.top_k

            # Semantic search
            query_embedding = await self.embedding_manager.embed_query(query)
            semantic_results = await self.vector_store.search(
                query_embedding=query_embedding,
                top_k=k * 2,  # Get more for fusion
                collection_name=collection_name,
            )

            # For keyword search, we'd need BM25 or similar
            # For now, using semantic results only
            # In production, integrate with Elasticsearch or similar

            # Apply RRF scoring
            doc_scores: Dict[str, float] = {}
            doc_map: Dict[str, RetrievedDocument] = {}

            for rank, doc in enumerate(semantic_results, 1):
                doc_id = str(doc.document.id)
                rrf_score = self.semantic_weight / (self.rrf_k + rank)
                doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
                doc_map[doc_id] = doc

            # Sort by RRF score
            sorted_ids = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
            results = []

            for rank, doc_id in enumerate(sorted_ids[:k], 1):
                doc = doc_map[doc_id]
                doc.score = doc_scores[doc_id]
                doc.rank = rank
                results.append(doc)

            self.logger.info(f"Hybrid search retrieved {len(results)} documents")
            return results

        except Exception as e:
            self.logger.error(f"Hybrid retrieval failed: {e}", exc_info=True)
            raise RetrievalError(query, str(e))


class MMRRetriever(BaseRetriever):
    """
    Maximum Marginal Relevance (MMR) retriever.
    Balances relevance with diversity in results.
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
        lambda_mult: float = 0.5,
        fetch_k: int = 20,
    ):
        super().__init__(embedding_manager, vector_store, top_k)
        self.lambda_mult = lambda_mult
        self.fetch_k = fetch_k

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        collection_name: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        """Retrieve using MMR for diversity."""
        try:
            import numpy as np

            k = top_k or self.top_k

            # Get initial candidates
            query_embedding = await self.embedding_manager.embed_query(query)
            candidates = await self.vector_store.search(
                query_embedding=query_embedding,
                top_k=self.fetch_k,
                collection_name=collection_name,
            )

            if not candidates:
                return []

            # Get embeddings for candidates
            candidate_texts = [c.document.content for c in candidates]
            candidate_embeddings = await self.embedding_manager.embed_texts(candidate_texts)

            # MMR selection
            query_emb = np.array(query_embedding)
            selected_indices = []
            remaining_indices = list(range(len(candidates)))

            while len(selected_indices) < k and remaining_indices:
                best_score = -float("inf")
                best_idx = -1

                for idx in remaining_indices:
                    # Relevance to query
                    relevance = np.dot(query_emb, np.array(candidate_embeddings[idx]))

                    # Max similarity to already selected
                    max_sim = 0
                    if selected_indices:
                        for sel_idx in selected_indices:
                            sim = np.dot(
                                np.array(candidate_embeddings[idx]),
                                np.array(candidate_embeddings[sel_idx]),
                            )
                            max_sim = max(max_sim, sim)

                    # MMR score
                    mmr_score = self.lambda_mult * relevance - (1 - self.lambda_mult) * max_sim

                    if mmr_score > best_score:
                        best_score = mmr_score
                        best_idx = idx

                if best_idx >= 0:
                    selected_indices.append(best_idx)
                    remaining_indices.remove(best_idx)

            # Build results
            results = []
            for rank, idx in enumerate(selected_indices, 1):
                doc = candidates[idx]
                doc.rank = rank
                results.append(doc)

            self.logger.info(f"MMR retrieved {len(results)} diverse documents")
            return results

        except Exception as e:
            self.logger.error(f"MMR retrieval failed: {e}", exc_info=True)
            raise RetrievalError(query, str(e))


class RetrieverFactory:
    """Factory for creating retrievers."""

    @staticmethod
    def create(
        strategy: RetrievalStrategy,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager,
        top_k: int = 5,
        **kwargs,
    ) -> BaseRetriever:
        """Create a retriever with the specified strategy."""
        if strategy == RetrievalStrategy.SIMILARITY:
            return SimpleRetriever(embedding_manager, vector_store, top_k)
        elif strategy == RetrievalStrategy.MULTI_QUERY:
            return MultiQueryRetriever(embedding_manager, vector_store, top_k, **kwargs)
        elif strategy == RetrievalStrategy.HYBRID:
            return HybridRetriever(embedding_manager, vector_store, top_k, **kwargs)
        elif strategy == RetrievalStrategy.MMR:
            return MMRRetriever(embedding_manager, vector_store, top_k, **kwargs)
        else:
            return SimpleRetriever(embedding_manager, vector_store, top_k)
