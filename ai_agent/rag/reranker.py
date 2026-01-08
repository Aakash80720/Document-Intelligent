"""
Reranker - Rerank retrieved documents using LLM or cross-encoder.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from openai import AsyncOpenAI

from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.interfaces import IReranker
from ai_agent.core.logger import get_logger
from ai_agent.schemas.document_schemas import RetrievedDocument

logger = get_logger(__name__)


class BaseReranker(IReranker, ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: int = 3,
    ) -> List[RetrievedDocument]:
        """Rerank documents based on relevance to query."""
        pass


class LLMReranker(BaseReranker):
    """
    LLM-based reranker using OpenAI.
    Uses the LLM to score document relevance.
    """

    SCORING_PROMPT = """You are a relevance scoring assistant. Given a query and a document, 
rate how relevant the document is to answering the query on a scale of 0 to 10.

Query: {query}

Document:
{document}

Provide only a single number between 0 and 10, where:
- 0 means completely irrelevant
- 5 means somewhat relevant
- 10 means perfectly relevant and directly answers the query

Score:"""

    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        self.logger = get_logger(__name__)

    async def _score_document(self, query: str, document: str) -> float:
        """Score a single document."""
        try:
            prompt = self.SCORING_PROMPT.format(
                query=query,
                document=document[:2000],  # Truncate long documents
            )

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )

            score_text = response.choices[0].message.content.strip()
            score = float(score_text)
            return min(max(score / 10.0, 0.0), 1.0)  # Normalize to 0-1

        except Exception as e:
            self.logger.warning(f"Document scoring failed: {e}")
            return 0.5  # Default neutral score

    async def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: int = 3,
    ) -> List[RetrievedDocument]:
        """Rerank documents using LLM scoring."""
        import asyncio

        if not documents:
            return []

        # Score all documents concurrently
        tasks = [
            self._score_document(query, doc.document.content)
            for doc in documents
        ]
        scores = await asyncio.gather(*tasks)

        # Update scores and sort
        for doc, score in zip(documents, scores):
            doc.score = score

        sorted_docs = sorted(documents, key=lambda x: x.score, reverse=True)
        top_docs = sorted_docs[:top_k]

        # Update ranks
        for rank, doc in enumerate(top_docs, 1):
            doc.rank = rank

        self.logger.info(f"Reranked to {len(top_docs)} documents")
        return top_docs


class ListwiseReranker(BaseReranker):
    """
    Listwise LLM reranker that considers all documents together.
    More efficient but may be less accurate for many documents.
    """

    LISTWISE_PROMPT = """You are a relevance ranking assistant. Given a query and a list of documents,
rank them by relevance to the query.

Query: {query}

Documents:
{documents}

Return only the document numbers in order of relevance, from most to least relevant.
Format: comma-separated numbers (e.g., 3,1,4,2,5)

Ranking:"""

    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        self.logger = get_logger(__name__)

    async def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: int = 3,
    ) -> List[RetrievedDocument]:
        """Rerank documents using listwise comparison."""
        if not documents:
            return []

        if len(documents) == 1:
            documents[0].rank = 1
            return documents

        try:
            # Format documents for prompt
            doc_texts = []
            for i, doc in enumerate(documents, 1):
                content = doc.document.content[:500]  # Truncate
                doc_texts.append(f"[{i}] {content}")

            documents_text = "\n\n".join(doc_texts)

            prompt = self.LISTWISE_PROMPT.format(
                query=query,
                documents=documents_text,
            )

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=50,
            )

            ranking_text = response.choices[0].message.content.strip()
            ranking = [int(x.strip()) for x in ranking_text.split(",")]

            # Reorder documents based on ranking
            reranked = []
            for rank, doc_idx in enumerate(ranking[:top_k], 1):
                if 1 <= doc_idx <= len(documents):
                    doc = documents[doc_idx - 1]
                    doc.rank = rank
                    doc.score = 1.0 - (rank - 1) / len(ranking)  # Score based on rank
                    reranked.append(doc)

            self.logger.info(f"Listwise reranked to {len(reranked)} documents")
            return reranked

        except Exception as e:
            self.logger.warning(f"Listwise reranking failed, using original order: {e}")
            return documents[:top_k]


class CohereReranker(BaseReranker):
    """
    Cohere Rerank API integration.
    Requires Cohere API key (optional - falls back to LLM reranker).
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "rerank-english-v2.0"):
        self.api_key = api_key
        self.model = model
        self.logger = get_logger(__name__)
        self._fallback = LLMReranker()

    async def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: int = 3,
    ) -> List[RetrievedDocument]:
        """Rerank using Cohere API or fallback to LLM."""
        if not self.api_key:
            self.logger.debug("No Cohere API key, using LLM reranker")
            return await self._fallback.rerank(query, documents, top_k)

        try:
            import cohere

            co = cohere.Client(self.api_key)
            docs = [doc.document.content for doc in documents]

            results = co.rerank(
                query=query,
                documents=docs,
                top_n=top_k,
                model=self.model,
            )

            reranked = []
            for rank, result in enumerate(results.results, 1):
                doc = documents[result.index]
                doc.score = result.relevance_score
                doc.rank = rank
                reranked.append(doc)

            return reranked

        except ImportError:
            self.logger.warning("Cohere package not installed, using LLM reranker")
            return await self._fallback.rerank(query, documents, top_k)
        except Exception as e:
            self.logger.warning(f"Cohere reranking failed: {e}")
            return await self._fallback.rerank(query, documents, top_k)


class RerankerFactory:
    """Factory for creating rerankers."""

    @staticmethod
    def create(
        reranker_type: str = "llm",
        **kwargs,
    ) -> BaseReranker:
        """Create a reranker of the specified type."""
        if reranker_type == "llm":
            return LLMReranker(**kwargs)
        elif reranker_type == "listwise":
            return ListwiseReranker(**kwargs)
        elif reranker_type == "cohere":
            return CohereReranker(**kwargs)
        else:
            return LLMReranker(**kwargs)
