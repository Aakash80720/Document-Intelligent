"""
Embedding Manager - Generate and manage embeddings using OpenAI.
"""

import asyncio
from typing import List, Optional

from openai import AsyncOpenAI

from ai_agent.config.llm_config import EmbeddingConfig, EmbeddingModel, DEFAULT_EMBEDDING_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.exceptions import EmbeddingError, MissingAPIKeyError
from ai_agent.core.interfaces import IEmbedding
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


class OpenAIEmbedding(IEmbedding):
    """OpenAI embedding implementation."""

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or DEFAULT_EMBEDDING_CONFIG
        self.settings = get_settings()

        if not self.settings.openai_api_key:
            raise MissingAPIKeyError("OpenAI")

        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        self._dimension = self._get_dimension()

    def _get_dimension(self) -> int:
        """Get embedding dimension based on model."""
        dimensions = {
            EmbeddingModel.OPENAI_SMALL.value: 1536,
            EmbeddingModel.OPENAI_LARGE.value: 3072,
            EmbeddingModel.OPENAI_ADA.value: 1536,
        }
        return self.config.dimensions or dimensions.get(self.config.model, 1536)

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self._dimension

    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = await self.client.embeddings.create(
                model=self.config.model,
                input=text,
            )
            return response.data[0].embedding

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}", exc_info=True)
            raise EmbeddingError(f"Failed to generate embedding: {str(e)}")

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts with batching."""
        try:
            all_embeddings = []
            batch_size = self.config.batch_size

            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                logger.debug(f"Processing embedding batch {i // batch_size + 1}")

                response = await self.client.embeddings.create(
                    model=self.config.model,
                    input=batch,
                )

                # Sort by index to maintain order
                sorted_embeddings = sorted(response.data, key=lambda x: x.index)
                all_embeddings.extend([e.embedding for e in sorted_embeddings])

            logger.info(f"Generated {len(all_embeddings)} embeddings")
            return all_embeddings

        except Exception as e:
            logger.error(f"Batch embedding generation failed: {e}", exc_info=True)
            raise EmbeddingError(f"Failed to generate embeddings: {str(e)}")

    async def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a query.
        May use different parameters optimized for queries.
        """
        return await self.embed_text(query)

    async def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Generate embeddings for documents.
        Alias for embed_texts for compatibility.
        """
        return await self.embed_texts(documents)


class CachedEmbedding(IEmbedding):
    """Embedding with caching layer."""

    def __init__(
        self,
        embedding: IEmbedding,
        cache_size: int = 10000,
    ):
        self._embedding = embedding
        self._cache: dict = {}
        self._cache_size = cache_size

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self._embedding.dimension

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()

    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding with caching."""
        cache_key = self._get_cache_key(text)

        if cache_key in self._cache:
            logger.debug("Cache hit for embedding")
            return self._cache[cache_key]

        embedding = await self._embedding.embed_text(text)

        # Manage cache size
        if len(self._cache) >= self._cache_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[cache_key] = embedding
        return embedding

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings with caching."""
        results = []
        uncached_texts = []
        uncached_indices = []

        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                results.append((i, self._cache[cache_key]))
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Generate embeddings for uncached texts
        if uncached_texts:
            new_embeddings = await self._embedding.embed_texts(uncached_texts)
            for idx, text, embedding in zip(uncached_indices, uncached_texts, new_embeddings):
                cache_key = self._get_cache_key(text)
                self._cache[cache_key] = embedding
                results.append((idx, embedding))

        # Sort by original index and return embeddings
        results.sort(key=lambda x: x[0])
        return [emb for _, emb in results]


class EmbeddingManager:
    """Manager for embedding operations."""

    def __init__(
        self,
        config: Optional[EmbeddingConfig] = None,
        use_cache: bool = True,
        cache_size: int = 10000,
    ):
        self.config = config or DEFAULT_EMBEDDING_CONFIG

        base_embedding = OpenAIEmbedding(self.config)

        if use_cache:
            self._embedding = CachedEmbedding(base_embedding, cache_size)
        else:
            self._embedding = base_embedding

        self.logger = get_logger(__name__)

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self._embedding.dimension

    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        return await self._embedding.embed_text(text)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        return await self._embedding.embed_texts(texts)

    async def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        return await self._embedding.embed_text(query)

    async def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Generate embeddings for documents."""
        return await self._embedding.embed_texts(documents)
