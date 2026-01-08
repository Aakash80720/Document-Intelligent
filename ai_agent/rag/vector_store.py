"""
Vector Store - Vector database operations using ChromaDB.
"""

import asyncio
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings

from ai_agent.config.settings import get_settings
from ai_agent.config.vector_db_config import ChromaDBConfig, VectorDBConfig, DEFAULT_VECTOR_DB_CONFIG
from ai_agent.core.exceptions import VectorStoreError
from ai_agent.core.interfaces import IVectorStore
from ai_agent.core.logger import get_logger
from ai_agent.schemas.document_schemas import DocumentChunk, RetrievedDocument

logger = get_logger(__name__)


class ChromaVectorStore(IVectorStore):
    """ChromaDB vector store implementation."""

    def __init__(
        self,
        config: Optional[ChromaDBConfig] = None,
        collection_name: Optional[str] = None,
    ):
        self.settings = get_settings()
        self.config = config or ChromaDBConfig(
            persist_directory=self.settings.chroma_persist_dir,
            collection_name=collection_name or self.settings.chroma_collection_name,
        )

        self._client = self._initialize_client()
        self._collection = self._get_or_create_collection()
        self.logger = get_logger(__name__)

    def _initialize_client(self) -> chromadb.ClientAPI:
        """Initialize ChromaDB client."""
        try:
            chroma_settings = ChromaSettings(
                anonymized_telemetry=self.config.anonymized_telemetry,
                allow_reset=True,
            )

            client = chromadb.PersistentClient(
                path=self.config.persist_directory,
                settings=chroma_settings,
            )

            logger.info(f"ChromaDB client initialized at {self.config.persist_directory}")
            return client

        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}", exc_info=True)
            raise VectorStoreError("initialization", str(e))

    def _get_or_create_collection(self):
        """Get or create the collection."""
        try:
            collection = self._client.get_or_create_collection(
                name=self.config.collection_name,
                metadata={"hnsw:space": self.config.distance_metric.value},
            )
            logger.info(f"Using collection: {self.config.collection_name}")
            return collection

        except Exception as e:
            logger.error(f"Failed to get/create collection: {e}", exc_info=True)
            raise VectorStoreError("collection_creation", str(e))

    async def add(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Add documents to the vector store."""
        try:
            if ids is None:
                ids = [str(uuid4()) for _ in texts]

            if metadatas is None:
                metadatas = [{} for _ in texts]

            # Ensure metadata values are ChromaDB compatible
            sanitized_metadatas = []
            for meta in metadatas:
                sanitized = {}
                for k, v in meta.items():
                    if isinstance(v, (str, int, float, bool)):
                        sanitized[k] = v
                    else:
                        sanitized[k] = str(v)
                sanitized_metadatas.append(sanitized)

            await asyncio.to_thread(
                self._collection.add,
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=sanitized_metadatas,
            )

            logger.info(f"Added {len(ids)} documents to vector store")
            return ids

        except Exception as e:
            logger.error(f"Failed to add documents: {e}", exc_info=True)
            raise VectorStoreError("add", str(e))

    async def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> List[str]:
        """Add document chunks to the vector store."""
        texts = [chunk.content for chunk in chunks]
        ids = [str(chunk.id) for chunk in chunks]
        metadatas = []

        for chunk in chunks:
            meta = {
                "document_id": str(chunk.document_id),
                "chunk_index": chunk.chunk_index,
                **chunk.metadata,
            }
            metadatas.append(meta)

        return await self.add(texts, embeddings, metadatas, ids)

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, str, float, Dict]]:
        """Search for similar documents."""
        try:
            where_filter = None
            if filter_dict:
                where_filter = filter_dict

            results = await asyncio.to_thread(
                self._collection.query,
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            # Process results
            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    document = results["documents"][0][i] if results["documents"] else ""
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    distance = results["distances"][0][i] if results["distances"] else 0.0

                    # Convert distance to similarity score (ChromaDB uses L2 by default)
                    # For cosine, distance is 1 - similarity
                    similarity = 1 - distance if self.config.distance_metric.value == "cosine" else 1 / (1 + distance)

                    search_results.append((doc_id, document, similarity, metadata))

            logger.debug(f"Search returned {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}", exc_info=True)
            raise VectorStoreError("search", str(e))

    async def search_with_score(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[RetrievedDocument]:
        """Search and return RetrievedDocument objects."""
        results = await self.search(query_embedding, top_k)

        retrieved_docs = []
        for rank, (doc_id, content, score, metadata) in enumerate(results, 1):
            if score >= score_threshold:
                chunk = DocumentChunk(
                    id=doc_id,
                    document_id=metadata.get("document_id", doc_id),
                    content=content,
                    chunk_index=metadata.get("chunk_index", 0),
                    metadata=metadata,
                )
                retrieved_docs.append(RetrievedDocument(
                    document=chunk,
                    score=score,
                    rank=rank,
                ))

        return retrieved_docs

    async def delete(self, ids: List[str]) -> bool:
        """Delete documents by IDs."""
        try:
            await asyncio.to_thread(
                self._collection.delete,
                ids=ids,
            )
            logger.info(f"Deleted {len(ids)} documents")
            return True

        except Exception as e:
            logger.error(f"Delete failed: {e}", exc_info=True)
            raise VectorStoreError("delete", str(e))

    async def delete_collection(self) -> bool:
        """Delete the entire collection."""
        try:
            await asyncio.to_thread(
                self._client.delete_collection,
                name=self.config.collection_name,
            )
            logger.info(f"Deleted collection: {self.config.collection_name}")
            return True

        except Exception as e:
            logger.error(f"Delete collection failed: {e}", exc_info=True)
            raise VectorStoreError("delete_collection", str(e))

    async def get_count(self) -> int:
        """Get the number of documents in the collection."""
        try:
            return await asyncio.to_thread(self._collection.count)
        except Exception as e:
            logger.error(f"Count failed: {e}", exc_info=True)
            raise VectorStoreError("count", str(e))

    async def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by their IDs."""
        try:
            results = await asyncio.to_thread(
                self._collection.get,
                ids=ids,
                include=["documents", "metadatas", "embeddings"],
            )

            documents = []
            for i, doc_id in enumerate(results["ids"]):
                documents.append({
                    "id": doc_id,
                    "content": results["documents"][i] if results["documents"] else None,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                    "embedding": results["embeddings"][i] if results.get("embeddings") else None,
                })

            return documents

        except Exception as e:
            logger.error(f"Get by IDs failed: {e}", exc_info=True)
            raise VectorStoreError("get_by_ids", str(e))


class VectorStoreManager:
    """Manager for vector store operations."""

    def __init__(self, config: Optional[VectorDBConfig] = None):
        self.config = config or DEFAULT_VECTOR_DB_CONFIG
        self._stores: Dict[str, ChromaVectorStore] = {}
        self.logger = get_logger(__name__)

    def get_store(self, collection_name: Optional[str] = None) -> ChromaVectorStore:
        """Get or create a vector store for the given collection."""
        name = collection_name or self.config.chroma_config.collection_name

        if name not in self._stores:
            store_config = ChromaDBConfig(
                persist_directory=self.config.chroma_config.persist_directory,
                collection_name=name,
                distance_metric=self.config.chroma_config.distance_metric,
            )
            self._stores[name] = ChromaVectorStore(store_config)

        return self._stores[name]

    async def add_documents(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
        collection_name: Optional[str] = None,
    ) -> List[str]:
        """Add documents to a collection."""
        store = self.get_store(collection_name)
        return await store.add_chunks(chunks, embeddings)

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        collection_name: Optional[str] = None,
        score_threshold: float = 0.0,
    ) -> List[RetrievedDocument]:
        """Search for similar documents."""
        store = self.get_store(collection_name)
        return await store.search_with_score(query_embedding, top_k, score_threshold)
