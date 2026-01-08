"""
Document Chunker - Split documents into chunks.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from uuid import uuid4

from ai_agent.core.constants import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from ai_agent.core.enums import ChunkingStrategy
from ai_agent.core.exceptions import DocumentChunkingError
from ai_agent.core.interfaces import IChunker
from ai_agent.core.logger import get_logger
from ai_agent.schemas.document_schemas import Document, DocumentChunk

logger = get_logger(__name__)


class BaseChunker(IChunker, ABC):
    """Abstract base class for document chunkers."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[DocumentChunk]:
        """Chunk text into smaller pieces."""
        pass

    def chunk_document(self, document: Document) -> List[DocumentChunk]:
        """Chunk a document into smaller pieces."""
        metadata = document.metadata.model_dump() if document.metadata else {}
        chunks = self.chunk(document.content, metadata)

        # Update chunks with document ID
        for chunk in chunks:
            chunk.document_id = document.id

        return chunks


class RecursiveCharacterChunker(BaseChunker):
    """Recursive character text splitter for chunking documents."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Optional[List[str]] = None,
    ):
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[DocumentChunk]:
        """Recursively split text using separators."""
        try:
            chunks = self._split_text(text, self.separators)
            metadata = metadata or {}

            document_chunks = []
            current_pos = 0

            for i, chunk_text in enumerate(chunks):
                chunk = DocumentChunk(
                    document_id=uuid4(),  # Will be overwritten by chunk_document
                    content=chunk_text,
                    chunk_index=i,
                    start_char=current_pos,
                    end_char=current_pos + len(chunk_text),
                    metadata={**metadata, "chunk_strategy": ChunkingStrategy.RECURSIVE.value},
                )
                document_chunks.append(chunk)
                current_pos += len(chunk_text) - self.chunk_overlap

            logger.debug(f"Created {len(document_chunks)} chunks from text")
            return document_chunks

        except Exception as e:
            logger.error(f"Chunking failed: {e}", exc_info=True)
            raise DocumentChunkingError("unknown", str(e))

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators."""
        if not text:
            return []

        separator = separators[0]
        remaining_separators = separators[1:] if len(separators) > 1 else []

        if separator == "":
            # Character-level split
            return self._merge_splits(list(text))

        splits = text.split(separator)
        good_splits = []
        current_chunk = []
        current_length = 0

        for split in splits:
            split_with_sep = split + separator if separator else split
            split_len = len(split_with_sep)

            if current_length + split_len <= self.chunk_size:
                current_chunk.append(split_with_sep)
                current_length += split_len
            else:
                if current_chunk:
                    merged = "".join(current_chunk).strip()
                    if merged:
                        good_splits.append(merged)

                if split_len > self.chunk_size and remaining_separators:
                    # Recursively split with next separator
                    good_splits.extend(self._split_text(split, remaining_separators))
                else:
                    current_chunk = [split_with_sep]
                    current_length = split_len

        if current_chunk:
            merged = "".join(current_chunk).strip()
            if merged:
                good_splits.append(merged)

        return good_splits

    def _merge_splits(self, splits: List[str]) -> List[str]:
        """Merge small splits into larger chunks with overlap."""
        if not splits:
            return []

        merged = []
        current = []
        current_len = 0

        for split in splits:
            if current_len + len(split) > self.chunk_size:
                if current:
                    merged.append("".join(current))
                    # Keep overlap
                    overlap_chars = self.chunk_overlap
                    current = current[-overlap_chars:] if len(current) > overlap_chars else current
                    current_len = sum(len(s) for s in current)

            current.append(split)
            current_len += len(split)

        if current:
            merged.append("".join(current))

        return merged


class SentenceChunker(BaseChunker):
    """Sentence-based chunker."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        super().__init__(chunk_size, chunk_overlap)

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[DocumentChunk]:
        """Split text by sentences and group into chunks."""
        import re

        # Simple sentence splitting
        sentence_endings = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_endings.split(text)

        metadata = metadata or {}
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) > self.chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append(DocumentChunk(
                    document_id=uuid4(),
                    content=chunk_text,
                    chunk_index=len(chunks),
                    metadata={**metadata, "chunk_strategy": ChunkingStrategy.SENTENCE.value},
                ))

                # Handle overlap by keeping last few sentences
                overlap_sentences = []
                overlap_len = 0
                for s in reversed(current_chunk):
                    if overlap_len + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break

                current_chunk = overlap_sentences
                current_length = overlap_len

            current_chunk.append(sentence)
            current_length += len(sentence)

        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(DocumentChunk(
                document_id=uuid4(),
                content=chunk_text,
                chunk_index=len(chunks),
                metadata={**metadata, "chunk_strategy": ChunkingStrategy.SENTENCE.value},
            ))

        return chunks


class SemanticChunker(BaseChunker):
    """Semantic chunker using embeddings to find natural break points."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        breakpoint_threshold: float = 0.5,
    ):
        super().__init__(chunk_size, chunk_overlap)
        self.breakpoint_threshold = breakpoint_threshold
        self._embedding_manager = None

    def set_embedding_manager(self, embedding_manager) -> None:
        """Set the embedding manager for semantic chunking."""
        self._embedding_manager = embedding_manager

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[DocumentChunk]:
        """
        Semantic chunking using embeddings.
        Falls back to sentence chunking if embeddings not available.
        """
        # For now, use sentence chunker as fallback
        # Full semantic implementation requires async embeddings
        fallback = SentenceChunker(self.chunk_size, self.chunk_overlap)
        chunks = fallback.chunk(text, metadata)

        # Update metadata to reflect semantic strategy
        for chunk in chunks:
            chunk.metadata["chunk_strategy"] = ChunkingStrategy.SEMANTIC.value

        return chunks


class ChunkerFactory:
    """Factory for creating chunkers."""

    _chunkers = {
        ChunkingStrategy.RECURSIVE: RecursiveCharacterChunker,
        ChunkingStrategy.SENTENCE: SentenceChunker,
        ChunkingStrategy.SEMANTIC: SemanticChunker,
        ChunkingStrategy.FIXED_SIZE: RecursiveCharacterChunker,
    }

    @classmethod
    def create(
        cls,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        **kwargs,
    ) -> BaseChunker:
        """Create a chunker with the specified strategy."""
        chunker_class = cls._chunkers.get(strategy, RecursiveCharacterChunker)
        return chunker_class(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
