"""
Context Builder - Build context from retrieved documents.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ai_agent.core.logger import get_logger
from ai_agent.schemas.document_schemas import RetrievedDocument

logger = get_logger(__name__)


class BaseContextBuilder(ABC):
    """Abstract base class for context builders."""

    @abstractmethod
    def build(
        self,
        query: str,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000,
    ) -> str:
        """Build context string from retrieved documents."""
        pass


class SimpleContextBuilder(BaseContextBuilder):
    """Simple context builder that concatenates documents."""

    def __init__(
        self,
        separator: str = "\n\n---\n\n",
        include_metadata: bool = True,
        include_scores: bool = False,
    ):
        self.separator = separator
        self.include_metadata = include_metadata
        self.include_scores = include_scores

    def build(
        self,
        query: str,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000,
    ) -> str:
        """Build context by concatenating documents."""
        if not documents:
            return ""

        context_parts = []
        estimated_tokens = 0
        chars_per_token = 4  # Rough estimate

        for doc in documents:
            # Build document section
            parts = []

            if self.include_metadata:
                source = doc.document.metadata.get("source", "Unknown")
                parts.append(f"[Source: {source}]")

            if self.include_scores:
                parts.append(f"[Relevance: {doc.score:.2f}]")

            parts.append(doc.document.content)
            doc_text = "\n".join(parts)

            # Check token limit
            doc_tokens = len(doc_text) // chars_per_token
            if estimated_tokens + doc_tokens > max_tokens:
                # Truncate if necessary
                remaining_chars = (max_tokens - estimated_tokens) * chars_per_token
                if remaining_chars > 100:
                    doc_text = doc_text[:remaining_chars] + "..."
                    context_parts.append(doc_text)
                break

            context_parts.append(doc_text)
            estimated_tokens += doc_tokens

        context = self.separator.join(context_parts)
        logger.debug(f"Built context with {len(context_parts)} documents, ~{estimated_tokens} tokens")

        return context


class StructuredContextBuilder(BaseContextBuilder):
    """Structured context builder with clear formatting."""

    CONTEXT_TEMPLATE = """Based on the following retrieved documents, answer the user's question.

Retrieved Documents:
{documents}

---
Note: Use the information from the documents above to provide an accurate answer.
If the documents don't contain relevant information, acknowledge this limitation."""

    DOCUMENT_TEMPLATE = """
Document {rank} (Relevance: {score:.2f}):
Source: {source}
Content:
{content}
"""

    def build(
        self,
        query: str,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000,
    ) -> str:
        """Build structured context."""
        if not documents:
            return "No relevant documents found."

        doc_sections = []
        chars_per_token = 4
        max_chars = max_tokens * chars_per_token
        current_chars = len(self.CONTEXT_TEMPLATE)

        for doc in documents:
            source = doc.document.metadata.get("source", "Unknown")
            content = doc.document.content

            # Truncate content if needed
            available_chars = max_chars - current_chars - 200  # Buffer
            if len(content) > available_chars // len(documents):
                content = content[:available_chars // len(documents)] + "..."

            doc_section = self.DOCUMENT_TEMPLATE.format(
                rank=doc.rank,
                score=doc.score,
                source=source,
                content=content,
            )

            if current_chars + len(doc_section) > max_chars:
                break

            doc_sections.append(doc_section)
            current_chars += len(doc_section)

        documents_text = "\n".join(doc_sections)
        context = self.CONTEXT_TEMPLATE.format(documents=documents_text)

        logger.debug(f"Built structured context with {len(doc_sections)} documents")
        return context


class CompressedContextBuilder(BaseContextBuilder):
    """
    Context builder that compresses documents using LLM.
    Extracts only relevant information from each document.
    """

    COMPRESSION_PROMPT = """Given the following document and user query, extract only the sentences 
that are directly relevant to answering the query. Remove all irrelevant content.

Query: {query}

Document:
{document}

Relevant excerpts (keep exact wording):"""

    def __init__(self, llm_client=None):
        from openai import AsyncOpenAI
        from ai_agent.config.settings import get_settings

        settings = get_settings()
        self.client = llm_client or AsyncOpenAI(api_key=settings.openai_api_key)

    async def compress_document(self, query: str, content: str) -> str:
        """Compress a single document."""
        try:
            prompt = self.COMPRESSION_PROMPT.format(
                query=query,
                document=content[:3000],  # Limit input
            )

            response = await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=500,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            logger.warning(f"Compression failed: {e}")
            return content[:500]  # Fallback to truncation

    def build(
        self,
        query: str,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000,
    ) -> str:
        """Build context (sync wrapper)."""
        # For sync usage, fall back to simple builder
        simple_builder = SimpleContextBuilder()
        return simple_builder.build(query, documents, max_tokens)

    async def build_async(
        self,
        query: str,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000,
    ) -> str:
        """Build compressed context asynchronously."""
        import asyncio

        if not documents:
            return ""

        # Compress each document
        tasks = [
            self.compress_document(query, doc.document.content)
            for doc in documents
        ]
        compressed = await asyncio.gather(*tasks)

        # Build context from compressed documents
        context_parts = []
        for doc, content in zip(documents, compressed):
            source = doc.document.metadata.get("source", "Unknown")
            context_parts.append(f"[Source: {source}]\n{content}")

        context = "\n\n---\n\n".join(context_parts)
        logger.debug(f"Built compressed context from {len(documents)} documents")

        return context


class ContextBuilderFactory:
    """Factory for creating context builders."""

    @staticmethod
    def create(
        builder_type: str = "simple",
        **kwargs,
    ) -> BaseContextBuilder:
        """Create a context builder of the specified type."""
        if builder_type == "simple":
            return SimpleContextBuilder(**kwargs)
        elif builder_type == "structured":
            return StructuredContextBuilder()
        elif builder_type == "compressed":
            return CompressedContextBuilder(**kwargs)
        else:
            return SimpleContextBuilder(**kwargs)
