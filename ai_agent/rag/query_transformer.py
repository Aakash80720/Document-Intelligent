"""
Query Transformer - Query expansion and transformation.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from openai import AsyncOpenAI

from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.exceptions import LLMError
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


class BaseQueryTransformer(ABC):
    """Abstract base class for query transformers."""

    @abstractmethod
    async def transform(self, query: str) -> List[str]:
        """Transform a query into one or more queries."""
        pass


class MultiQueryTransformer(BaseQueryTransformer):
    """
    Generate multiple versions of a query to improve retrieval.
    Uses LLM to create semantically similar but differently worded queries.
    """

    PROMPT_TEMPLATE = """You are an AI assistant helping to improve document retrieval.
Your task is to generate {num_queries} different versions of the given user query.
These alternative queries should:
1. Capture the same intent as the original query
2. Use different wording and phrasing
3. Consider different perspectives on the topic
4. Include potential synonyms and related terms

Original query: {query}

Generate exactly {num_queries} alternative queries, one per line.
Do not include numbering or bullet points.
Do not include any explanation, just the queries."""

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        num_queries: int = 3,
    ):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.num_queries = num_queries
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)

    async def transform(self, query: str) -> List[str]:
        """Generate multiple query versions."""
        try:
            prompt = self.PROMPT_TEMPLATE.format(
                query=query,
                num_queries=self.num_queries,
            )

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500,
            )

            content = response.choices[0].message.content
            queries = [q.strip() for q in content.strip().split("\n") if q.strip()]

            # Always include original query
            all_queries = [query] + queries[:self.num_queries]
            logger.debug(f"Generated {len(all_queries)} query versions")

            return all_queries

        except Exception as e:
            logger.warning(f"Query transformation failed, using original: {e}")
            return [query]


class HyDETransformer(BaseQueryTransformer):
    """
    Hypothetical Document Embeddings (HyDE) transformer.
    Generates a hypothetical answer to use for retrieval instead of the query.
    """

    PROMPT_TEMPLATE = """You are an expert assistant. Given a question, generate a detailed 
paragraph that would be found in a document that answers this question.
Write as if this is an excerpt from a relevant document, not a direct answer.

Question: {query}

Document excerpt:"""

    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)

    async def transform(self, query: str) -> List[str]:
        """Generate hypothetical document for the query."""
        try:
            prompt = self.PROMPT_TEMPLATE.format(query=query)

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300,
            )

            hypothetical_doc = response.choices[0].message.content.strip()
            logger.debug("Generated hypothetical document for HyDE")

            # Return both the hypothetical doc and original query
            return [hypothetical_doc, query]

        except Exception as e:
            logger.warning(f"HyDE transformation failed, using original: {e}")
            return [query]


class StepBackTransformer(BaseQueryTransformer):
    """
    Step-back prompting transformer.
    Generates a more abstract/general version of the query.
    """

    PROMPT_TEMPLATE = """You are an expert at reformulating questions to be more abstract and general.
Given a specific question, generate a step-back question that asks about the broader concept or principle.

Examples:
- Specific: "What is the capital of France?"
  Step-back: "What are the major cities and capitals of European countries?"
  
- Specific: "How do I fix a null pointer exception in Java?"
  Step-back: "What are common runtime exceptions in Java and how are they handled?"

Specific question: {query}

Step-back question:"""

    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)

    async def transform(self, query: str) -> List[str]:
        """Generate step-back query."""
        try:
            prompt = self.PROMPT_TEMPLATE.format(query=query)

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )

            step_back_query = response.choices[0].message.content.strip()
            logger.debug("Generated step-back query")

            return [query, step_back_query]

        except Exception as e:
            logger.warning(f"Step-back transformation failed, using original: {e}")
            return [query]


class DecompositionTransformer(BaseQueryTransformer):
    """
    Query decomposition transformer.
    Breaks down complex queries into simpler sub-queries.
    """

    PROMPT_TEMPLATE = """You are an expert at breaking down complex questions into simpler sub-questions.
Given a complex question, decompose it into 2-4 simpler, independent sub-questions that together 
would help answer the original question.

Complex question: {query}

Sub-questions (one per line, no numbering):"""

    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.settings = get_settings()
        self.llm_config = llm_config or DEFAULT_LLM_CONFIG
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)

    async def transform(self, query: str) -> List[str]:
        """Decompose query into sub-queries."""
        try:
            prompt = self.PROMPT_TEMPLATE.format(query=query)

            response = await self.client.chat.completions.create(
                model=self.llm_config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
            )

            content = response.choices[0].message.content
            sub_queries = [q.strip() for q in content.strip().split("\n") if q.strip()]

            # Include original query
            all_queries = [query] + sub_queries
            logger.debug(f"Decomposed into {len(all_queries)} queries")

            return all_queries

        except Exception as e:
            logger.warning(f"Query decomposition failed, using original: {e}")
            return [query]


class QueryTransformerPipeline:
    """Pipeline of query transformers."""

    def __init__(self, transformers: Optional[List[BaseQueryTransformer]] = None):
        self.transformers = transformers or []

    def add_transformer(self, transformer: BaseQueryTransformer) -> "QueryTransformerPipeline":
        """Add a transformer to the pipeline."""
        self.transformers.append(transformer)
        return self

    async def transform(self, query: str) -> List[str]:
        """Apply all transformers and collect unique queries."""
        all_queries = {query}

        for transformer in self.transformers:
            transformed = await transformer.transform(query)
            all_queries.update(transformed)

        return list(all_queries)
