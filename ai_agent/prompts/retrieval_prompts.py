"""
Retrieval Agent specific prompts.
"""

from ai_agent.prompts.system_prompts import PromptTemplate


class RetrievalPrompts:
    """Prompts specific to the Retrieval Agent."""

    # Query analysis prompt
    QUERY_ANALYSIS = """Analyze the following query to understand user intent and extract key search terms.

Query: {query}

Provide analysis in the following format:
1. Primary Intent: What is the user trying to find/understand?
2. Key Terms: Important terms to search for
3. Query Type: question/comparison/summary/specific_info/exploratory
4. Suggested Search Strategy: How to best search for this information

Analysis:"""

    # Context relevance check
    CONTEXT_RELEVANCE_CHECK = """Evaluate whether the following retrieved context is relevant to the query.

Query: {query}

Retrieved Context:
{context}

Rate the relevance from 0-10 and explain why.
If the context is not relevant, suggest what type of information would be more helpful.

Evaluation:"""

    # Answer synthesis
    ANSWER_SYNTHESIS = """You are answering a question based on retrieved documents.

Question: {question}

Retrieved Documents:
{documents}

Instructions:
1. Synthesize information from all relevant documents
2. Cite sources using [Source N] format
3. If documents conflict, acknowledge this
4. If information is incomplete, state what's missing
5. Structure your answer clearly

Answer:"""

    # Follow-up question generation
    FOLLOW_UP_GENERATION = """Based on the following question and answer, generate relevant follow-up questions.

Original Question: {question}
Answer: {answer}

Generate 3 follow-up questions that could help the user explore the topic further:"""

    # No context handling
    NO_CONTEXT_RESPONSE = """The user asked: {query}

Unfortunately, no relevant documents were found in the knowledge base.

Options:
1. The topic might not be covered in the available documents
2. The query might need to be rephrased
3. Additional documents might need to be indexed

Would you like me to:
- Rephrase your question to search differently?
- Provide a general response based on my training?
- Search the web for this information?"""


# Retrieval-specific prompt templates
MULTI_HOP_REASONING_PROMPT = PromptTemplate(
    template="""You need to answer a complex question that may require multiple steps of reasoning.

Question: {question}

Available Information:
{retrieved_info}

Approach:
1. Break down the question into sub-questions
2. Answer each sub-question using the available information
3. Combine the answers to form the final answer
4. Show your reasoning chain

Step-by-step reasoning:""",
    input_variables=["question", "retrieved_info"]
)

COMPARATIVE_ANALYSIS_PROMPT = PromptTemplate(
    template="""Compare and contrast the following items based on the retrieved documents.

Items to compare: {items}

Retrieved Documents:
{documents}

Provide a structured comparison covering:
1. Key similarities
2. Key differences
3. Unique characteristics of each
4. Summary comparison table (if applicable)

Comparison:""",
    input_variables=["items", "documents"]
)

DOCUMENT_QA_PROMPT = PromptTemplate(
    template="""Answer the question based solely on the provided document context.

Document Context:
---
{context}
---

Question: {question}

Requirements:
- Only use information from the provided context
- Quote relevant passages when helpful
- If the answer isn't in the context, say so
- Be specific and cite the source

Answer:""",
    input_variables=["context", "question"]
)

CITATION_EXTRACTION_PROMPT = PromptTemplate(
    template="""Extract specific information from the documents to support the answer.

Question: {question}
Answer to support: {answer}

Available Documents:
{documents}

For each key claim in the answer, find and cite the supporting passage from the documents.
Format: [Claim] -> [Source N: "relevant quote"]

Citations:""",
    input_variables=["question", "answer", "documents"]
)
