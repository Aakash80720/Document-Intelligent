# Document Intelligence - Multi-Agent Orchestration System

A production-grade Multi-Agent Orchestration system for Document Intelligence with Advanced RAG capabilities.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR LAYER                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │ Task Planner │  │ Agent Router │  │Workflow Engine│           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│   RETRIEVAL   │     │  WEB RESEARCH │     │   ANALYSIS    │
│     AGENT     │     │     AGENT     │     │     AGENT     │
│  (Advanced    │     │  (External    │     │  (Insights &  │
│    RAG)       │     │   Search)     │     │   Summary)    │
└───────────────┘     └───────────────┘     └───────────────┘
        │                                           
        ▼                                           
┌─────────────────────────────────────────────────────────────────┐
│                         RAG PIPELINE                             │
│  ┌────────┐  ┌─────────┐  ┌──────────┐  ┌─────────┐  ┌────────┐ │
│  │ Loader │→ │ Chunker │→ │Embeddings│→ │Retriever│→ │Reranker│ │
│  └────────┘  └─────────┘  └──────────┘  └─────────┘  └────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
ai_agent/
├── agents/                 # Agent implementations
│   ├── base_agent.py       # Abstract base agent
│   ├── retrieval_agent.py  # Advanced RAG agent
│   ├── web_research_agent.py
│   ├── analysis_agent.py
│   ├── agent_factory.py    # Factory pattern
│   └── agent_registry.py   # Agent management
├── orchestrator/           # Multi-agent coordination
│   ├── base_orchestrator.py
│   ├── multi_agent_orchestrator.py
│   ├── agent_router.py
│   ├── task_planner.py
│   └── workflow_engine.py
├── rag/                    # RAG components
│   ├── document_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── query_transformer.py
│   ├── context_builder.py
│   └── rag_pipeline.py
├── prompts/                # Prompt templates
│   ├── system_prompts.py
│   ├── retrieval_prompts.py
│   ├── web_research_prompts.py
│   ├── analysis_prompts.py
│   └── orchestrator_prompts.py
├── config/                 # Configuration
│   ├── settings.py
│   ├── llm_config.py
│   ├── vector_db_config.py
│   └── agent_config.py
├── llm/                    # LLM providers
│   ├── base_llm.py
│   ├── openai_provider.py
│   ├── anthropic_provider.py
│   ├── local_provider.py
│   └── llm_factory.py
├── memory/                 # Agent memory
│   ├── base_memory.py
│   ├── short_term_memory.py
│   ├── long_term_memory.py
│   ├── working_memory.py
│   └── memory_manager.py
├── tools/                  # Agent tools
│   ├── base_tool.py
│   ├── search_tool.py
│   ├── document_tool.py
│   ├── web_tool.py
│   ├── analysis_tool.py
│   └── tool_registry.py
├── schemas/                # Pydantic models
│   ├── agent_schemas.py
│   ├── document_schemas.py
│   ├── request_schemas.py
│   ├── response_schemas.py
│   └── task_schemas.py
├── services/               # Business logic
│   ├── document_service.py
│   ├── agent_service.py
│   ├── chat_service.py
│   └── session_service.py
├── api/                    # FastAPI (future)
│   ├── routes.py
│   ├── dependencies.py
│   ├── middleware.py
│   └── endpoints/
│       ├── chat.py
│       ├── documents.py
│       ├── agents.py
│       └── health.py
├── storage/                # Storage backends
│   ├── base_storage.py
│   ├── local_storage.py
│   ├── cloud_storage.py
│   └── cache_storage.py
├── callbacks/              # Event handlers
│   ├── base_callback.py
│   ├── streaming_callback.py
│   ├── logging_callback.py
│   └── tracing_callback.py
├── evaluation/             # Evaluation
│   ├── rag_evaluator.py
│   ├── agent_evaluator.py
│   └── metrics.py
├── core/                   # Core utilities
│   ├── exceptions.py
│   ├── logger.py
│   ├── constants.py
│   ├── enums.py
│   └── interfaces.py
├── utils/                  # Helper functions
│   └── __init__.py
└── main.py                 # Entry point

tests/
├── unit/
│   ├── test_retrieval_agent.py
│   ├── test_rag.py
│   └── test_orchestrator.py
├── integration/
│   └── test_e2e.py
└── conftest.py

data/
├── documents/              # Source documents
├── chroma/                 # Vector DB storage
└── uploads/                # Uploaded files
```

## Getting Started

1. Clone the repository
2. Create virtual environment: `python -m venv venv`
3. Activate: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and configure
6. Run: `python -m ai_agent.main`

## Quick Start Usage

```python
import asyncio
from ai_agent.main import DocumentIntelligenceSystem

async def main():
    # Initialize the system
    system = DocumentIntelligenceSystem()
    
    # Index documents
    await system.index_documents(["./data/documents/sample.txt"])
    
    # Query the system
    result = await system.query("What is in the document?")
    print(result["response"])
    
    # Search without generating answer
    results = await system.search("machine learning", top_k=5)
    
    # Analyze content
    analysis = await system.analyze("Your content here...")

asyncio.run(main())
```

## Using the RAG Pipeline Directly

```python
from ai_agent.rag import RAGPipeline, RAGPipelineConfig
from ai_agent.core.enums import RetrievalStrategy

# Configure the pipeline
config = RAGPipelineConfig(
    retrieval_strategy=RetrievalStrategy.SIMILARITY,
    top_k=5,
    use_reranking=True,
)

# Initialize and run
pipeline = RAGPipeline(config)
result = await pipeline.run("Your question here")
print(result["response"])
```

## Using the Retrieval Agent

```python
from ai_agent.agents import RetrievalAgent, RetrievalAgentConfig

# Create agent with custom config
config = RetrievalAgentConfig(
    use_query_transformation=True,
    use_reranking=True,
    generate_follow_ups=True,
)
agent = RetrievalAgent(config)

# Execute query
result = await agent.execute("What are the key insights?")
print(result.response)
print(result.metadata["follow_up_questions"])
```

## Using Multi-Agent Orchestration

```python
from ai_agent.orchestrator import MultiAgentOrchestrator

orchestrator = MultiAgentOrchestrator()
result = await orchestrator.execute("Complex query requiring multiple agents")
print(result.response)
```

## Future Integration

- **FastAPI**: REST API endpoints ready in `api/` module
- **React Frontend**: CORS configured for localhost:3000


