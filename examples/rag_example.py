"""
RAG Example - Demonstrates how to use the RAG module.

This example shows:
1. How to initialize the RAG pipeline
2. How to index documents
3. How to query the indexed documents
4. How to use the retrieval agent directly
"""

import asyncio
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_agent.config.settings import get_settings
from ai_agent.rag import RAGPipeline, RAGPipelineConfig
from ai_agent.agents import RetrievalAgent, RetrievalAgentConfig
from ai_agent.core.enums import RetrievalStrategy, ChunkingStrategy


async def example_rag_pipeline():
    """Example using the RAG Pipeline directly."""
    print("\n" + "=" * 60)
    print("RAG Pipeline Example")
    print("=" * 60)
    
    try:
        # Check for API key
        settings = get_settings()
        if not settings.openai_api_key:
            print("⚠️  OPENAI_API_KEY not set. Please set it in .env file.")
            print("   Create a .env file with: OPENAI_API_KEY=your-key-here")
            return
        
        # Configure the RAG pipeline
        config = RAGPipelineConfig(
            retrieval_strategy=RetrievalStrategy.SIMILARITY,
            top_k=5,
            rerank_top_k=3,
            use_query_expansion=True,
            use_reranking=True,
            max_context_tokens=4000,
        )
        
        # Initialize pipeline
        print("\n📦 Initializing RAG Pipeline...")
        pipeline = RAGPipeline(config)
        print("✅ Pipeline initialized")
        
        # Index some sample documents
        sample_docs = [
            "./data/documents/sample.txt",  # Make sure this file exists
        ]
        
        # Check if sample documents exist
        existing_docs = [doc for doc in sample_docs if os.path.exists(doc)]
        
        if existing_docs:
            print(f"\n📄 Indexing {len(existing_docs)} document(s)...")
            result = await pipeline.index_documents(
                file_paths=existing_docs,
                chunking_strategy=ChunkingStrategy.RECURSIVE,
                chunk_size=1000,
                chunk_overlap=200,
            )
            print(f"✅ Indexed {result['indexed']} chunks")
        else:
            print("\n⚠️  No sample documents found to index.")
            print("   Create a file at: ./data/documents/sample.txt")
            return
        
        # Run a query
        query = "What information is in the document?"
        print(f"\n🔍 Query: {query}")
        
        result = await pipeline.run(query)
        
        print(f"\n📝 Response:")
        print("-" * 40)
        print(result["response"])
        print("-" * 40)
        
        print(f"\n📚 Sources: {len(result['sources'])} documents used")
        for i, source in enumerate(result["sources"], 1):
            print(f"   {i}. {source.get('source', 'Unknown')[:50]}...")
        
        print(f"\n✅ Steps completed: {result['steps_completed']}")
        
    except Exception as e:
        print(f"\n❌ Error in RAG pipeline example: {e}")
        import traceback
        traceback.print_exc()


async def example_retrieval_agent():
    """Example using the Retrieval Agent."""
    print("\n" + "=" * 60)
    print("Retrieval Agent Example")
    print("=" * 60)
    
    # Check for API key
    settings = get_settings()
    if not settings.openai_api_key:
        print("⚠️  OPENAI_API_KEY not set.")
        return
    
    # Configure the agent
    config = RetrievalAgentConfig(
        name="document_retrieval_agent",
        description="Agent for retrieving and answering questions from documents",
        retrieval_strategy=RetrievalStrategy.SIMILARITY,
        top_k=5,
        rerank_top_k=3,
        use_query_transformation=True,
        use_reranking=True,
        generate_follow_ups=True,
    )
    
    # Initialize agent
    print("\n🤖 Initializing Retrieval Agent...")
    agent = RetrievalAgent(config)
    print("✅ Agent initialized")
    
    # Query the agent (assuming documents are already indexed)
    query = "Summarize the main topics in the documents"
    print(f"\n🔍 Query: {query}")
    
    result = await agent.execute(query)
    
    if result.success:
        print(f"\n📝 Response:")
        print("-" * 40)
        print(result.response)
        print("-" * 40)
        
        if result.metadata.get("follow_up_questions"):
            print("\n💡 Follow-up questions:")
            for q in result.metadata["follow_up_questions"]:
                print(f"   • {q}")
    else:
        print(f"\n❌ Error: {result.error}")


async def example_simple_search():
    """Example of simple document search."""
    print("\n" + "=" * 60)
    print("Simple Search Example")
    print("=" * 60)
    
    settings = get_settings()
    if not settings.openai_api_key:
        print("⚠️  OPENAI_API_KEY not set.")
        return
    
    agent = RetrievalAgent()
    
    query = "machine learning"
    print(f"\n🔍 Searching for: {query}")
    
    results = await agent.search(query, top_k=3)
    
    if results:
        print(f"\n📚 Found {len(results)} results:")
        for i, doc in enumerate(results, 1):
            print(f"\n   {i}. Score: {doc['score']:.3f}")
            print(f"      Content: {doc['content'][:100]}...")
    else:
        print("\n📭 No results found. Make sure documents are indexed first.")


async def main():
    """Main function to run examples."""
    print("\n" + "=" * 60)
    print("Document Intelligence - RAG Examples")
    print("=" * 60)
    
    # Run examples
    await example_rag_pipeline()
    # await example_retrieval_agent()  # Uncomment to run
    # await example_simple_search()  # Uncomment to run
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
