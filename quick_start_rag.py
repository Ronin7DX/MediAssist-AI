"""
Quick Start RAG Script
Simple script to test the RAG pipeline with a single query
"""

import os
import sys
from rag_pipeline import RAGPipeline


def main():
    """
    Quick start script for RAG pipeline
    """
    print("\n" + "=" * 80)
    print("RAG PIPELINE - QUICK START")
    print("=" * 80 + "\n")
    
    # Check for API key
    if not os.environ.get("GROQ_API_KEY"):
        print("⚠️  ERROR: GROQ_API_KEY environment variable not set!")
        print("\nPlease set your Groq API key:")
        print("  Linux/Mac: export GROQ_API_KEY='your-api-key-here'")
        print("  Windows:   set GROQ_API_KEY=your-api-key-here")
        print("\nYou can get your free API key at: https://console.groq.com/")
        print()
        sys.exit(1)
    
    # Initialize RAG pipeline
    print("Initializing RAG pipeline...")
    try:
        rag = RAGPipeline(
            collection_name="pubmed_intermittent_fasting",
            persist_directory="./chroma_db"
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure you've run the ingestion pipeline first:")
        print("   python main_pipeline.py")
        print()
        sys.exit(1)
    
    print("\n" + "=" * 80)
    
    # Example query
    query = "What are the effects of intermittent fasting on weight loss and obesity?"
    
    print(f"\n📝 Example Question:\n   {query}\n")
    
    # Get answer
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.3,
        show_sources=True
    )
    
    # Display result
    rag.display_result(result)
    
    # Suggest next steps
    print("=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Try interactive mode:")
    print("   python demo_rag.py")
    print("\n2. Ask your own question:")
    print("   Pass your query as a command line argument")
    print("   python quick_start_rag.py 'Your question here'")
    print("\n3. Explore the example demos:")
    print("   See demo_rag.py for 6 different example queries")
    print()


if __name__ == "__main__":
    # Check if query provided as command line argument
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        
        if not os.environ.get("GROQ_API_KEY"):
            print("❌ GROQ_API_KEY not set!")
            sys.exit(1)
        
        rag = RAGPipeline()
        result = rag.answer_query(query, n_results=5, temperature=0.3)
        rag.display_result(result)
    else:
        main()
