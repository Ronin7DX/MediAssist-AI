"""
Interactive RAG Demo Script
Demonstrates the RAG pipeline with multiple example queries
"""

import os
from rag_pipeline import RAGPipeline


def demo_basic_query():
    """
    Demo 1: Basic query about weight loss
    """
    print("\n" + "=" * 80)
    print("DEMO 1: Basic Medical Query")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    query = "What are the effects of intermittent fasting on weight loss?"
    
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.3
    )
    
    rag.display_result(result)


def demo_specific_medical_question():
    """
    Demo 2: Specific question about diabetes
    """
    print("\n" + "=" * 80)
    print("DEMO 2: Specific Medical Condition Query")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    query = "How does intermittent fasting affect insulin sensitivity in patients with Type 2 Diabetes?"
    
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.2  # Lower temperature for more focused response
    )
    
    rag.display_result(result)


def demo_protocol_comparison():
    """
    Demo 3: Comparing different fasting protocols
    """
    print("\n" + "=" * 80)
    print("DEMO 3: Protocol Comparison Query")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    query = "What are the differences between 16:8 fasting, 5:2 diet, and alternate day fasting protocols?"
    
    result = rag.answer_query(
        query=query,
        n_results=7,  # More sources for comprehensive comparison
        temperature=0.3
    )
    
    rag.display_result(result)


def demo_safety_concerns():
    """
    Demo 4: Safety and side effects query
    """
    print("\n" + "=" * 80)
    print("DEMO 4: Safety and Side Effects Query")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    query = "What are the potential risks and side effects of intermittent fasting?"
    
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.3
    )
    
    rag.display_result(result)


def demo_cardiovascular_effects():
    """
    Demo 5: Cardiovascular health query
    """
    print("\n" + "=" * 80)
    print("DEMO 5: Cardiovascular Effects Query")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    query = "What are the cardiovascular benefits of intermittent fasting?"
    
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.3
    )
    
    rag.display_result(result)


def interactive_mode():
    """
    Interactive mode - ask your own questions
    """
    print("\n" + "=" * 80)
    print("INTERACTIVE RAG MODE")
    print("=" * 80)
    print("\nAsk questions about intermittent fasting research!")
    print("Type 'quit' or 'exit' to end the session.\n")
    
    rag = RAGPipeline()
    
    while True:
        query = input("\n💬 Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Ending session. Goodbye!\n")
            break
        
        if not query:
            print("⚠️  Please enter a question.")
            continue
        
        result = rag.answer_query(
            query=query,
            n_results=5,
            temperature=0.3
        )
        
        rag.display_result(result)


def batch_queries():
    """
    Demo 6: Process multiple queries in batch
    """
    print("\n" + "=" * 80)
    print("DEMO 6: Batch Query Processing")
    print("=" * 80)
    
    rag = RAGPipeline()
    
    queries = [
        "Does intermittent fasting improve metabolic health?",
        "What is the optimal fasting duration for health benefits?",
        "Can intermittent fasting help with inflammation?",
        "Is intermittent fasting safe for elderly patients?"
    ]
    
    results = []
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"QUERY {i}/{len(queries)}")
        print(f"{'='*80}")
        
        result = rag.answer_query(
            query=query,
            n_results=3,  # Fewer sources for batch processing
            temperature=0.3,
            show_sources=False  # Hide sources for cleaner output
        )
        
        print(f"\n❓ Question: {query}")
        print(f"\n💡 Answer:\n{result['response']}")
        print(f"\n📊 Used {result['metadata']['n_sources_retrieved']} sources, "
              f"{result['metadata']['generation_metadata']['total_tokens']} tokens")
        
        results.append(result)
    
    print("\n" + "=" * 80)
    print(f"BATCH COMPLETE: Processed {len(results)} queries")
    print("=" * 80 + "\n")
    
    return results


def main():
    """
    Main demo menu
    """
    print("\n" + "=" * 80)
    print("RAG PIPELINE - INTERACTIVE DEMO")
    print("=" * 80)
    print("\nChoose a demo to run:")
    print("\n  1. Basic medical query (weight loss)")
    print("  2. Specific medical condition (diabetes)")
    print("  3. Protocol comparison (16:8 vs 5:2 vs alternate day)")
    print("  4. Safety and side effects")
    print("  5. Cardiovascular benefits")
    print("  6. Batch processing (multiple queries)")
    print("  7. Interactive mode (ask your own questions)")
    print("  8. Run all demos")
    print("  9. Exit")
    
    while True:
        choice = input("\n👉 Enter choice (1-9): ").strip()
        
        if choice == '1':
            demo_basic_query()
        elif choice == '2':
            demo_specific_medical_question()
        elif choice == '3':
            demo_protocol_comparison()
        elif choice == '4':
            demo_safety_concerns()
        elif choice == '5':
            demo_cardiovascular_effects()
        elif choice == '6':
            batch_queries()
        elif choice == '7':
            interactive_mode()
        elif choice == '8':
            demo_basic_query()
            demo_specific_medical_question()
            demo_protocol_comparison()
            demo_safety_concerns()
            demo_cardiovascular_effects()
            batch_queries()
            print("\n✅ All demos completed!")
        elif choice == '9':
            print("\n👋 Goodbye!\n")
            break
        else:
            print("❌ Invalid choice. Please enter 1-9.")


if __name__ == "__main__":
    # Check for API key
    if not os.environ.get("GROQ_API_KEY"):
        print("\n⚠️  ERROR: GROQ_API_KEY environment variable not set!")
        print("\nTo set your API key:")
        print("  Linux/Mac: export GROQ_API_KEY='your-api-key-here'")
        print("  Windows:   set GROQ_API_KEY=your-api-key-here\n")
    else:
        main()
