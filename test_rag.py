"""
Test Script for RAG Pipeline
Validates the RAG pipeline components
"""

import os
import sys
from rag_pipeline import RAGPipeline


def test_initialization():
    """Test 1: RAG pipeline initialization"""
    print("\n" + "=" * 80)
    print("TEST 1: RAG Pipeline Initialization")
    print("=" * 80)
    
    try:
        rag = RAGPipeline(
            collection_name="pubmed_intermittent_fasting",
            persist_directory="./chroma_db"
        )
        
        # Verify collection loaded
        stats = rag.chroma_manager.get_collection_stats()
        assert stats['total_documents'] > 0, "Collection is empty"
        
        print(f"✓ RAG pipeline initialized successfully")
        print(f"✓ Collection loaded: {stats['total_documents']} documents")
        print(f"✓ Model: {rag.model}")
        
        print("\n✓ TEST 1 PASSED\n")
        return True, rag
        
    except Exception as e:
        print(f"\n✗ TEST 1 FAILED: {e}\n")
        return False, None


def test_context_retrieval(rag):
    """Test 2: Context retrieval from vector store"""
    print("=" * 80)
    print("TEST 2: Context Retrieval")
    print("=" * 80)
    
    try:
        query = "effects of fasting on diabetes"
        context_docs = rag.retrieve_context(query, n_results=5)
        
        assert len(context_docs) > 0, "No documents retrieved"
        assert 'document' in context_docs[0], "Missing document field"
        assert 'metadata' in context_docs[0], "Missing metadata field"
        assert 'rank' in context_docs[0], "Missing rank field"
        
        print(f"✓ Retrieved {len(context_docs)} documents")
        print(f"✓ Sample title: {context_docs[0]['metadata']['title'][:60]}...")
        
        print("\n✓ TEST 2 PASSED\n")
        return True, context_docs
        
    except Exception as e:
        print(f"\n✗ TEST 2 FAILED: {e}\n")
        return False, None


def test_prompt_creation(rag, context_docs):
    """Test 3: Prompt creation"""
    print("=" * 80)
    print("TEST 3: Prompt Creation")
    print("=" * 80)
    
    try:
        query = "What are the effects of fasting on diabetes?"
        prompt = rag.create_prompt(query, context_docs, include_citations=True)
        
        assert len(prompt) > 0, "Empty prompt generated"
        assert "CONTEXT" in prompt, "Missing context section"
        assert "USER QUESTION" in prompt, "Missing query section"
        assert query in prompt, "Query not in prompt"
        assert "INSTRUCTIONS" in prompt, "Missing instructions section"
        
        print(f"✓ Prompt created successfully")
        print(f"✓ Prompt length: {len(prompt)} characters")
        print(f"✓ Contains {len(context_docs)} source documents")
        
        # Show prompt preview
        print(f"\n📄 Prompt preview (first 500 chars):")
        print("-" * 80)
        print(prompt[:500] + "...")
        print("-" * 80)
        
        print("\n✓ TEST 3 PASSED\n")
        return True, prompt
        
    except Exception as e:
        print(f"\n✗ TEST 3 FAILED: {e}\n")
        return False, None


def test_response_generation(rag, prompt):
    """Test 4: Response generation with Groq"""
    print("=" * 80)
    print("TEST 4: Response Generation")
    print("=" * 80)
    
    try:
        result = rag.generate_response(prompt, temperature=0.3, max_tokens=512)
        
        assert 'response' in result, "Missing response field"
        assert 'metadata' in result, "Missing metadata field"
        assert len(result['response']) > 0, "Empty response generated"
        
        print(f"✓ Response generated successfully")
        print(f"✓ Response length: {len(result['response'])} characters")
        print(f"✓ Tokens used: {result['metadata']['total_tokens']}")
        print(f"✓ Model: {result['metadata']['model']}")
        
        # Show response preview
        print(f"\n🤖 Response preview (first 300 chars):")
        print("-" * 80)
        print(result['response'][:300] + "...")
        print("-" * 80)
        
        print("\n✓ TEST 4 PASSED\n")
        return True, result
        
    except Exception as e:
        print(f"\n✗ TEST 4 FAILED: {e}\n")
        return False, None


def test_complete_pipeline(rag):
    """Test 5: Complete end-to-end RAG pipeline"""
    print("=" * 80)
    print("TEST 5: Complete RAG Pipeline")
    print("=" * 80)
    
    try:
        query = "What are the cardiovascular benefits of intermittent fasting?"
        
        result = rag.answer_query(
            query=query,
            n_results=5,
            temperature=0.3,
            max_tokens=512,
            show_sources=True
        )
        
        assert 'query' in result, "Missing query field"
        assert 'response' in result, "Missing response field"
        assert 'sources' in result, "Missing sources field"
        assert 'metadata' in result, "Missing metadata field"
        assert len(result['response']) > 0, "Empty response"
        assert len(result['sources']) > 0, "No sources included"
        
        print(f"✓ Complete pipeline executed successfully")
        print(f"✓ Query: {result['query'][:60]}...")
        print(f"✓ Response length: {len(result['response'])} characters")
        print(f"✓ Sources used: {result['metadata']['n_sources_retrieved']}")
        print(f"✓ Tokens: {result['metadata']['generation_metadata']['total_tokens']}")
        
        print("\n✓ TEST 5 PASSED\n")
        return True, result
        
    except Exception as e:
        print(f"\n✗ TEST 5 FAILED: {e}\n")
        return False, None


def test_multiple_queries(rag):
    """Test 6: Multiple sequential queries"""
    print("=" * 80)
    print("TEST 6: Multiple Sequential Queries")
    print("=" * 80)
    
    queries = [
        "Does intermittent fasting help with weight loss?",
        "What are the risks of intermittent fasting?",
        "How does fasting affect metabolism?"
    ]
    
    try:
        results = []
        for i, query in enumerate(queries, 1):
            print(f"\n  Processing query {i}/{len(queries)}...")
            result = rag.answer_query(
                query=query,
                n_results=3,
                temperature=0.3,
                max_tokens=256,
                show_sources=False
            )
            results.append(result)
            print(f"  ✓ Query {i} completed")
        
        assert len(results) == len(queries), "Not all queries processed"
        
        print(f"\n✓ All {len(queries)} queries processed successfully")
        print(f"✓ Average response length: {sum(len(r['response']) for r in results) / len(results):.0f} chars")
        
        print("\n✓ TEST 6 PASSED\n")
        return True
        
    except Exception as e:
        print(f"\n✗ TEST 6 FAILED: {e}\n")
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("RAG PIPELINE - TEST SUITE")
    print("=" * 80 + "\n")
    
    # Check API key
    if not os.environ.get("GROQ_API_KEY"):
        print("❌ ERROR: GROQ_API_KEY environment variable not set!")
        print("\nPlease set your Groq API key:")
        print("  Linux/Mac: export GROQ_API_KEY='your-api-key-here'")
        print("  Windows:   set GROQ_API_KEY=your-api-key-here")
        print()
        sys.exit(1)
    
    results = []
    
    # Test 1: Initialization
    success, rag = test_initialization()
    results.append(("Initialization", success))
    if not success or not rag:
        print("Cannot proceed without RAG instance. Exiting...")
        sys.exit(1)
    
    # Test 2: Context Retrieval
    success, context_docs = test_context_retrieval(rag)
    results.append(("Context Retrieval", success))
    if not success or not context_docs:
        print("Cannot proceed without context. Exiting...")
        sys.exit(1)
    
    # Test 3: Prompt Creation
    success, prompt = test_prompt_creation(rag, context_docs)
    results.append(("Prompt Creation", success))
    if not success or not prompt:
        print("Cannot proceed without prompt. Exiting...")
        sys.exit(1)
    
    # Test 4: Response Generation
    success, response = test_response_generation(rag, prompt)
    results.append(("Response Generation", success))
    
    # Test 5: Complete Pipeline
    success, result = test_complete_pipeline(rag)
    results.append(("Complete Pipeline", success))
    
    # Test 6: Multiple Queries
    success = test_multiple_queries(rag)
    results.append(("Multiple Queries", success))
    
    # Summary
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{test_name:.<50} {status}")
    
    print("-" * 80)
    print(f"Total: {passed}/{total} tests passed")
    print("=" * 80 + "\n")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! RAG pipeline is working correctly.\n")
        return 0
    else:
        print("⚠️  SOME TESTS FAILED. Please review the errors above.\n")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
