"""
Main Ingestion Pipeline Script
This script orchestrates the complete workflow of retrieving PubMed articles
and ingesting them into ChromaDB.
"""

import sys
from pubmed import PubMedRetriever
from chroma_manager import ChromaManager


def main():
    """
    Main function to execute the ingestion pipeline.
    """
    print("=" * 80)
    print("MediAssist AI - PubMed Article Ingestion Pipeline")
    print("=" * 80)
    print()
    
    # Configuration
    search_term = "intermittent fasting AND (obesity OR diabetes OR metabolic)"
    max_articles = 300  # Limit to 300 to avoid rate limiting
    collection_name = "pubmed_intermittent_fasting"
    
    print(f"Search Term: {search_term}")
    print(f"Max Articles: {max_articles}")
    print(f"Collection Name: {collection_name}")
    print()
    
    # Step 1: Retrieve PubMed article IDs
    print("-" * 80)
    print("STEP 1: Searching PubMed for article IDs...")
    print("-" * 80)
    
    try:
        pmid_list = PubMedRetriever.search_pubmed_articles(
            search_term=search_term,
            max_results=max_articles
        )
        print(f"✓ Successfully retrieved {len(pmid_list)} PMIDs")
        print(f"  First 5 PMIDs: {pmid_list[:5]}")
    except Exception as e:
        print(f"✗ Error retrieving PMIDs: {e}")
        sys.exit(1)
    
    print()
    
    # Step 2: Fetch full article details
    print("-" * 80)
    print("STEP 2: Fetching full article details from PubMed...")
    print("-" * 80)
    
    try:
        articles = PubMedRetriever.fetch_pubmed_abstracts(pmid_list)
        print(f"✓ Successfully fetched {len(articles)} articles")
        
        # Display sample article
        if articles:
            sample = articles[0]
            print(f"\nSample Article:")
            print(f"  PMID: {sample.get('pmid')}")
            print(f"  Title: {sample.get('title', 'N/A')[:80]}...")
            print(f"  Journal: {sample.get('journal', 'N/A')}")
            print(f"  Year: {sample.get('publication_date', 'N/A')}")
            print(f"  Authors: {sample.get('authors', 'N/A')[:80]}...")
    except Exception as e:
        print(f"✗ Error fetching articles: {e}")
        sys.exit(1)
    
    print()
    
    # Step 3: Create ChromaDB collection
    print("-" * 80)
    print("STEP 3: Creating ChromaDB collection...")
    print("-" * 80)
    
    try:
        chroma_manager = ChromaManager(persist_directory="./chroma_db")
        collection = chroma_manager.create_collection(
            collection_name=collection_name,
            reset=True  # Reset to start fresh
        )
        print(f"✓ Collection '{collection_name}' ready")
    except Exception as e:
        print(f"✗ Error creating collection: {e}")
        sys.exit(1)
    
    print()
    
    # Step 4: Ingest articles into ChromaDB
    print("-" * 80)
    print("STEP 4: Ingesting articles into ChromaDB...")
    print("-" * 80)
    
    try:
        chroma_manager.ingest_articles(articles)
        print(f"✓ Articles successfully ingested into ChromaDB")
    except Exception as e:
        print(f"✗ Error ingesting articles: {e}")
        sys.exit(1)
    
    print()
    
    # Step 5: Verify ingestion with test queries
    print("-" * 80)
    print("STEP 5: Testing retrieval with sample queries...")
    print("-" * 80)
    
    test_queries = [
        "What are the effects of intermittent fasting on weight loss?",
        "How does intermittent fasting affect insulin sensitivity?",
        "What are the different types of intermittent fasting protocols?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nTest Query {i}: {query}")
        print("-" * 40)
        
        try:
            results = chroma_manager.query_articles(query, n_results=3)
            
            if results['documents'] and results['documents'][0]:
                for j, (doc, metadata) in enumerate(zip(results['documents'][0], 
                                                        results['metadatas'][0]), 1):
                    print(f"  Result {j}:")
                    print(f"    PMID: {metadata.get('pmid', 'N/A')}")
                    print(f"    Title: {metadata.get('title', 'N/A')[:70]}...")
                    print(f"    Journal: {metadata.get('journal', 'N/A')}")
                    print()
        except Exception as e:
            print(f"  Error querying: {e}")
    
    # Step 6: Display final statistics
    print("-" * 80)
    print("STEP 6: Final Statistics")
    print("-" * 80)
    
    stats = chroma_manager.get_collection_stats()
    print(f"Collection Name: {stats.get('name', 'N/A')}")
    print(f"Total Documents: {stats.get('total_documents', 0)}")
    print(f"Description: {stats.get('metadata', {}).get('description', 'N/A')}")
    
    print()
    print("=" * 80)
    print("Pipeline completed successfully! ✓")
    print("=" * 80)
    print()
    print("Next Steps:")
    print("1. Use chroma_manager.query_articles() to search for relevant articles")
    print("2. Use chroma_manager.get_article_by_pmid() to retrieve specific articles")
    print("3. Build your RAG system on top of this vector database")
    print()


if __name__ == "__main__":
    main()
