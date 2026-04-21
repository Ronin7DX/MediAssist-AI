"""
ChromaDB Manager Module
This module handles creating and managing Chroma collections for PubMed articles.
It provides functions to ingest and retrieve documents from the vector store.
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
import uuid


class ChromaManager:
    """
    Manages ChromaDB collections for storing and retrieving PubMed article data.
    """
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize the ChromaDB client with persistence.
        
        Args:
            persist_directory: Directory where ChromaDB will store data
        """
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None
        
    def create_collection(self, collection_name: str = "pubmed_articles", 
                         reset: bool = False) -> chromadb.Collection:
        """
        Create or get a ChromaDB collection.
        
        Args:
            collection_name: Name of the collection to create
            reset: If True, delete existing collection and create new one
            
        Returns:
            ChromaDB collection object
        """
        if reset:
            try:
                self.client.delete_collection(name=collection_name)
                print(f"Deleted existing collection: {collection_name}")
            except Exception as e:
                print(f"No existing collection to delete: {e}")
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PubMed articles on intermittent fasting"}
        )
        
        print(f"Collection '{collection_name}' created/retrieved successfully")
        print(f"Current document count: {self.collection.count()}")
        return self.collection
    
    def ingest_articles(self, articles: List[Dict]) -> None:
        """
        Ingest PubMed articles into the ChromaDB collection.
        
        Args:
            articles: List of article dictionaries from PubMed
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        if not articles:
            print("No articles to ingest")
            return
        
        documents = []
        metadatas = []
        ids = []
        
        for article in articles:
            # Create a comprehensive document text combining title and abstract
            abstract_text = self._format_abstract(article.get('abstract', {}))
            doc_text = f"Title: {article.get('title', 'No Title')}\n\n{abstract_text}"
            
            documents.append(doc_text)
            
            # Store metadata for filtering and retrieval
            metadatas.append({
                "pmid": article.get('pmid', 'unknown'),
                "title": article.get('title', 'No Title')[:500],  # Truncate for safety
                "journal": article.get('journal', 'Unknown Journal'),
                "authors": article.get('authors', 'No Authors')[:500],  # Truncate for safety
                "publication_date": article.get('publication_date', 'Unknown Year')
            })
            
            # Use PMID as ID, or generate UUID if PMID is missing
            article_id = article.get('pmid', str(uuid.uuid4()))
            ids.append(article_id)
        
        # Add documents to collection in batches
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_metas = metadatas[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]
            
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids
            )
            print(f"Ingested batch {i // batch_size + 1}: {len(batch_docs)} documents")
        
        print(f"\nTotal documents ingested: {len(documents)}")
        print(f"Collection now contains: {self.collection.count()} documents")
    
    def query_articles(self, query_text: str, n_results: int = 5) -> Dict:
        """
        Query the collection for relevant articles.
        
        Args:
            query_text: The search query
            n_results: Number of results to return
            
        Returns:
            Dictionary containing query results
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        return results
    
    def get_article_by_pmid(self, pmid: str) -> Optional[Dict]:
        """
        Retrieve a specific article by its PMID.
        
        Args:
            pmid: PubMed ID of the article
            
        Returns:
            Article data or None if not found
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        try:
            results = self.collection.get(ids=[pmid])
            if results['documents']:
                return {
                    'document': results['documents'][0],
                    'metadata': results['metadatas'][0]
                }
        except Exception as e:
            print(f"Error retrieving article {pmid}: {e}")
        
        return None
    
    def get_collection_stats(self) -> Dict:
        """
        Get statistics about the current collection.
        
        Returns:
            Dictionary with collection statistics
        """
        if not self.collection:
            return {"error": "No collection initialized"}
        
        count = self.collection.count()
        return {
            "name": self.collection.name,
            "total_documents": count,
            "metadata": self.collection.metadata
        }
    
    def _format_abstract(self, abstract: Dict) -> str:
        """
        Format the abstract dictionary into readable text.
        
        Args:
            abstract: Dictionary with abstract sections
            
        Returns:
            Formatted abstract text
        """
        if not abstract or abstract == {"SUMMARY": "No Abstract"}:
            return "Abstract: No Abstract Available"
        
        formatted_parts = []
        for label, text in abstract.items():
            if text:
                formatted_parts.append(f"{label}: {text}")
        
        return "Abstract:\n" + "\n\n".join(formatted_parts) if formatted_parts else "Abstract: No Abstract Available"
    
    def delete_collection(self, collection_name: str) -> None:
        """
        Delete a collection from ChromaDB.
        
        Args:
            collection_name: Name of the collection to delete
        """
        try:
            self.client.delete_collection(name=collection_name)
            print(f"Collection '{collection_name}' deleted successfully")
            self.collection = None
        except Exception as e:
            print(f"Error deleting collection: {e}")
