"""
RAG Pipeline Module
This module implements a Retrieval-Augmented Generation pipeline that:
1. Queries the ChromaDB vector store for relevant documents
2. Creates a prompt with retrieved context and user query
3. Generates responses using Groq's LLaMA 3 model
"""

import os
from typing import List, Dict, Optional
from groq import Groq
from chroma_manager import ChromaManager


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline for medical question answering.
    Combines ChromaDB document retrieval with LLaMA 3 generation via Groq.
    """
    
    def __init__(
        self, 
        collection_name: str = "pubmed_intermittent_fasting",
        persist_directory: str = "./chroma_db",
        groq_api_key: Optional[str] = None,
        model: str = "llama-3.1-8b-instant"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            collection_name: Name of the ChromaDB collection to use
            persist_directory: Directory where ChromaDB data is stored
            groq_api_key: Groq API key (if None, reads from GROQ_API_KEY env var)
            model: Groq model to use (default: llama-3.1-8b-instant)
        """
        # Initialize ChromaDB manager
        self.chroma_manager = ChromaManager(persist_directory=persist_directory)
        self.collection_name = collection_name
        
        # Load existing collection
        try:
            self.chroma_manager.create_collection(collection_name, reset=False)
            print(f"✓ Connected to collection: {collection_name}")
            stats = self.chroma_manager.get_collection_stats()
            print(f"✓ Collection contains {stats['total_documents']} documents")
        except Exception as e:
            print(f"⚠️  Warning: Could not load collection '{collection_name}': {e}")
            print("   Make sure you've run the ingestion pipeline first (main_pipeline.py)")
        
        # Initialize Groq client
        api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "Groq API key not found. Set GROQ_API_KEY environment variable or pass groq_api_key parameter."
            )
        
        self.groq_client = Groq(api_key=api_key)
        self.model = model
        print(f"✓ Initialized Groq client with model: {model}")
    
    def retrieve_context(
        self, 
        query: str, 
        n_results: int = 5
    ) -> List[Dict]:
        """
        Query the vector store to retrieve relevant documents.
        
        Args:
            query: User's question
            n_results: Number of documents to retrieve
            
        Returns:
            List of dictionaries containing document text and metadata
        """
        print(f"\n🔍 Retrieving relevant documents for: '{query}'")
        print(f"   Fetching top {n_results} results...")
        
        # Query ChromaDB
        results = self.chroma_manager.query_articles(query, n_results=n_results)
        
        # Format results
        context_docs = []
        if results['documents'] and results['documents'][0]:
            for i, (doc, metadata) in enumerate(
                zip(results['documents'][0], results['metadatas'][0]), 1
            ):
                context_docs.append({
                    'rank': i,
                    'document': doc,
                    'metadata': metadata
                })
                print(f"   [{i}] {metadata['title'][:60]}... (PMID: {metadata['pmid']})")
        
        print(f"✓ Retrieved {len(context_docs)} relevant documents\n")
        return context_docs
    
    def create_prompt(
        self, 
        query: str, 
        context_docs: List[Dict],
        include_citations: bool = True
    ) -> str:
        """
        Create a prompt combining context documents and user query.
        
        Args:
            query: User's question
            context_docs: List of retrieved documents with metadata
            include_citations: Whether to include citation information
            
        Returns:
            Formatted prompt string
        """
        # Build context section
        context_parts = []
        for doc_info in context_docs:
            doc = doc_info['document']
            meta = doc_info['metadata']
            rank = doc_info['rank']
            
            if include_citations:
                citation = (
                    f"[Source {rank}] "
                    f"PMID: {meta['pmid']} | "
                    f"Journal: {meta['journal']} | "
                    f"Year: {meta['publication_date']}"
                )
                context_parts.append(f"{citation}\n{doc}")
            else:
                context_parts.append(doc)
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Create the complete prompt
        prompt = f"""You are a medical research assistant helping healthcare professionals understand scientific literature about intermittent fasting.

CONTEXT - Relevant Research Articles:
{context}

---

USER QUESTION: {query}

INSTRUCTIONS:
1. Provide an evidence-based answer using ONLY the information from the context above
2. Cite specific sources using [Source N] notation when making claims
3. If the context doesn't contain enough information to fully answer the question, acknowledge this limitation
4. Maintain a professional, scientific tone appropriate for healthcare professionals
5. Highlight any conflicting findings or areas of uncertainty in the research
6. If relevant, mention study limitations or methodological considerations

ANSWER:"""
        
        return prompt
    
    def generate_response(
        self, 
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024
    ) -> Dict:
        """
        Generate a response using Groq's LLaMA 3 model.
        
        Args:
            prompt: The complete prompt with context and query
            temperature: Sampling temperature (lower = more focused)
            max_tokens: Maximum tokens in response
            
        Returns:
            Dictionary with response and metadata
        """
        print("🤖 Generating response with LLaMA 3...")
        
        try:
            # Call Groq API
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a medical research assistant specialized in evidence-based medicine. Provide accurate, well-cited responses based on scientific literature."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=1,
                stream=False
            )
            
            # Extract response
            response_text = chat_completion.choices[0].message.content
            
            # Metadata
            metadata = {
                'model': self.model,
                'total_tokens': chat_completion.usage.total_tokens,
                'prompt_tokens': chat_completion.usage.prompt_tokens,
                'completion_tokens': chat_completion.usage.completion_tokens,
                'finish_reason': chat_completion.choices[0].finish_reason
            }
            
            print(f"✓ Response generated ({metadata['total_tokens']} tokens)\n")
            
            return {
                'response': response_text,
                'metadata': metadata
            }
            
        except Exception as e:
            print(f"✗ Error generating response: {e}")
            raise
    
    def answer_query(
        self,
        query: str,
        n_results: int = 5,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        include_citations: bool = True,
        show_sources: bool = True
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve, create prompt, and generate response.
        
        Args:
            query: User's question
            n_results: Number of documents to retrieve
            temperature: LLM temperature parameter
            max_tokens: Maximum tokens in response
            include_citations: Include source citations in prompt
            show_sources: Display retrieved sources in output
            
        Returns:
            Dictionary containing response, sources, and metadata
        """
        print("\n" + "=" * 80)
        print("RAG PIPELINE - ANSWERING USER QUERY")
        print("=" * 80)
        print(f"\nQuery: {query}\n")
        
        # Step 1: Retrieve relevant documents
        context_docs = self.retrieve_context(query, n_results)
        
        if not context_docs:
            return {
                'query': query,
                'response': "I couldn't find relevant information in the database to answer your question.",
                'sources': [],
                'metadata': {}
            }
        
        # Step 2: Create prompt with context
        prompt = self.create_prompt(query, context_docs, include_citations)
        
        # Step 3: Generate response
        generation_result = self.generate_response(prompt, temperature, max_tokens)
        
        # Compile final result
        result = {
            'query': query,
            'response': generation_result['response'],
            'sources': context_docs if show_sources else [],
            'metadata': {
                'n_sources_retrieved': len(context_docs),
                'generation_metadata': generation_result['metadata']
            }
        }
        
        return result
    
    def display_result(self, result: Dict) -> None:
        """
        Display the RAG pipeline result in a formatted way.
        
        Args:
            result: Result dictionary from answer_query()
        """
        print("\n" + "=" * 80)
        print("ANSWER")
        print("=" * 80)
        print(result['response'])
        
        if result.get('sources'):
            print("\n" + "=" * 80)
            print("SOURCES USED")
            print("=" * 80)
            for source in result['sources']:
                meta = source['metadata']
                print(f"\n[Source {source['rank']}]")
                print(f"  Title: {meta['title']}")
                print(f"  PMID: {meta['pmid']}")
                print(f"  Journal: {meta['journal']}")
                print(f"  Year: {meta['publication_date']}")
                print(f"  Authors: {meta['authors'][:100]}...")
        
        if result.get('metadata'):
            print("\n" + "=" * 80)
            print("METADATA")
            print("=" * 80)
            gen_meta = result['metadata'].get('generation_metadata', {})
            print(f"Sources Retrieved: {result['metadata'].get('n_sources_retrieved', 0)}")
            print(f"Model: {gen_meta.get('model', 'N/A')}")
            print(f"Tokens Used: {gen_meta.get('total_tokens', 0)} "
                  f"(Prompt: {gen_meta.get('prompt_tokens', 0)}, "
                  f"Completion: {gen_meta.get('completion_tokens', 0)})")
        
        print("\n" + "=" * 80 + "\n")


def main():
    """
    Example usage of the RAG pipeline.
    """
    print("\n" + "=" * 80)
    print("RAG PIPELINE - EXAMPLE USAGE")
    print("=" * 80 + "\n")
    
    # Initialize pipeline
    try:
        rag = RAGPipeline(
            collection_name="pubmed_intermittent_fasting",
            persist_directory="./chroma_db"
        )
    except Exception as e:
        print(f"Error initializing RAG pipeline: {e}")
        return
    
    # Example query
    query = "What are the effects of intermittent fasting on weight loss and obesity?"
    
    # Run RAG pipeline
    result = rag.answer_query(
        query=query,
        n_results=5,
        temperature=0.3,
        show_sources=True
    )
    
    # Display result
    rag.display_result(result)


if __name__ == "__main__":
    main()
