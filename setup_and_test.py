"""
Complete Setup & Testing Script
This script helps you set up and test the RAG pipeline step by step
"""

import os
import sys
import time
from pathlib import Path


def print_header(text):
    """Print a nice header"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def print_step(step_num, total_steps, title):
    """Print step number"""
    print(f"\n{'='*80}")
    print(f"STEP {step_num}/{total_steps}: {title}")
    print(f"{'='*80}\n")


def check_python_version():
    """Check Python version"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("   ❌ Python 3.8+ required")
        return False
    
    print("   ✅ Python version OK")
    return True


def check_task1_files():
    """Check if Task 1 files exist"""
    print("\n📁 Checking Task 1 files...")
    
    required_files = [
        'chroma_manager.py',
        'pubmed.py',
        'main_pipeline.py'
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} - MISSING")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n   ⚠️  Missing Task 1 files: {', '.join(missing_files)}")
        print("   Please make sure all Task 1 files are in the current directory")
        return False
    
    return True


def check_chroma_database():
    """Check if ChromaDB database exists"""
    print("\n💾 Checking ChromaDB database...")
    
    chroma_path = Path("./chroma_db")
    
    if not chroma_path.exists():
        print("   ❌ chroma_db directory not found")
        print("\n   You need to run Task 1 ingestion first:")
        print("   python main_pipeline.py")
        return False
    
    # Check for collection
    collection_path = chroma_path / "chroma.sqlite3"
    if collection_path.exists():
        print(f"   ✅ ChromaDB database found at {chroma_path}")
        return True
    else:
        print("   ⚠️  ChromaDB directory exists but may be empty")
        print("   Run: python main_pipeline.py")
        return False


def verify_chroma_collection():
    """Verify ChromaDB collection has data"""
    print("\n🔍 Verifying ChromaDB collection...")
    
    try:
        from chroma_manager import ChromaManager
        
        manager = ChromaManager(persist_directory="./chroma_db")
        manager.create_collection("pubmed_intermittent_fasting", reset=False)
        
        stats = manager.get_collection_stats()
        doc_count = stats.get('total_documents', 0)
        
        print(f"   Collection: {stats.get('name', 'Unknown')}")
        print(f"   Documents: {doc_count}")
        
        if doc_count == 0:
            print("   ❌ Collection is empty")
            print("   Run: python main_pipeline.py")
            return False
        
        print(f"   ✅ Collection ready with {doc_count} documents")
        return True
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print("\n📦 Checking dependencies...")
    
    packages = {
        'chromadb': 'ChromaDB',
        'requests': 'Requests',
        'groq': 'Groq SDK'
    }
    
    missing = []
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - NOT INSTALLED")
            missing.append(package)
    
    if missing:
        print(f"\n   Install missing packages:")
        print(f"   pip install {' '.join(missing)}")
        return False
    
    return True


def check_groq_api_key():
    """Check if Groq API key is set"""
    print("\n🔑 Checking Groq API key...")
    
    api_key = os.environ.get("GROQ_API_KEY")
    
    if not api_key:
        print("   ❌ GROQ_API_KEY not set")
        print("\n   Get your free API key:")
        print("   1. Visit: https://console.groq.com/")
        print("   2. Sign up/Login")
        print("   3. Generate API key")
        print("\n   Set the key:")
        
        if sys.platform == "win32":
            print("   Windows (PowerShell):")
            print("   $env:GROQ_API_KEY='your-api-key-here'")
            print("\n   Windows (CMD):")
            print("   set GROQ_API_KEY=your-api-key-here")
        else:
            print("   Linux/Mac:")
            print("   export GROQ_API_KEY='your-api-key-here'")
        
        return False
    
    # Mask the key for display
    masked_key = api_key[:8] + "..." + api_key[-4:]
    print(f"   ✅ API key found: {masked_key}")
    return True


def test_groq_connection():
    """Test connection to Groq API"""
    print("\n🌐 Testing Groq API connection...")
    
    try:
        from groq import Groq
        
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        
        # Simple test request
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": "Say 'test successful' and nothing else."}],
            model="llama-3.1-8b-instant",
            max_tokens=10,
            temperature=0
        )
        
        result = response.choices[0].message.content
        print(f"   Response: {result}")
        print("   ✅ Groq API connection working")
        return True
        
    except Exception as e:
        print(f"   ❌ Connection failed: {e}")
        print("\n   Common issues:")
        print("   - Invalid API key")
        print("   - Network connection problem")
        print("   - API quota exceeded")
        return False


def test_rag_pipeline():
    """Test RAG pipeline initialization"""
    print("\n🤖 Testing RAG pipeline initialization...")
    
    try:
        from rag_pipeline import RAGPipeline
        
        rag = RAGPipeline(
            collection_name="pubmed_intermittent_fasting",
            persist_directory="./chroma_db"
        )
        
        print("   ✅ RAG pipeline initialized successfully")
        return True, rag
        
    except Exception as e:
        print(f"   ❌ Initialization failed: {e}")
        return False, None


def test_retrieval(rag):
    """Test document retrieval"""
    print("\n🔍 Testing document retrieval...")
    
    try:
        query = "effects of fasting on weight"
        print(f"   Query: '{query}'")
        
        context_docs = rag.retrieve_context(query, n_results=3)
        
        if len(context_docs) == 0:
            print("   ❌ No documents retrieved")
            return False
        
        print(f"   ✅ Retrieved {len(context_docs)} documents")
        print(f"\n   Top result:")
        print(f"   {context_docs[0]['metadata']['title'][:70]}...")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Retrieval failed: {e}")
        return False


def test_full_query(rag):
    """Test complete RAG query"""
    print("\n💬 Testing complete RAG query...")
    
    try:
        query = "What are the main benefits of intermittent fasting?"
        print(f"   Query: '{query}'")
        print("   Generating answer (this may take 5-10 seconds)...\n")
        
        result = rag.answer_query(
            query=query,
            n_results=3,
            temperature=0.3,
            max_tokens=256,
            show_sources=False
        )
        
        print("   " + "-" * 76)
        print("   ANSWER:")
        print("   " + "-" * 76)
        
        # Print answer with proper wrapping
        answer = result['response']
        words = answer.split()
        line = "   "
        for word in words:
            if len(line) + len(word) + 1 > 78:
                print(line)
                line = "   " + word
            else:
                line += " " + word if line != "   " else word
        if line != "   ":
            print(line)
        
        print("   " + "-" * 76)
        
        # Show metadata
        meta = result['metadata']['generation_metadata']
        print(f"\n   Sources used: {result['metadata']['n_sources_retrieved']}")
        print(f"   Tokens: {meta['total_tokens']} (prompt: {meta['prompt_tokens']}, completion: {meta['completion_tokens']})")
        
        print("\n   ✅ Complete RAG query successful!")
        return True
        
    except Exception as e:
        print(f"   ❌ Query failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all setup verification and tests"""
    
    print_header("RAG PIPELINE - COMPLETE SETUP & TESTING")
    
    total_steps = 10
    current_step = 0
    
    # Step 1: Python version
    current_step += 1
    print_step(current_step, total_steps, "Check Python Version")
    if not check_python_version():
        print("\n❌ Setup failed: Python version too old")
        return False
    
    # Step 2: Task 1 files
    current_step += 1
    print_step(current_step, total_steps, "Check Task 1 Files")
    if not check_task1_files():
        print("\n❌ Setup failed: Missing Task 1 files")
        return False
    
    # Step 3: Dependencies
    current_step += 1
    print_step(current_step, total_steps, "Check Dependencies")
    if not check_dependencies():
        print("\n❌ Setup failed: Missing dependencies")
        print("\nRun: pip install -r requirements.txt")
        return False
    
    # Step 4: ChromaDB database
    current_step += 1
    print_step(current_step, total_steps, "Check ChromaDB Database")
    if not check_chroma_database():
        print("\n❌ Setup failed: ChromaDB not initialized")
        return False
    
    # Step 5: Verify collection
    current_step += 1
    print_step(current_step, total_steps, "Verify ChromaDB Collection")
    if not verify_chroma_collection():
        print("\n❌ Setup failed: Collection empty or invalid")
        return False
    
    # Step 6: API key
    current_step += 1
    print_step(current_step, total_steps, "Check Groq API Key")
    if not check_groq_api_key():
        print("\n❌ Setup failed: Groq API key not set")
        return False
    
    # Step 7: Test Groq connection
    current_step += 1
    print_step(current_step, total_steps, "Test Groq API Connection")
    if not test_groq_connection():
        print("\n❌ Setup failed: Cannot connect to Groq API")
        return False
    
    # Step 8: Initialize RAG
    current_step += 1
    print_step(current_step, total_steps, "Initialize RAG Pipeline")
    success, rag = test_rag_pipeline()
    if not success:
        print("\n❌ Setup failed: RAG initialization error")
        return False
    
    # Step 9: Test retrieval
    current_step += 1
    print_step(current_step, total_steps, "Test Document Retrieval")
    if not test_retrieval(rag):
        print("\n❌ Setup failed: Retrieval not working")
        return False
    
    # Step 10: Full query test
    current_step += 1
    print_step(current_step, total_steps, "Test Complete RAG Query")
    if not test_full_query(rag):
        print("\n❌ Setup failed: Full query test failed")
        return False
    
    # Success!
    print("\n" + "=" * 80)
    print("  🎉 ALL TESTS PASSED! RAG PIPELINE FULLY OPERATIONAL!")
    print("=" * 80)
    
    print("\n✅ Your RAG pipeline is ready to use!")
    print("\nNext steps:")
    print("  1. Try the quick start: python quick_start_rag.py")
    print("  2. Run interactive demos: python demo_rag.py")
    print("  3. Run full test suite: python test_rag.py")
    print()
    
    return True


def main():
    """Main function"""
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
