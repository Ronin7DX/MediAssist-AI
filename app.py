# --- STREAMLIT CLOUD SQLITE3 FIX ---
__import__('pysqlite3')
import sys

sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
# -----------------------------------


import streamlit as st
import os
from pubmed import PubMedRetriever
from chroma_manager import ChromaManager
from rag_pipeline import RAGPipeline

# Set page configuration
st.set_page_config(page_title="MediAssist AI", page_icon="🩺", layout="wide")

# Ensure GROQ_API_KEY is available (you can also set this in your terminal before running)
if "GROQ_API_KEY" not in os.environ:
    st.sidebar.error("⚠️ GROQ_API_KEY environment variable not found. Please set it in your terminal.")


# Initialize Managers
@st.cache_resource
def get_chroma_manager():
    return ChromaManager(persist_directory="./chroma_db")


@st.cache_resource
def get_rag_pipeline():
    # Pointing to the same collection we use in the UI
    return RAGPipeline(
        collection_name="streamlit_pubmed_collection",
        persist_directory="./chroma_db"
    )


chroma_manager = get_chroma_manager()
try:
    rag_pipeline = get_rag_pipeline()
except Exception as e:
    st.sidebar.warning("RAG Pipeline waiting for API key or initial data.")

# ==========================================
# SIDEBAR: Document Search & Ingestion
# ==========================================
with st.sidebar:
    st.header("📚 Knowledge Base Setup")
    st.write("Search PubMed and update the vector store.")

    search_term = st.text_input("PubMed Search Term:", placeholder="e.g., intermittent fasting diabetes")

    if st.button("Fetch & Ingest Articles", type="primary"):
        if search_term:
            with st.spinner(f"Searching PubMed for '{search_term}'..."):
                try:
                    st.toast("Fetching article IDs...")
                    pmid_list = PubMedRetriever.search_pubmed_articles(search_term=search_term, max_results=50)

                    if not pmid_list:
                        st.warning("No articles found for this search term.")
                    else:
                        st.toast(f"Found {len(pmid_list)} articles. Downloading abstracts...")
                        articles = PubMedRetriever.fetch_pubmed_abstracts(pmid_list)

                        st.toast("Ingesting into vector database...")
                        chroma_manager.create_collection(collection_name="streamlit_pubmed_collection", reset=True)
                        chroma_manager.ingest_articles(articles)

                        st.success(f"✅ Successfully ingested {len(articles)} articles into the database!")
                        # Clear cache to force RAG pipeline to recognize new data
                        st.cache_resource.clear()
                except Exception as e:
                    st.error(f"An error occurred during ingestion: {e}")
        else:
            st.error("Please enter a search term first.")

# ==========================================
# MAIN INTERFACE: Query Bar & Responses
# ==========================================
st.title("🩺 MediAssist AI - Clinical Q&A")
st.markdown("Ask evidence-based medical questions powered by the PubMed vector database.")

st.divider()

user_query = st.text_input("What is your medical question?", placeholder="e.g., How does fasting impact metabolism?")

if st.button("Generate Answer"):
    if user_query:
        with st.spinner("Analyzing research and generating response..."):
            try:
                # Call the RAG pipeline from Week 7
                result = rag_pipeline.answer_query(
                    query=user_query,
                    n_results=5,
                    temperature=0.3
                )

                # Display the main response
                st.markdown("### 💡 AI Analysis")
                st.write(result['response'])

                # Display the sources in a neat dropdown (expander)
                if result.get('sources'):
                    st.markdown("---")
                    with st.expander("📚 View Cited Sources"):
                        for source in result['sources']:
                            meta = source['metadata']
                            st.markdown(f"**[{source['rank']}] {meta.get('title', 'N/A')}**")
                            st.caption(
                                f"*Journal:* {meta.get('journal', 'N/A')} | *Year:* {meta.get('publication_date', 'N/A')} | *PMID:* {meta.get('pmid', 'N/A')}")
                            st.write(f"Authors: {meta.get('authors', 'N/A')}")
                            st.divider()

            except Exception as e:
                st.error(f"Error generating answer. Check your API key and ensure documents are ingested. Details: {e}")
    else:
        st.error("Please enter a question first.")