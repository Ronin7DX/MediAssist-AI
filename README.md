# 🩺 MediAssist AI - Clinical Q&A

A Retrieval-Augmented Generation (RAG) application built for MediInsight Health Solutions. This tool allows healthcare professionals to search PubMed for recent clinical research and ask evidence-based medical questions using a local vector database and the Groq LLaMA 3 model.

## 🚀 Features
* **PubMed Data Ingestion:** Dynamically search and download article abstracts from PubMed.
* **Vector Database:** Uses ChromaDB for semantic storage and retrieval of medical literature.
* **Generative Q&A:** Leverages Groq's LLaMA 3 model to generate highly accurate, cited clinical answers.
* **Interactive UI:** Built with Streamlit for a seamless user experience.

## 🛠️ Tech Stack
* Python 3.8+
* Streamlit (Frontend)
* ChromaDB (Vector Database)
* Groq API (LLM)
* PubMed API (Data Source)

## 💻 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/mediassist-ai.git](https://github.com/YOUR_USERNAME/mediassist-ai.git)
   cd mediassist-ai
   
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Groq API Key:**
    ```bash
    Get a free API key from Groq Console.

    Set it in your terminal:

    Windows (PowerShell): $env:GROQ_API_KEY="your_api_key"

    Mac/Linux: export GROQ_API_KEY="your_api_key"

4. **Run the Application:**

    ```bash
    streamlit run app.py

📂 Project Structure

    # app.py: The main Streamlit user interface.

    # rag_pipeline.py: Orchestrates the retrieval and LLM generation.

    # chroma_manager.py: Manages the ChromaDB vector collections.

    # pubmed.py: Handles the PubMed API search and abstract extraction.