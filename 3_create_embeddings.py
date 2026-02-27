# This file uses FREE HuggingFace embeddings instead of OpenAI

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os

def create_vector_store(chunks):
    """
    Convert chunks to embeddings using FREE HuggingFace model
    """
    print("🧠 Creating embeddings using FREE HuggingFace model...")
    print("⏳ This takes 2-3 minutes (running locally on your computer)...")
    
    # Use free open-source embedding model
    # 'all-MiniLM-L6-v2' is fast, small, and good quality
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    print("✅ Model loaded! Now creating embeddings...")
    
    # Create ChromaDB vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    
    # Save to disk
    vectorstore.persist()
    
    print(f"✅ Stored {len(chunks)} chunks in vector database")
    print(f"💾 Saved to 'chroma_db' folder")
    print(f"🎉 Completely FREE - no API key needed!")
    
    return vectorstore

def load_vector_store():
    """
    Load existing vector store
    """
    if os.path.exists("chroma_db"):
        print("📂 Loading existing vector store...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vectorstore = Chroma(
            persist_directory="chroma_db",
            embedding_function=embeddings
        )
        count = vectorstore._collection.count()
        print(f"✅ Loaded {count} documents from database")
        return vectorstore
    else:
        return None

def test_search(vectorstore, query):
    """
    Test similarity search
    """
    print(f"\n🔍 Testing search: '{query}'")
    results = vectorstore.similarity_search(query, k=2)
    
    print(f"📝 Top 2 matching chunks:\n")
    for i, doc in enumerate(results, 1):
        print(f"Result {i}:")
        print(doc.page_content[:250])
        print("-" * 60)

# Main execution
if __name__ == "__main__":
    # Check if we already have a database
    existing_store = load_vector_store()
    
    if existing_store:
        print("\n✅ Using existing database!")
        vectorstore = existing_store
    else:
        # Need to crea_text_splittersse
        print("\n⚙️  Creating new vector database...")
        
        # Load and chunk the PDF
        from langchain_community.document_loaders import PyPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        print("📖 Loading PDF...")
        loader = PyPDFLoader("Ingersoll-Rand-AC185D-Operators-Manual.pdf")
        docs = loader.load()
        
        print("✂️  Chunking documents...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(docs)
        
        # Create embeddings (FREE!)
        vectorstore = create_vector_store(chunks)
    
    # Test with some questions
    test_questions = [
        "When should I change the oil?",
        "How to clean the air filter?",
        "What are the safety warnings?"
    ]
    
    for question in test_questions:
        test_search(vectorstore, question)
        print("\n" + "="*70 + "\n")