# This file chops the document into small pieces

from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Chop documents into small chunks
    chunk_size = how many characters per piece (500 letters = ~100 words)
    chunk_overlap = keep last 50 characters so we don't cut sentences in half
    """
    print(f"✂️  Splitting {len(documents)} documents into chunks...")
    
    # Create the splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,      # Each piece is 500 characters
        chunk_overlap=chunk_overlap, # Overlap 50 characters between pieces
        length_function=len,         # Count by characters
        separators=["\n\n", "\n", " ", ""]  # Try to split at paragraphs, then lines, then spaces
    )
    
    # Do the splitting
    chunks = text_splitter.split_documents(documents)
    
    print(f"✅ Created {len(chunks)} chunks")
    
    # Show example of first chunk
    print(f"\n📄 Example chunk #1 (first 300 characters):")
    print(chunks[0].page_content[:300])
    print(f"\n📊 This chunk has {len(chunks[0].page_content)} characters")
    
    # Show example of chunk #10 (if exists)
    if len(chunks) > 9:
        print(f"\n📄 Example chunk #10 (first 300 characters):")
        print(chunks[9].page_content[:300])
    
    return chunks

# Test it
if __name__ == "__main__":
    # Import from previous step
    from langchain_community.document_loaders import PyPDFLoader
    
    # Load your PDF
    loader = PyPDFLoader("Ingersoll-Rand-AC185D-Operators-Manual.pdf")
    docs = loader.load()
    
    print(f"Loaded {len(docs)} pages from PDF")
    
    # Split into chunks
    chunks = split_documents(docs)
    
    print(f"\n🎯 Ready for next step: Creating embeddings!")