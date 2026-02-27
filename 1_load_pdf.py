# This file reads the PDF and extracts text

from langchain_community.document_loaders import PyPDFLoader, TextLoader
import os

def load_document(file_path):
    """
    This function reads a PDF or text file and returns the content
    """
    print(f"📖 Reading file: {file_path}")
    
    if file_path.endswith('.pdf'):
        # Use PyPDFLoader for PDF files
        loader = PyPDFLoader(file_path)
    else:
        # Use TextLoader for text files
        loader = TextLoader(file_path)
    
    # Load the document
    pages = loader.load()
    
    print(f"✅ Loaded {len(pages)} pages/sections")
    
    # Show first page content (first 200 characters)
    if pages:
        print(f"\n📝 First page preview:")
        print(pages[0].page_content[:200])
    
    return pages

# Test it
if __name__ == "__main__":
    # Load the Ingersoll-Rand AC185D Operators Manual
    pdf_path = "Ingersoll-Rand-AC185D-Operators-Manual.pdf"
    if os.path.exists(pdf_path):
        documents = load_document(pdf_path)
    else:
        print("❌ No file found! Please add a PDF or text file.")