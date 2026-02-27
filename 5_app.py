# INDUSTRIAL MAINTENANCE ASSISTANT
# Universal RAG system for technical manuals

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai
import tempfile
import os
import shutil
import time

# PAGE CONFIG
st.set_page_config(
    page_title="Industrial Maintenance Assistant",
    page_icon="🏭",
    layout="centered"
)

# SESSION STATE
if 'chain' not in st.session_state:
    st.session_state.chain = None
    st.session_state.retriever = None
    st.session_state.ready = False
    st.session_state.current_pdf = "Default Manual"
    st.session_state.vectorstore = None

# FUNCTIONS
def process_pdf(pdf_path, api_key):
    """Process any PDF into searchable knowledge base"""
    with st.spinner(f"Processing {os.path.basename(pdf_path)}..."):
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        st.write(f"✅ Loaded {len(documents)} pages")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        
        st.write(f"✅ Created {len(chunks)} searchable chunks")
        
        with st.spinner("Generating embeddings..."):
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            if os.path.exists("chroma_db"):
                shutil.rmtree("chroma_db")
            
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory="chroma_db"
            )
            vectorstore.persist()
        
        return vectorstore, len(chunks)

def init_llm(api_key, vectorstore):
    """Initialize AI with knowledge base"""
    genai.configure(api_key=api_key)
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1,
        max_output_tokens=300
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    def format_docs(docs):
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
    
    template = """You are a technical maintenance assistant.
Answer based ONLY on the provided manual context.
If information is not in the context, say: "I don't have that information in the manual."
Be concise and technical (2-3 sentences).

MANUAL CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    chain.invoke("test")
    return chain, retriever

# SIDEBAR
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="AIza...",
        value=st.session_state.get('api_key', '')
    )
    
    if api_key:
        st.session_state.api_key = api_key
    
    st.markdown("---")
    st.header("📄 Manual Management")
    
    st.info(f"**Current:** {st.session_state.current_pdf}")
    
    uploaded_file = st.file_uploader(
        "Upload Equipment Manual (PDF)",
        type=['pdf']
    )
    
    if uploaded_file:
        st.write(f"📤 Selected: {uploaded_file.name}")
        
        if st.button("🔄 Process Manual", use_container_width=True):
            if not api_key:
                st.error("❌ Enter API key first!")
            else:
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    vectorstore, chunk_count = process_pdf(tmp_path, api_key)
                    chain, retriever = init_llm(api_key, vectorstore)
                    
                    st.session_state.chain = chain
                    st.session_state.retriever = retriever
                    st.session_state.vectorstore = vectorstore
                    st.session_state.ready = True
                    st.session_state.current_pdf = uploaded_file.name
                    st.session_state.chunk_count = chunk_count
                    
                    os.unlink(tmp_path)
                    
                    st.success(f"✅ Ready! {chunk_count} chunks indexed")
                    time.sleep(1)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)[:200]}")
    
    st.markdown("---")
    
    if st.session_state.ready:
        st.success(f"✅ System Ready\n{st.session_state.get('chunk_count', 0)} chunks")
    else:
        st.warning("⏳ Initialize system")

# MAIN
st.title("🏭 Industrial Maintenance Assistant")
st.caption("AI-powered technical documentation search")

# INITIALIZE
if not st.session_state.ready and api_key and os.path.exists("chroma_db"):
    with st.spinner("🚀 Loading knowledge base..."):
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            vectorstore = Chroma(
                persist_directory="chroma_db",
                embedding_function=embeddings
            )
            
            chain, retriever = init_llm(api_key, vectorstore)
            
            st.session_state.chain = chain
            st.session_state.retriever = retriever
            st.session_state.vectorstore = vectorstore
            st.session_state.ready = True
            st.session_state.chunk_count = vectorstore._collection.count()
            
            st.success("✅ Loaded!")
            time.sleep(0.5)
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)[:200]}")

# QUERY INTERFACE
if st.session_state.ready:
    
    st.markdown("### 💡 Example Questions")
    
    cols = st.columns(3)
    examples = [
        "When should I change the oil?",
        "How to clean the air filter?",
        "What are the safety procedures?"
    ]
    
    for i, col in enumerate(cols):
        if col.button(examples[i], use_container_width=True, key=f"ex_{i}"):
            st.session_state.question = examples[i]
            st.rerun()
    
    st.markdown("---")
    
    default_q = st.session_state.get('question', '')
    question = st.text_input("Ask a question about the equipment:", value=default_q)
    
    if question:
        with st.spinner("🔍 Searching documentation..."):
            try:
                answer = st.session_state.chain.invoke(question)
                
                try:
                    docs = st.session_state.retriever.invoke(question)
                except:
                    docs = []
                
                st.markdown("### 💡 Answer")
                st.info(answer)
                
                if docs:
                    st.markdown("### 📚 Source Sections")
                    for i, doc in enumerate(docs[:2], 1):
                        with st.expander(f"Source {i}"):
                            st.text(doc.page_content[:500])
                
                if 'question' in st.session_state:
                    del st.session_state.question
                    
            except Exception as e:
                if "429" in str(e):
                    st.error("⏳ Rate limit. Please wait 30 seconds.")
                else:
                    st.error(f"❌ Error: {str(e)[:200]}")
    
    # MAINTENANCE SCHEDULE FEATURE
    st.markdown("---")
    st.markdown("### 📅 Smart Maintenance Schedule")
    
    if st.button("🔧 Generate Schedule from Manual", use_container_width=True):
        with st.spinner("Analyzing manual for maintenance intervals..."):
            try:
                tasks = [
                    "oil change interval",
                    "filter replacement schedule", 
                    "inspection checklist frequency",
                    "preventive maintenance timeline"
                ]
                
                results = []
                for task in tasks:
                    try:
                        answer = st.session_state.chain.invoke(task)
                        results.append({"task": task, "details": answer})
                    except:
                        continue
                
                if results:
                    st.success("✅ Maintenance schedule generated!")
                    
                    for item in results:
                        with st.expander(f"🔹 {item['task'].replace('_', ' ').title()}", expanded=True):
                            st.write(item['details'])
                    
                    # Export
                    export_text = "\n\n".join([f"{r['task'].upper()}\n{r['details']}" for r in results])
                    st.download_button(
                        "📥 Download Schedule",
                        data=export_text,
                        file_name=f"maintenance_schedule.txt",
                        mime="text/plain"
                    )
                else:
                    st.warning("Could not extract schedule from this manual.")
                    
            except Exception as e:
                st.error(f"Error: {str(e)[:200]}")

else:
    if not api_key:
        st.info("👈 Enter API key in sidebar to start")
    else:
        st.info("⏳ Initializing...")
    
    st.markdown("---")
    st.markdown("""
    ### 🚀 How It Works
    
    **1. Upload Manual**
    - Support for any technical PDF (equipment manuals, SOPs, guides)
    - Auto-processes into searchable knowledge base
    
    **2. Ask Questions**
    - Natural language queries
    - AI retrieves relevant sections using semantic search
    
    **3. Get Answers**
    - Concise, accurate responses
    - Source citations for verification
    
    **4. Generate Schedules**
    - Auto-extract maintenance intervals
    - Exportable task lists
    
    ### 🛠️ Technology Stack
    
    | Component | Technology | Cost |
    |-----------|-----------|------|
    | Embeddings | HuggingFace (local) | Free |
    | Vector DB | ChromaDB | Free |
    | LLM | Google Gemini | Free tier |
    | Framework | LangChain + Streamlit | Free |
    
    **Total operating cost: $0**
    
    ### 💡 Use Cases
    
    - Manufacturing equipment maintenance
    - Field service technician support
    - Training and onboarding
    - Compliance documentation search
    - Multi-site knowledge sharing
    """)

# FOOTER
st.markdown("---")
st.caption("Built with open-source AI | No proprietary data used")